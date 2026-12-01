import numpy as np
import pytest

from src.config import load_config
from src.entities import VEHICLE_TYPES
from src.markov import (MarkovAnalyzer, State, build_generator, check_generator, erlang_c,
                        mmc_metrics)
from src.markov_analysis import fleet_profile, part_availability, rates_from, type_parameters
from src.transitions import expected_on_hand, p_wait_part, spare_availability

S = State


def _serial(lam=0.01, t_crew=0.5, t_diag=0.25, t_rep=1.0, t_ctrl=0.25, q=0.0):
    """
    Цепь без ветвлений (кроме повторного ремонта): MTTR = сумма времён. У ожидания детали
    и эвакуации есть выходы, но входов нет — эти состояния недостижимы, как у троллейбуса
    при полном запасе.
    """
    return build_generator({
        (S.WORK, S.WAIT_CREW): lam, (S.WAIT_CREW, S.DIAG): 1 / t_crew,
        (S.DIAG, S.REPAIR): 1 / t_diag, (S.REPAIR, S.CONTROL): 1 / t_rep,
        (S.CONTROL, S.WORK): (1 - q) / t_ctrl,
        (S.WAIT_PART, S.REPAIR): 1.0, (S.TOW, S.DEPOT_REPAIR): 1.0,
        (S.DEPOT_REPAIR, S.CONTROL): 1.0,
        **({(S.CONTROL, S.REPAIR): q / t_ctrl} if q else {}),
    })


def test_generator_properties():
    Q = _serial()
    off = Q - np.diag(np.diag(Q))
    assert (off >= 0).all()
    assert np.allclose(Q.sum(axis=1), 0)


def test_check_generator_rejects_bad_matrix():
    Q = _serial()
    bad = Q.copy()
    bad[S.WORK, S.DIAG] = -0.1
    with pytest.raises(ValueError, match="< 0"):
        check_generator(bad)
    bad = Q.copy()
    bad[S.WORK, S.WORK] += 1
    with pytest.raises(ValueError, match="≠ 0"):
        check_generator(bad)
    with pytest.raises(ValueError):
        build_generator({(S.WORK, S.WORK): 1.0})


def test_stationary_solves_balance_equations():
    an = MarkovAnalyzer(_serial())
    pi = an.stationary()
    assert pi.sum() == pytest.approx(1)
    assert np.allclose(pi @ an.Q, 0, atol=1e-12)
    # время в состоянии пропорционально среднему пребыванию: π_i ∝ T_i
    assert pi[S.REPAIR] / pi[S.DIAG] == pytest.approx(1.0 / 0.25)


def test_mttr_and_availability_serial_chain():
    an = MarkovAnalyzer(_serial(lam=0.01))
    assert an.mean_recovery_time() == pytest.approx(0.5 + 0.25 + 1.0 + 0.25)
    mtbf = 1 / 0.01
    assert an.availability() == pytest.approx(mtbf / (mtbf + 2.0))


def test_repeat_repair_extends_mttr():
    q = 0.2
    an = MarkovAnalyzer(_serial(q=q))
    # ремонт + контроль повторяются в среднем 1 / (1 − q) раз
    assert an.mean_recovery_time() == pytest.approx(0.5 + 0.25 + (1.0 + 0.25) / (1 - q))


def test_transient_starts_at_p0_and_converges():
    an = MarkovAnalyzer(_serial())
    p0 = np.eye(len(S))[S.WAIT_CREW]
    assert np.allclose(an.transient(p0, 0), p0)
    assert np.allclose(an.transient(p0, 2000), an.stationary(), atol=1e-8)
    t = an.convergence_time(p0, eps=1e-3)
    assert np.abs(an.transient(p0, t) - an.stationary()).sum() < 1e-3


def test_mean_sojourn():
    soj = MarkovAnalyzer(_serial(lam=0.01)).mean_sojourn()
    assert soj[S.WORK] == pytest.approx(100)
    assert soj[S.REPAIR] == pytest.approx(1.0)


def test_unreachable_state_single_recurrent_class():
    an = MarkovAnalyzer(_serial())          # WAIT_PART, TOW, DEPOT_REPAIR недостижимы
    assert not an.is_irreducible()
    classes = an.recurrent_classes()
    assert len(classes) == 1 and S.WORK in classes[0]
    assert an.stationary()[S.WAIT_PART] == 0


def test_several_closed_classes_rejected():
    Q = build_generator({(S.WORK, S.WAIT_CREW): 1.0, (S.WAIT_CREW, S.WORK): 1.0})
    with pytest.raises(ValueError, match="не единственно"):
        MarkovAnalyzer(Q).stationary()             # DIAG и др. — поглощающие


def test_erlang_c_known_value():
    # λ = 2, μ = 1, c = 3: C = 4/9
    assert erlang_c(2, 1, 3) == pytest.approx(4 / 9)
    assert erlang_c(5, 1, 3) == 1.0          # ρ ≥ 1 — ждут все


def test_mm1_matches_closed_form():
    lam, mu = 0.5, 1.0
    m = mmc_metrics(lam, mu, 1)
    rho = lam / mu
    assert m["p_wait"] == pytest.approx(rho)
    assert m["Wq"] == pytest.approx(rho / (mu - lam))
    assert m["Lq"] == pytest.approx(lam * m["Wq"])      # формула Литтла


def test_more_crews_less_waiting():
    w = [mmc_metrics(0.7, 0.68, c)["Wq"] for c in (2, 3, 4, 5)]
    assert w == sorted(w, reverse=True)


# --- формулы связи G ↔ H ---

def test_p_wait_part_edge_cases():
    assert p_wait_part(1.0, 0.8, 1.0) == 0                 # все детали есть
    assert p_wait_part(0.0, 0.8, 1.0) == pytest.approx(1)  # деталей нет
    assert 0 < p_wait_part(0.5, 0.8, 1.0) < 1              # частично
    with pytest.raises(ValueError):
        p_wait_part(1.5, 0.8, 1.0)


def test_p_wait_part_grows_with_urgency_and_priority():
    assert p_wait_part(0.5, 1.0, 1.0) > p_wait_part(0.5, 0.6, 1.0)
    assert p_wait_part(0.5, 0.8, 1.2) > p_wait_part(0.5, 0.8, 0.8)


def test_spare_availability_and_on_hand():
    assert spare_availability(5, 10) == 0.5
    assert spare_availability(20, 10) == 1.0
    assert spare_availability(0, 0) == 1.0
    assert expected_on_hand(4, 8, 3) == pytest.approx((4 + 8) / 2 - 3)
    assert expected_on_hand(1, 3, 5) == pytest.approx(1.0)   # запас не уходит в минус


def test_baseline_chain_from_config():
    cfg = load_config()
    profile = fleet_profile(cfg)
    A = part_availability(cfg, profile)
    times = {"crew_travel_h": 0.13, "part_delivery_h": 0.17, "tow_km": 3.2}
    for t in VEHICLE_TYPES:
        p = type_parameters(cfg, t, profile[t]["E"], A, times, crew_wait_h=0.0)
        assert 0 <= p["p_wait_part"] < 1 and 0 < p["p_evac"] < 1
        an = MarkovAnalyzer(build_generator(rates_from(p)))
        assert len(an.recurrent_classes()) == 1
        assert 0.99 < an.availability() < 1
