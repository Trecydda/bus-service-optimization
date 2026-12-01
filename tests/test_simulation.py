import numpy as np
import pytest

from src.config import CONFIG_DIR, config_with, load_config, read_raw
from src.crew_network import from_config
from src.entities import Breakdown, Bus
from src.markov import State as S
from src.simulation import MonteCarloRunner, Simulator, build_buses
from src.stats import mean_ci, required_replications
from src.transitions import TransitionModel

SHORT = {"simulation": {"horizon_h": 400, "warmup_h": 50}}

# переходы, разрешённые графом H
ALLOWED = {(S.WORK, S.WAIT_CREW), (S.WAIT_CREW, S.DIAG), (S.DIAG, S.REPAIR),
           (S.DIAG, S.WAIT_PART), (S.DIAG, S.TOW), (S.WAIT_PART, S.REPAIR),
           (S.REPAIR, S.CONTROL), (S.TOW, S.DEPOT_REPAIR), (S.DEPOT_REPAIR, S.CONTROL),
           (S.CONTROL, S.WORK), (S.CONTROL, S.REPAIR)}


@pytest.fixture(scope="module")
def bundle():
    cfg = config_with({"name": "test", **SHORT})
    net, depots, whs = from_config(cfg)
    net.precompute()
    return cfg, net, depots, whs, build_buses(cfg, net)


def _breakdown(cfg, failure_id, priority=1.0, node=None, net=None):
    f = next(f for f in cfg.failures if f.id == failure_id)
    bus = Bus(id="b", route="1", vehicle_type="bus", priority=priority, failure_rate=0.002)
    return Breakdown(id=0, bus=bus, node=node if node is not None else net.stops[0],
                     failure=f, created_at=0.0, state=S.WORK)


# --- этап 5: TransitionModel ---

def test_transition_model_edge_cases(bundle):
    cfg, net, depots, whs, buses = bundle
    tm = TransitionModel(net, cfg, whs, {p.id: 4.0 for p in cfg.parts})
    bd = _breakdown(cfg, "tire", net=net)
    whs[0].stock["wheel_bus"] = 100
    assert tm.p_wait(bd) == pytest.approx(0)                # все детали есть
    whs[0].stock["wheel_bus"] = 0
    assert tm.p_wait(bd) == pytest.approx(1)                # деталей нет
    whs[0].stock["wheel_bus"] = 2
    assert 0 < tm.p_wait(bd) < 1                            # частично
    assert tm.p_wait(_breakdown(cfg, "minor", net=net)) == 0   # деталь не нужна
    whs[0].stock["wheel_bus"] = whs[0].max_stock["wheel_bus"]


def test_q_depends_on_network_state(bundle):
    """Q(G): при опустевшем складе растёт интенсивность перехода в «Ожидание детали»"""
    cfg, net, depots, whs, buses = bundle
    tm = TransitionModel(net, cfg, whs, {p.id: 4.0 for p in cfg.parts})
    bd = _breakdown(cfg, "door", net=net)
    full = tm.build_Q(bd, crew_eta_h=0.2)
    saved = whs[0].stock["door_bus"]
    whs[0].stock["door_bus"] = 1
    low = tm.build_Q(bd, crew_eta_h=0.2)
    whs[0].stock["door_bus"] = saved
    assert low[S.DIAG, S.WAIT_PART] > full[S.DIAG, S.WAIT_PART]
    assert np.allclose(low.sum(axis=1), 0)


def test_apply_to_network_stall_and_downtime(bundle):
    cfg, net, depots, whs, buses = bundle
    net.reset_state()
    tm = TransitionModel(net, cfg, whs, {})
    bd = _breakdown(cfg, "minor", net=net)
    tm.apply_to_network(bd, S.WAIT_CREW, 1.0)
    assert net.stalled[bd.node] == 1
    slow = net.congested_time(depots[0].node, bd.node, 0.1)
    assert slow == pytest.approx(net.travel_time(depots[0].node, bd.node) + 0.1)
    tm.apply_to_network(bd, S.WORK, 3.5)
    assert net.stalled[bd.node] == 0
    assert net.downtime[bd.node] == pytest.approx(3.5)


# --- этап 6: инварианты симулятора ---

def test_simulator_invariants(bundle):
    cfg, net, depots, whs, buses = bundle
    sim = Simulator(cfg, net, depots, whs, buses, rep=0, log=True)
    sim.run()
    log = sim.log.to_dataframe()
    assert len(sim.breakdowns) > 50
    for bd in sim.breakdowns:
        states = [S.WORK] + [s for _, s in bd.history]
        for a, b in zip(states, states[1:]):
            assert (a, b) in ALLOWED, (bd.id, a, b)
        times = [t for t, _ in bd.history]
        assert times == sorted(times)
        if bd.closed_at is not None:
            assert bd.history[-1][1] == S.WORK
    for w in sim.warehouses:
        assert all(q >= 0 for q in w.stock.values())
    busy = [c.job for c in sim.crews if c.job is not None]
    assert len(busy) == len({id(j) for j in busy})       # одна заявка — одна бригада
    assert set(log["state"]) >= {"Ожидание бригады", "Диагностика", "Ремонт", "Работа"}
    k = sim.kpis()
    assert 0 < k["availability"] < 1 and 0 <= k["crew_util_max"] <= 1
    assert k["cost_total"] == pytest.approx(k["cost_crews"] + k["cost_downtime"]
                                            + k["cost_holding"] + k["cost_training"])


def test_same_seed_same_result(bundle):
    cfg, net, depots, whs, buses = bundle
    a = Simulator(cfg, net, depots, whs, buses, rep=3)
    a.run()
    b = Simulator(cfg, net, depots, whs, buses, rep=3)
    b.run()
    c = Simulator(cfg, net, depots, whs, buses, rep=4)
    c.run()
    assert a.kpis() == b.kpis()
    assert a.kpis()["mttr_h"] != c.kpis()["mttr_h"]


def test_common_random_numbers_across_scenarios():
    """Сценарии с разным обслуживанием получают одинаковый первый отказ каждой машины"""
    firsts = []
    for name in ("baseline", "alt1a_extra_crew"):
        cfg = config_with({**read_raw(CONFIG_DIR / f"{name}.yaml"), **SHORT})
        net, depots, whs = from_config(cfg)
        sim = Simulator(cfg, net, depots, whs, build_buses(cfg, net), rep=0)
        sim.run()
        first = {}
        for bd in sim.breakdowns:
            first.setdefault(bd.bus.id, bd.created_at)
        firsts.append(first)
    assert firsts[0] == firsts[1]


def test_stress_raises_failure_rate_of_share():
    cfg = config_with({"name": "s", "fleet": {"stress": {"share": 0.3, "vehicle_type": "bus",
                                                         "rate_multiplier": 2.0}}})
    net, *_ = from_config(cfg)
    buses = build_buses(cfg, net)
    hot = [b for b in buses if b.failure_rate > cfg.fleet.failure_rate_per_h]
    n_bus = sum(b.vehicle_type == "bus" for b in buses)
    assert len(hot) == round(0.3 * n_bus)
    assert all(b.vehicle_type == "bus" for b in hot)


def test_runner_reaches_min_cycles():
    cfg = load_config()
    df = MonteCarloRunner(cfg, n_reps=2).run(keep_details=False)
    assert (df["cycles"] >= cfg.simulation.min_cycles).all()     # п. 6.3: ≥ 1000 циклов


# --- статистика ---

def test_mean_ci_covers_true_mean():
    rng = np.random.default_rng(1)
    covered = sum(lo <= 5 <= hi for lo, hi in
                  (mean_ci(rng.normal(5, 1, 20))[1:] for _ in range(400)))
    assert 0.92 <= covered / 400 <= 0.98


def test_required_replications():
    x = np.array([9.0, 10.0, 11.0] * 10)
    n = required_replications(x, 0.05)
    assert n >= 2
    assert required_replications(x, 0.01) > n


# --- этап 7: «один фактор за раз» ---

def _diff_keys(a, b, prefix=""):
    keys = set()
    for k in set(a) | set(b):
        if isinstance(a.get(k), dict) and isinstance(b.get(k), dict):
            keys |= _diff_keys(a[k], b[k], f"{prefix}{k}.")
        elif a.get(k) != b.get(k):
            keys.add(prefix + k)
    return keys


@pytest.mark.parametrize("name, factor", [
    ("alt1a_extra_crew", {"crews"}),
    ("alt1b_safety_stock", {"warehouses"}),
    ("alt2_new_warehouse", {"warehouses"}),
    ("alt3_stress", {"fleet.stress"}),
    ("training_C1", {"crews"}),
])
def test_scenario_changes_one_factor(name, factor):
    base = read_raw(CONFIG_DIR / "baseline.yaml")
    alt = read_raw(CONFIG_DIR / f"{name}.yaml")
    changed = _diff_keys(base, alt) - {"name"}
    assert changed, "сценарий ничего не меняет"
    # все изменения лежат внутри одного заявленного фактора
    assert {next(f for f in factor if k == f or k.startswith(f + ".")) for k in changed} == factor
