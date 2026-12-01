# src/markov_analysis.py
"""
Аналитическая модель графа H для базового сценария (этап 4, п. 4.1–4.5 задания):
интенсивности из конфига и сети G → Q по типам машин → π, K_г, MTTR, сходимость; M/M/c.
Результаты — results/markov_*, рисунки — report/figures/markov_*.png.
"""
import json
import sys

import numpy as np
import pandas as pd

from src.config import load_config
from src.crew_network import from_config
from src.entities import VEHICLE_TYPES
from src.markov import STATE_NAMES, MarkovAnalyzer, State, build_generator, mmc_metrics
from src.snapshot import load_fleet
from src.transitions import expected_on_hand, p_wait_part, spare_availability
from src.viz import FIG_DIR, RESULTS_DIR, plot_markov_convergence, plot_markov_recovery, \
    plot_state_diagram


def network_times(network, depots, warehouses):
    """Средние по отказам (вес — доля отказов в вершине) времена из сети G"""
    w = network.failure_weights()
    crew = sum(w[n] * min(network.travel_time(d.node, n) for d in depots) for n in network.stops)
    part = sum(w[n] * min(network.travel_time(x.node, n) for x in warehouses)
               for n in network.stops)
    return {"crew_travel_h": crew, "part_delivery_h": part,
            # время бригады = длина / её скорость, отсюда средний путь буксировки до депо
            "tow_km": crew * network.cfg.crew_speed_kmh}


def fleet_profile(cfg):
    """Число машин по типам и средний приоритет E (малочисленные маршруты — 0.8)"""
    fleet = load_fleet(cfg.fleet)
    route_size = fleet["rnum"].map(fleet["rnum"].value_counts())
    pr = cfg.fleet.priority
    E = np.where(route_size <= cfg.fleet.low_frequency_max_vehicles, pr["low_frequency"],
                 fleet["type"].map(pr))
    fleet = fleet.assign(E=E)
    return {t: {"n": int((fleet["type"] == t).sum()), "E": float(fleet.loc[fleet["type"] == t, "E"].mean())}
            for t in VEHICLE_TYPES}


def part_availability(cfg, profile):
    """
    A по каждой детали: средний запас под рукой при (s, S) / спрос за срок поставки.
    Аналитическое приближение; в имитации A считается по текущему запасу (этап 5).
    """
    lead = cfg.service.replenish_lead_d
    A = {}
    for t, info in profile.items():
        failures_day = info["n"] * cfg.fleet.failure_rate_per_h * cfg.fleet.hours_per_day
        for f in cfg.failures:
            shares = cfg.failure_shares(t)
            if f.id not in shares or f.part is None:
                continue
            part = cfg.part_for(f, t)
            mu = failures_day * shares[f.id] * lead
            on_hand = sum(expected_on_hand(w.reorder_point.get(part.id, 0), w.stock.get(part.id, 0), mu)
                          for w in cfg.warehouses)
            A[part.id] = spare_availability(on_hand, mu)
    return A


def type_parameters(cfg, vtype, E, A, times, crew_wait_h):
    """Параметры цепи для типа машины: ветвления после диагностики и средние времена"""
    shares = cfg.failure_shares(vtype)
    failures = [f for f in cfg.failures if f.id in shares]
    skill = np.mean([c.skill for c in cfg.crews])
    p_evac = sum(shares[f.id] for f in failures if f.evacuate)
    p_wait = sum(shares[f.id] * p_wait_part(A[cfg.part_for(f, vtype).id], f.criticality, E)
                 for f in failures if f.part is not None)
    online = [f for f in failures if not f.evacuate]
    t_rep = sum(shares[f.id] * f.repair_h for f in online) / sum(shares[f.id] for f in online)
    srv = cfg.service
    return {
        "lambda": cfg.fleet.failure_rate_per_h,
        "T_crew": crew_wait_h + times["crew_travel_h"],
        "T_diag": srv.diag_h,
        "p_evac": p_evac, "p_wait_part": p_wait,
        "T_part": srv.part_load_h + times["part_delivery_h"],
        "T_rep": t_rep / skill,
        "T_tow": srv.tow_time_h(times["tow_km"]),
        "T_depot": sum(shares[f.id] * f.repair_h for f in failures if f.evacuate) / p_evac
        if p_evac else 0.0,
        "T_ctrl": srv.control_h, "q": srv.repeat_prob, "E": E,
    }


def rates_from(p):
    """Интенсивности переходов графа H, 1/ч"""
    S = State
    r = {
        (S.WORK, S.WAIT_CREW): p["lambda"],
        (S.WAIT_CREW, S.DIAG): 1 / p["T_crew"],
        (S.DIAG, S.REPAIR): (1 - p["p_evac"] - p["p_wait_part"]) / p["T_diag"],
        (S.WAIT_PART, S.REPAIR): 1 / p["T_part"],
        (S.REPAIR, S.CONTROL): 1 / p["T_rep"],
        (S.CONTROL, S.WORK): (1 - p["q"]) / p["T_ctrl"],
        (S.CONTROL, S.REPAIR): p["q"] / p["T_ctrl"],
    }
    if p["p_wait_part"] > 0:
        r[(S.DIAG, S.WAIT_PART)] = p["p_wait_part"] / p["T_diag"]
    if p["p_evac"] > 0:
        r[(S.DIAG, S.TOW)] = p["p_evac"] / p["T_diag"]
        r[(S.TOW, S.DEPOT_REPAIR)] = 1 / p["T_tow"]
        r[(S.DEPOT_REPAIR, S.CONTROL)] = 1 / p["T_depot"]
    return r


def crew_service_time(p):
    """
    Занятость бригады на заявке, ч: дорога, диагностика, ожидание детали вместе с машиной,
    ремонт и контроль (с повторами 1 / (1 − q)) или буксировка. Обратный путь не учитывается:
    следующий выезд — с текущего места. p — параметры без очереди (T_crew = дорога).
    """
    online = (p["T_rep"] + p["T_ctrl"]) / (1 - p["q"])
    return (p["T_crew"] + p["T_diag"] + p["p_wait_part"] * p["T_part"]
            + (1 - p["p_evac"]) * online + p["p_evac"] * p["T_tow"])


def crew_queue(cfg, profile, params_no_wait):
    """M/M/c: поток отказов всего парка, c = число бригад; μ — по средней занятости"""
    lam = sum(info["n"] for info in profile.values()) * cfg.fleet.failure_rate_per_h
    n = {t: info["n"] for t, info in profile.items()}
    service = sum(n[t] * crew_service_time(params_no_wait[t]) for t in n) / sum(n.values())
    c = len(cfg.crews)
    return lam, 1 / service, c, mmc_metrics(lam, 1 / service, c)


def zone_queues(network, depots, lam, mu):
    """
    Нижняя граница кооперации: каждая бригада обслуживает только свою зону (M/M/1),
    поток зоны = λ × доля отказов в ней. M/M/c (общая очередь) — верхняя граница.
    """
    w = network.failure_weights()
    zones = network.zones([d.node for d in depots])
    rows = {}
    for d in depots:
        share = sum(w[n] for n, z in zones.items() if z == d.node)
        rows[d.id] = {"share": share, **mmc_metrics(lam * share, mu, 1)}
    return rows


def run(cfg=None):
    cfg = cfg or load_config()
    RESULTS_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    network, depots, warehouses = from_config(cfg)
    times = network_times(network, depots, warehouses)
    profile = fleet_profile(cfg)
    A = part_availability(cfg, profile)

    # Сначала без очереди — чтобы оценить занятость бригады и W_q по M/M/c
    base = {t: type_parameters(cfg, t, profile[t]["E"], A, times, 0.0) for t in VEHICLE_TYPES}
    lam, mu, c, mmc = crew_queue(cfg, profile, base)
    params = {t: type_parameters(cfg, t, profile[t]["E"], A, times, mmc["Wq"]) for t in VEHICLE_TYPES}
    zones = zone_queues(network, depots, lam, mu)

    per_type, generators = {}, {}
    for t, p in params.items():
        Q = build_generator(rates_from(p))
        an = MarkovAnalyzer(Q)
        pi = an.stationary()
        mttr = an.mean_recovery_time()
        p0_fail = np.eye(len(State))[State.WAIT_CREW]
        per_type[t] = {
            "n": profile[t]["n"], "params": p,
            "irreducible": an.is_irreducible(),
            "recurrent_classes": [[STATE_NAMES[s] for s in sorted(c_)] for c_ in an.recurrent_classes()],
            "pi": {STATE_NAMES[s]: float(pi[s]) for s in State},
            "pi_Q_residual": float(np.abs(pi @ Q).max()),
            "availability": an.availability(),
            "mttr_h": mttr,
            # проверка: для цепи «работа ↔ восстановление» K_г = MTBF / (MTBF + MTTR)
            "availability_check": (1 / p["lambda"]) / (1 / p["lambda"] + mttr),
            "mean_sojourn_h": {STATE_NAMES[s]: v for s, v in an.mean_sojourn().items()},
            "convergence_h": an.convergence_time(p0_fail),
        }
        generators[t] = (Q, an)
        pd.DataFrame(Q, index=[s.name for s in State], columns=[s.name for s in State]) \
            .to_csv(RESULTS_DIR / f"markov_Q_{t}.csv", float_format="%.6g")

    n_total = sum(profile[t]["n"] for t in VEHICLE_TYPES)
    fleet = {
        "availability": sum(profile[t]["n"] * per_type[t]["availability"] for t in VEHICLE_TYPES) / n_total,
        "mttr_h": sum(profile[t]["n"] * per_type[t]["mttr_h"] for t in VEHICLE_TYPES) / n_total,
        "vehicles_down": sum(profile[t]["n"] * (1 - per_type[t]["availability"]) for t in VEHICLE_TYPES),
    }
    crews_table = pd.DataFrame([{"crews": k, **mmc_metrics(lam, mu, k)} for k in range(1, 8)])
    crews_table.to_csv(RESULTS_DIR / "mmc_crews.csv", index=False)

    summary = {"network_times": times, "part_availability": A, "fleet_profile": profile,
               "mmc": {"lambda_per_h": lam, "mu_per_h": mu, "service_h": 1 / mu, "c": c, **mmc},
               "zone_mm1": zones,
               "per_type": per_type, "fleet": fleet}
    (RESULTS_DIR / "markov_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

    plot_state_diagram(generators["bus"][0], per_type["bus"], FIG_DIR / "markov_states.png")
    plot_markov_recovery({t: g[1] for t, g in generators.items()}, FIG_DIR / "markov_recovery.png")
    plot_markov_convergence({t: g[1] for t, g in generators.items()},
                            FIG_DIR / "markov_convergence.png")
    return summary, crews_table


def main():
    summary, crews = run()
    for t, r in summary["per_type"].items():
        print(f"{t}: K_г = {r['availability']:.5f} (проверка {r['availability_check']:.5f}), "
              f"MTTR = {r['mttr_h']:.2f} ч, неприводима: {r['irreducible']}, "
              f"сходимость {r['convergence_h']:.0f} ч")
    m = summary["mmc"]
    print(f"M/M/{m['c']}: λ = {m['lambda_per_h']:.3f}/ч, занятость {m['service_h']:.2f} ч, "
          f"ρ = {m['rho']:.3f}, P(ожидания) = {m['p_wait']:.3f}, W_q = {m['Wq'] * 60:.1f} мин")
    for d, z in summary["zone_mm1"].items():
        print(f"  зона {d}: доля {z['share']:.3f}, ρ = {z['rho']:.3f}, W_q = {z['Wq'] * 60:.1f} мин")
    print(f"Парк: K_г = {summary['fleet']['availability']:.5f}, "
          f"в среднем на ремонте {summary['fleet']['vehicles_down']:.1f} машин")
    print(crews.round(4).to_string(index=False))


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    main()
