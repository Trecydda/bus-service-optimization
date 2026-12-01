# src/experiments.py
"""
Эксперименты этапов 5–6: чувствительность P_wait, базовый прогон с проверкой числа
репликаций, сверка имитации с аналитикой, распространение задержки, критические
элементы, рост интенсивности отказов. Результаты — results/sim_*, рисунки — report/figures/.
"""
import json
import math
import sys

import numpy as np
import pandas as pd

from src.config import config_with, load_config, read_raw, BASELINE
from src.crew_network import from_config
from src.entities import VEHICLE_TYPES
from src.markov import MarkovAnalyzer, build_generator, mmc_metrics
from src.markov_analysis import (crew_queue, fleet_profile, network_times, rates_from,
                                 type_parameters)
from src.simulation import MonteCarloRunner
from src.stats import mean_ci, required_replications, summarize
from src.transitions import p_wait_part
from src.viz import (FIG_DIR, RESULTS_DIR, plot_critical_elements, plot_p_wait_sensitivity,
                     plot_recovery_hist, plot_stock_sensitivity, plot_stress)

MAX_REPS = 200


def _ci(x):
    m, lo, hi = mean_ci(x)
    return {"mean": m, "ci_low": lo, "ci_high": hi}


# --- 5.6: валидация и чувствительность формулы P_wait ---

def p_wait_validation(cfg):
    """Крайние случаи для всех сочетаний U (виды отказов) и E (типы машин)"""
    rows = []
    for f in cfg.failures:
        if f.part is None:
            continue
        for kind, E in cfg.fleet.priority.items():
            rows.append({"failure": f.id, "U": f.criticality, "E": E, "priority": kind,
                         "P(A=1)": p_wait_part(1.0, f.criticality, E),
                         "P(A=0.5)": p_wait_part(0.5, f.criticality, E),
                         "P(A=0)": p_wait_part(0.0, f.criticality, E)})
    df = pd.DataFrame(rows)
    ok = bool((df["P(A=1)"] < 1e-9).all() and (abs(df["P(A=0)"] - 1) < 1e-9).all()
              and ((df["P(A=0.5)"] > 0) & (df["P(A=0.5)"] < 1)).all())
    return df, ok


# --- 6.2–6.4: базовый прогон ---

def run_baseline(cfg):
    """Пилотные прогоны → критерий достаточности по MTTR → при необходимости добор"""
    runner = MonteCarloRunner(cfg)
    runs = runner.run(keep_log=True)
    need = required_replications(runs["mttr_h"], cfg.simulation.rel_precision,
                                 cfg.simulation.confidence)
    if need > len(runs):
        runner = MonteCarloRunner(cfg, n_reps=min(need, MAX_REPS))
        runs = runner.run(keep_log=True)
    return runner, runs, need


# --- 6.5: сверка с аналитикой ---

def _ctmc_mttr(cfg, network, depots, warehouses, A, wq_h):
    profile = fleet_profile(cfg)
    times = network_times(network, depots, warehouses)
    out = {}
    for t in VEHICLE_TYPES:
        p = type_parameters(cfg, t, profile[t]["E"], A, times, wq_h)
        an = MarkovAnalyzer(build_generator(rates_from(p)))
        out[t] = {"n": profile[t]["n"], "mttr_h": an.mean_recovery_time(),
                  "availability": an.availability()}
    n = sum(v["n"] for v in out.values())
    return (sum(v["n"] * v["mttr_h"] for v in out.values()) / n,
            sum(v["n"] * v["availability"] for v in out.values()) / n, profile, times)


def validate_against_ctmc(cfg, n_reps=60):
    """
    Упрощённый случай: деталей вдоволь (A = 1), бригад много (5 на депо, очереди нет),
    заторы выключены. Тогда имитация и цепь H описывают один процесс — MTTR и K_г
    имитации должны накрыть аналитические значения доверительным интервалом.
    Второй опыт: те же условия, но 4 бригады — сравниваем ожидание в очереди с M/M/4.
    """
    big = {p.id: 10_000 for p in cfg.parts}
    stock = {"warehouses": [{"id": w.id, "stid": w.stid, "capacity": 10 ** 6,
                             "stock": big, "reorder_point": {k: 5_000 for k in big}}
                            for w in cfg.warehouses],
             "network": {"congestion_delay_min": 0}}
    crews = [{"id": f"V{d.id}{k}", "depot": d.id} for d in cfg.depots for k in range(5)]
    simple = config_with({"name": "validation", "crews": crews, **stock})
    runner = MonteCarloRunner(simple, n_reps=n_reps)
    runs = runner.run(keep_details=False)
    A = {p.id: 1.0 for p in cfg.parts}
    mttr, avail, profile, times = _ctmc_mttr(simple, runner.network, runner.depots,
                                              runner.warehouses, A, 0.0)
    sim_mttr, sim_av = _ci(runs["mttr_h"]), _ci(runs["availability"])

    # очередь: baseline-бригады, но детали вдоволь и без заторов
    queue_cfg = config_with({"name": "validation_queue", **stock})
    q_runs = MonteCarloRunner(queue_cfg, n_reps=n_reps).run(keep_details=False)
    base = {t: type_parameters(queue_cfg, t, profile[t]["E"], A, times, 0.0) for t in VEHICLE_TYPES}
    lam, mu, c, mmc = crew_queue(queue_cfg, profile, base)
    return {
        "mttr_ctmc_h": mttr, "mttr_sim": sim_mttr,
        "mttr_covered": sim_mttr["ci_low"] <= mttr <= sim_mttr["ci_high"],
        "mttr_rel_error": abs(sim_mttr["mean"] - mttr) / mttr,
        "availability_ctmc": avail, "availability_sim": sim_av,
        "availability_covered": sim_av["ci_low"] <= avail <= sim_av["ci_high"],
        "wq_mmc_min": mmc["Wq"] * 60, "wq_sim_min": {k: v * 60 for k, v in _ci(q_runs["queue_wait_h"]).items()},
        "util_mmc": mmc["rho"], "util_sim": _ci(q_runs["crew_util_mean"]),
        "n_reps": n_reps,
    }


# --- 6.6: распространение задержки и критические элементы ---

def delay_propagation(cfg, n_reps):
    """
    Сбой поставок: срок поставки деталей ×2 (4 сут). Дефицит деталей → бригады чаще
    возвращаются к машинам повторно и дольше заняты → дольше ждут бригаду даже заявки,
    которым деталь не нужна. Сравнение с baseline на общих seed.
    """
    disrupted = config_with({"name": "supply_disruption",
                             "service": {"replenish_lead_d": cfg.service.replenish_lead_d * 2}})
    out = {}
    for name, c in (("baseline", cfg), ("supply_disruption", disrupted)):
        r = MonteCarloRunner(c, n_reps=n_reps)
        runs = r.run()
        out[name] = {
            "mttr_h": _ci(runs["mttr_h"]),
            "share_wait_part": _ci(runs["share_wait_part"]),
            "crew_util_mean": _ci(runs["crew_util_mean"]),
            "queue_wait_nopart_min": _ci([d["queue_wait_nopart_h"] * 60 for d in r.details]),
            "availability": _ci(runs["availability"]),
        }
    return out


def critical_elements(runner):
    """Самые загруженные бригады, дефицитные детали, «аварийные» узлы и виды отказов"""
    det = runner.details
    names = runner.network.G.nodes
    crews = pd.DataFrame([{"crew": c, "depot": next(x.depot for x in runner.cfg.crews if x.id == c),
                           **_ci([d["crew_util"][c] for d in det])} for c in det[0]["crew_util"]])
    parts = pd.DataFrame([{"part": p, "stockout_share": np.mean([d["stockout_share"].get(p, 0) for d in det]),
                           "avg_stock": np.mean([d["avg_stock"].get(p, 0) for d in det])}
                          for p in det[0]["avg_stock"]]).sort_values("stockout_share", ascending=False)
    node_down = pd.Series(dtype=float)
    for d in det:
        node_down = node_down.add(pd.Series(d["node_downtime"]), fill_value=0)
    node_down = (node_down / len(det)).sort_values(ascending=False).head(10)
    nodes = pd.DataFrame({"node": node_down.index, "name": [names[n]["name"] for n in node_down.index],
                          "downtime_h": node_down.values})
    fail = pd.Series(dtype=float)
    for d in det:
        fail = fail.add(pd.Series(d["downtime_by_failure"]), fill_value=0)
    fail = (fail / fail.sum()).sort_values(ascending=False)
    return crews, parts, nodes, fail


# --- 6.7: рост интенсивности отказов ---

def stress_forecast(cfg, n_reps):
    """30 % автобусов с λ ×2: загрузка бригад и состояние запасов против baseline"""
    stressed = config_with({"name": "stress", "fleet": {"stress": {"share": 0.3, "vehicle_type": "bus",
                                                                   "rate_multiplier": 2.0}}})
    out = {}
    for name, c in (("baseline", cfg), ("stress", stressed)):
        r = MonteCarloRunner(c, n_reps=n_reps)
        runs = r.run()
        crew_util = {k: np.mean([d["crew_util"][k] for d in r.details]) for k in r.details[0]["crew_util"]}
        stockout = {k: np.mean([d["stockout_share"].get(k, 0) for d in r.details])
                    for k in r.details[0]["avg_stock"]}
        out[name] = {"kpi": {k: _ci(runs[k]) for k in ("mttr_h", "availability", "crew_util_mean",
                                                          "crew_util_max", "share_wait_part",
                                                          "orders", "cost_per_day")},
                     "crew_util": crew_util, "stockout": stockout}
    return out


# --- влияние запасов на ожидание детали (рекомендации по запасу) ---

def stock_sensitivity(cfg, factors=(0.5, 0.75, 1.0, 1.5, 2.0, 3.0), n_reps=20):
    """Точка заказа s и максимум S умножаются на k; остальное — как в baseline"""
    rows = []
    base_w = read_raw(BASELINE)["warehouses"]
    for k in factors:
        whs = []
        for w in base_w:
            S = {p: max(1, math.ceil(q * k)) for p, q in w["stock"].items()}
            s = {p: min(S[p] - 1, max(0, math.ceil(q * k))) for p, q in w["reorder_point"].items()}
            whs.append({**w, "stock": S, "reorder_point": s, "capacity": max(w["capacity"], sum(S.values()))})
        c = config_with({"name": f"stock_x{k}", "warehouses": whs})
        runs = MonteCarloRunner(c, n_reps=n_reps).run(keep_details=False)
        row = {"factor": k, "units_max": sum(sum(w["stock"].values()) for w in whs)}
        for kpi in ("share_wait_part", "mttr_h", "availability", "stockout_share", "cost_holding",
                    "cost_downtime", "cost_per_day"):
            m, lo, hi = mean_ci(runs[kpi])
            row.update({kpi: m, f"{kpi}_lo": lo, f"{kpi}_hi": hi})
        rows.append(row)
    return pd.DataFrame(rows)


def run(cfg=None):
    cfg = cfg or load_config()
    RESULTS_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    pw, pw_ok = p_wait_validation(cfg)
    pw.to_csv(RESULTS_DIR / "p_wait_validation.csv", index=False)
    plot_p_wait_sensitivity(cfg, FIG_DIR / "p_wait_sensitivity.png")

    runner, runs, need = run_baseline(cfg)
    runs.to_csv(RESULTS_DIR / "sim_baseline_runs.csv", index=False)
    summary = summarize(runs, cfg.simulation.confidence)
    summary.to_csv(RESULTS_DIR / "sim_baseline_summary.csv")
    runner.log.to_csv(RESULTS_DIR / "event_log_baseline.csv", index=False)
    restore = np.concatenate([d["restore_h"] for d in runner.details])

    validation = validate_against_ctmc(cfg)
    plot_recovery_hist(restore, summary.loc["mttr_h", "mean"], FIG_DIR / "recovery_hist.png")

    crews, parts, nodes, fail = critical_elements(runner)
    crews.to_csv(RESULTS_DIR / "sim_crew_load.csv", index=False)
    parts.to_csv(RESULTS_DIR / "sim_part_shortage.csv", index=False)
    nodes.to_csv(RESULTS_DIR / "sim_node_downtime.csv", index=False)
    fail.rename("downtime_share").to_csv(RESULTS_DIR / "sim_failure_downtime.csv")
    plot_critical_elements(crews, parts, FIG_DIR / "sim_critical.png")

    n = cfg.simulation.n_replications
    propagation = delay_propagation(cfg, n)
    stress = stress_forecast(cfg, n)
    plot_stress(stress, FIG_DIR / "stress.png")
    stock = stock_sensitivity(cfg)
    stock.to_csv(RESULTS_DIR / "stock_sensitivity.csv", index=False)
    plot_stock_sensitivity(stock, FIG_DIR / "stock_sensitivity.png")

    report = {
        "p_wait_edge_cases_ok": pw_ok,
        "replications": {"used": len(runs), "required_for_mttr": need,
                         "rel_precision": cfg.simulation.rel_precision},
        "cycles_per_run": {"min": int(runs["cycles"].min()), "mean": float(runs["cycles"].mean())},
        "restore_quantiles_h": {q: float(np.quantile(restore, q)) for q in (0.5, 0.9, 0.95, 0.99)},
        "validation": validation,
        "delay_propagation": propagation,
        "stress": stress,
        "failure_downtime_share": fail.to_dict(),
    }
    (RESULTS_DIR / "sim_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return report, summary


def main():
    report, summary = run()
    print(summary.round(4).to_string())
    print(json.dumps({k: report[k] for k in ("replications", "cycles_per_run", "validation")},
                     ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    main()
