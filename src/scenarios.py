# src/scenarios.py
"""
Сценарный эксперимент (этап 7): baseline и альтернативы на общих seed (общие случайные
числа), сводная таблица KPI с 95 % ДИ, парные разности с baseline, критерий предпочтения,
ответы на три управленческих вопроса. Результаты — results/scenarios/, рисунки — report/figures/.
"""
import json
import sys

import numpy as np
import pandas as pd

from src.config import CONFIG_DIR, config_with, load_config, read_raw
from src.simulation import MonteCarloRunner
from src.stats import mean_ci, required_replications
from src.viz import FIG_DIR, RESULTS_DIR, plot_scenarios, plot_training, plot_warehouse_sites

SCENARIOS = {
    "baseline": "Baseline",
    "alt1a_extra_crew": "Альт. 1а: +1 бригада (D1)",
    "alt1b_safety_stock": "Альт. 1б: страховой запас +2",
    "alt2_new_warehouse": "Альт. 2: 2-й склад у ТЮЗ",
    "alt3_stress": "Альт. 3а: стресс (30 % автобусов λ×2)",
    "alt3b_stress_safety_stock": "Альт. 3б: стресс + страховой запас",
    "training_C1": "Обучение C1 (D1)",
    "training_C2": "Обучение C2 (D2)",
    "training_C3": "Обучение C3 (D3)",
    "training_C4": "Обучение C4 (D4)",
}
# с чем сравнивать попарно: стресс-решение — с самим стрессом
REFERENCE = {"alt3b_stress_safety_stock": "alt3_stress"}
KPIS = {
    "mttr_h": "MTTR, ч",
    "availability": "K_г",
    "wait_crew_h": "ожидание бригады, ч",
    "share_wait_part": "доля с ожиданием детали",
    "crew_util_mean": "загрузка бригад ρ",
    "crew_util_max": "загрузка самой занятой бригады",
    "cost_per_day": "затраты, ₽/сут",
}
OUT_DIR = RESULTS_DIR / "scenarios"


class ScenarioRunner:
    def __init__(self, names=None, n_reps=None):
        self.names = list(names or SCENARIOS)
        self.configs = {n: load_config(CONFIG_DIR / f"{n}.yaml") for n in self.names}
        self.n_reps = n_reps or self.configs["baseline"].simulation.n_replications
        self.runs = {}

    def run_all(self):
        """Все сценарии с одинаковым набором seed: прогон rep = 0..n−1 у всех один и тот же"""
        for name, cfg in self.configs.items():
            self.runs[name] = MonteCarloRunner(cfg, n_reps=self.n_reps).run(keep_details=False)
        return self.runs

    def enough_replications(self):
        """Критерий достаточности по MTTR для каждого сценария"""
        base = self.configs["baseline"].simulation
        return {n: required_replications(df["mttr_h"], base.rel_precision, base.confidence)
                for n, df in self.runs.items()}

    def compare(self):
        """Сводная таблица KPI: среднее и 95 % ДИ по каждому сценарию"""
        rows = []
        for name, df in self.runs.items():
            row = {"scenario": name, "title": SCENARIOS.get(name, name)}
            for k in KPIS:
                m, lo, hi = mean_ci(df[k])
                row.update({k: m, f"{k}_lo": lo, f"{k}_hi": hi})
            rows.append(row)
        return pd.DataFrame(rows)

    def differences(self):
        """
        Парные разности «сценарий − эталон» по прогонам с одним seed и их 95 % ДИ.
        Разность значима, если ДИ не содержит 0.
        """
        rows = []
        for name, df in self.runs.items():
            ref = REFERENCE.get(name, "baseline")
            if name == ref:
                continue
            base = self.runs[ref]
            for k in KPIS:
                d = df[k].to_numpy() - base[k].to_numpy()
                m, lo, hi = mean_ci(d)
                rows.append({"scenario": name, "reference": ref, "kpi": k, "diff": m,
                             "ci_low": lo, "ci_high": hi, "significant": not (lo <= 0 <= hi),
                             "rel": m / base[k].mean()})
        return pd.DataFrame(rows)

    def preferred(self, summary, diffs):
        """
        Критерий предпочтения: минимум затрат при K_г не ниже эталона (разность K_г
        не значимо отрицательна). Стресс-сценарии — внешние условия, не решения.
        """
        ok = []
        for name in summary["scenario"]:
            if name == "baseline" or name.startswith("alt3"):
                continue
            k = diffs[(diffs.scenario == name) & (diffs.kpi == "availability")].iloc[0]
            if k["ci_high"] >= 0:
                ok.append(name)
        cand = summary[summary.scenario.isin(ok + ["baseline"])]
        return cand.sort_values("cost_per_day").iloc[0]["scenario"], ok

    def save(self, out_dir=OUT_DIR):
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, df in self.runs.items():
            df.to_csv(out_dir / f"{name}_runs.csv", index=False)


def warehouse_site_study(n_reps, top=5):
    """
    Вопрос «где разместить склад?»: второй склад в каждом из лучших кандидатов
    (1-медианы зон, глава 2) при том же суммарном запасе, что в Альтернативе 2.
    """
    cand = pd.read_csv(RESULTS_DIR / "warehouse_candidates.csv").head(top)
    alt2 = read_raw(CONFIG_DIR / "alt2_new_warehouse.yaml")["warehouses"]
    # контроль: W2 в той же точке, что W1 — отделяет эффект места от эффекта
    # разделения запаса на два независимых пополнения
    control = pd.DataFrame([{"zone": 0, "site": alt2[0]["stid"],
                             "site_name": "контроль: W2 в точке W1", "gain_min": 0.0}])
    cand = pd.concat([cand, control], ignore_index=True)
    rows = []
    for _, c in cand.iterrows():
        whs = [alt2[0], {**alt2[1], "stid": int(c["site"])}]
        cfg = config_with({"name": f"site_{c['site']}", "warehouses": whs})
        df = MonteCarloRunner(cfg, n_reps=n_reps).run(keep_details=False)
        row = {"zone": int(c["zone"]), "site": int(c["site"]), "site_name": c["site_name"],
               "gain_min_analytic": c["gain_min"]}
        for k in ("mttr_h", "availability", "share_wait_part", "cost_per_day"):
            m, lo, hi = mean_ci(df[k])
            row.update({k: m, f"{k}_lo": lo, f"{k}_hi": hi})
        rows.append(row)
    return pd.DataFrame(rows).sort_values("cost_per_day")


def run():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    runner = ScenarioRunner()
    runner.run_all()
    need = runner.enough_replications()
    if max(need.values()) > runner.n_reps:          # добор прогонов для всех — общие seed
        runner = ScenarioRunner(n_reps=min(max(need.values()), 200))
        runner.run_all()
        need = runner.enough_replications()
    runner.save()

    summary = runner.compare()
    diffs = runner.differences()
    best, admissible = runner.preferred(summary, diffs)
    summary.to_csv(RESULTS_DIR / "scenarios_summary.csv", index=False)
    diffs.to_csv(RESULTS_DIR / "scenarios_diff.csv", index=False)

    sites = warehouse_site_study(runner.n_reps)
    sites.to_csv(RESULTS_DIR / "warehouse_sites.csv", index=False)

    plot_scenarios(summary[~summary.scenario.str.startswith("training")], FIG_DIR / "scenarios.png")
    plot_training(diffs[diffs.scenario.str.startswith("training")], FIG_DIR / "training.png")
    plot_warehouse_sites(sites, summary.set_index("scenario").loc["baseline"],
                         FIG_DIR / "warehouse_sites.png")

    def d(name, kpi):
        r = diffs[(diffs.scenario == name) & (diffs.kpi == kpi)].iloc[0]
        return {"diff": r["diff"], "ci": [r["ci_low"], r["ci_high"]], "significant": bool(r["significant"])}

    training = {n: d(n, "cost_per_day") for n in runner.names if n.startswith("training")}
    answers = {
        "replications": {"n": runner.n_reps, "required_mttr": need},
        "preferred": best, "admissible": admissible,
        "q1_crew_vs_stock": {n: {k: d(n, k) for k in ("cost_per_day", "availability", "mttr_h")}
                             for n in ("alt1a_extra_crew", "alt1b_safety_stock")},
        "q2_warehouse": {"alt2": {k: d("alt2_new_warehouse", k) for k in ("cost_per_day", "availability")},
                         "best_site": sites[sites.zone > 0].iloc[0][["site", "site_name"]].to_dict(),
                         "control_same_point": sites[sites.zone == 0].iloc[0][
                             ["cost_per_day", "availability"]].to_dict()},
        "q3_training": training,
        "q3_best": min(training, key=lambda n: training[n]["diff"]),
        "stress": {k: d("alt3_stress", k) for k in KPIS},
        "stress_with_solution": {k: d("alt3b_stress_safety_stock", k) for k in KPIS},
    }
    (RESULTS_DIR / "scenarios_answers.json").write_text(
        json.dumps(answers, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return summary, diffs, sites, answers


def main():
    summary, diffs, sites, answers = run()
    cols = ["scenario", "mttr_h", "availability", "crew_util_max", "share_wait_part", "cost_per_day"]
    print(summary[cols].round(4).to_string(index=False))
    print(json.dumps(answers, ensure_ascii=False, indent=1, default=float)[:3000])


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    main()
