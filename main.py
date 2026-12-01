"""Точка входа: полный расчёт — граф G, граф H, имитация, сценарии (python main.py)"""
import sys
import time

from src.config import load_config
from src.experiments import run as run_experiments
from src.graph_builder import OUT_NODES, OUT_EDGES, build_graph, load_graph_csv
from src.markov_analysis import run as run_markov_analysis
from src.network_analysis import run as run_network_analysis
from src.scenarios import run as run_scenarios

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")


def main():
    start = time.time()
    cfg = load_config()
    print(f"Сценарий {cfg.name}: бригад {len(cfg.crews)}, складов {len(cfg.warehouses)}, "
          f"seed {cfg.seed}")

    # Граф берём из data/, если его нет — строим из сырых JSON
    if OUT_NODES.exists() and OUT_EDGES.exists():
        G = load_graph_csv()
        print(f"Граф загружен из data/: узлов {G.number_of_nodes()}, рёбер {G.number_of_edges()}")
    else:
        G = build_graph()

    # Этап 3: сервисная сеть G — маршруты, поток деталей, характеристики, зоны
    summary, *_ = run_network_analysis(cfg)
    m = summary["crew_network"]
    best = summary["best_warehouse_site"]
    print(f"Сеть G: {m['nodes']} вершин, мостов {m['bridges']}, прибытие из депо "
          f"≤ {m['depot_max_time_h'] * 60:.0f} мин; лучшее место 2-го склада — {best['site_name']}")

    # Этап 4: граф H — стационарный режим, K_г, MTTR, бригады как M/M/c
    markov, _ = run_markov_analysis(cfg)
    fleet, mmc = markov["fleet"], markov["mmc"]
    print(f"Граф H: K_г = {fleet['availability']:.4f}, MTTR = {fleet['mttr_h']:.2f} ч; "
          f"M/M/{mmc['c']}: ρ = {mmc['rho']:.2f}, W_q = {mmc['Wq'] * 60:.1f} мин")

    # Этапы 5–6: связь G ↔ H, имитация baseline, сверка с аналитикой, стресс
    sim, sim_summary = run_experiments(cfg)
    v = sim["validation"]
    print(f"Имитация baseline ({sim['replications']['used']} прогонов, ≥ "
          f"{sim['cycles_per_run']['min']} циклов): MTTR = {sim_summary.loc['mttr_h', 'mean']:.2f} ч "
          f"[{sim_summary.loc['mttr_h', 'ci_low']:.2f}; {sim_summary.loc['mttr_h', 'ci_high']:.2f}], "
          f"K_г = {sim_summary.loc['availability', 'mean']:.4f}")
    print(f"Сверка с CTMC: MTTR {v['mttr_ctmc_h']:.3f} ч ∈ ДИ имитации — {bool(v['mttr_covered'])}")

    # Этап 7: сценарии и управленческие вопросы
    _, _, _, answers = run_scenarios()
    print(f"Сценарии: предпочтителен {answers['preferred']}; обучать — {answers['q3_best']}; "
          f"склад — {answers['q2_warehouse']['best_site']['site_name']}")
    print(f"Готово за {time.time() - start:.0f} с. Результаты — results/, рисунки — report/figures/")


if __name__ == "__main__":
    main()
