"""Точка входа: полный запуск baseline (python main.py)"""
import sys

from src.config import load_config
from src.graph_builder import OUT_NODES, OUT_EDGES, build_graph, load_graph_csv

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")


def main():
    cfg = load_config()
    print(f"Сценарий {cfg.name}: бригад {len(cfg.crews)}, складов {len(cfg.warehouses)}, "
          f"seed {cfg.seed}")

    # Граф берём из data/, если его нет — строим из сырых JSON
    if OUT_NODES.exists() and OUT_EDGES.exists():
        G = load_graph_csv()
        print(f"Граф загружен из data/: узлов {G.number_of_nodes()}, рёбер {G.number_of_edges()}")
    else:
        G = build_graph()


if __name__ == "__main__":
    main()
