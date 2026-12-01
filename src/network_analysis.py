# src/network_analysis.py
"""
Анализ сервисной сети G (этап 3, п. 3.1–3.6 задания): построение, маршруты с проверкой
оптимальности, поток деталей, характеристики, зоны и кандидаты на размещение склада.
Результаты — results/network_*, рисунки — report/figures/.
"""
import json
import math
import sys

import networkx as nx
import pandas as pd

from src.config import load_config
from src.crew_network import from_config
from src.graph_builder import load_graph_csv
from src.snapshot import load_fleet
from src.viz import (FIG_DIR, RESULTS_DIR, plot_clusters, plot_critical, plot_crew_map,
                     plot_network_structure, plot_vertex_map, plot_vertex_types)


def route_graph_metrics(G_routes):
    """Те же характеристики для исходного графа маршрутов — для сравнения с G"""
    U = G_routes.to_undirected()
    return {
        "nodes": U.number_of_nodes(),
        "edges": U.number_of_edges(),
        "components": nx.number_connected_components(U),
        "bridges": sum(1 for _ in nx.bridges(U)),
        "articulation_points": sum(1 for _ in nx.articulation_points(U)),
        "avg_clustering": nx.average_clustering(U),
        "avg_degree": 2 * U.number_of_edges() / U.number_of_nodes(),
    }


def parts_demand_per_day(cfg):
    """Ожидаемое число деталей со склада в сутки по всему парку"""
    counts = load_fleet(cfg.fleet)["type"].value_counts()
    total = 0.0
    for vtype, n in counts.items():
        failures = n * cfg.fleet.failure_rate_per_h * cfg.fleet.hours_per_day
        shares = cfg.failure_shares(vtype)
        total += failures * sum(shares[f.id] for f in cfg.failures
                                if f.id in shares and f.part is not None)
    return total


def warehouse_candidates(network, clusters, warehouses, weights):
    """
    Для каждой зоны — лучшее место склада (1-медиана) и выигрыш, если поставить там
    второй склад: на сколько сократится среднее (по отказам) время доставки детали.
    """
    current = {n: min(network.travel_time(w.node, n) for w in warehouses)
               for n in network.stops}
    base = sum(weights[n] * t for n, t in current.items())
    rows = []
    for i, cluster in enumerate(clusters, 1):
        site = network.best_site(cluster, weights)
        new = sum(weights[n] * min(t, network.travel_time(site, n)) for n, t in current.items())
        rows.append({
            "zone": i, "stops": len(cluster),
            "failure_share": sum(weights[n] for n in cluster),
            "site": site, "site_name": network.G.nodes[site]["name"],
            "delivery_now_min": base * 60, "delivery_new_min": new * 60,
            "gain_min": (base - new) * 60,
        })
    return pd.DataFrame(rows).sort_values("gain_min", ascending=False)


def example_routes(network, depots, warehouses):
    """
    Маршруты 3.2: для каждого депо — самая дальняя остановка; и самый тяжёлый случай
    «депо → склад → место отказа» (худшая остановка при выезде из ближайшего депо).
    """
    rows = []
    for d in depots:
        far = max(network.stops, key=lambda n: network.travel_time(d.node, n))
        rows.append({"case": f"{d.id} → самая дальняя остановка", "from": d.id,
                     "via": "", "to": network.G.nodes[far]["name"],
                     "time_min": network.travel_time(d.node, far) * 60,
                     "hops": len(network.route(d.node, far)) - 1})
    w = warehouses[0]

    def via_time(n):
        return min(network.travel_time(d.node, w.node) for d in depots) + \
            network.travel_time(w.node, n)

    worst = max(network.stops, key=via_time)
    d = min(depots, key=lambda d: network.travel_time(d.node, w.node))
    path = network.route_via(d.node, w.node, worst)
    rows.append({"case": "депо → склад → худшее место отказа", "from": d.id, "via": w.id,
                 "to": network.G.nodes[worst]["name"],
                 "time_min": network.path_time(path) * 60, "hops": len(path) - 1})
    return pd.DataFrame(rows)


def parts_flow_example(network, cfg, depots, warehouses, weights):
    """
    Поток 3.3: склады развозят детали по депо на срок поставки. Потребность депо =
    спрос на детали в его зоне обслуживания × срок поставки (округление вверх).
    """
    zones = network.zones([d.node for d in depots])
    per_day = parts_demand_per_day(cfg)
    demand = {}
    for d in depots:
        share = sum(weights[n] for n, z in zones.items() if z == d.node)
        demand[d.node] = math.ceil(per_day * share * cfg.service.replenish_lead_d)
    supply = {w.node: sum(w.stock.values()) for w in warehouses}
    cap = cfg.network.parts_flow_capacity
    flow, cost = network.parts_flow(supply, demand, cap)
    ok = network.check_flow(flow, supply, demand, cap)
    edges = pd.DataFrame([{"from": network.G.nodes[a]["name"], "to": network.G.nodes[b]["name"],
                           "parts": f, "time_min": network.G[a][b]["time_h"] * 60}
                          for (a, b), f in flow.items()])
    summary = {"parts_per_day": per_day, "supply": sum(supply.values()),
               "demand": {d.id: demand[d.node] for d in depots},
               "capacity": cap, "cost_part_hours": cost, "edges_used": len(flow),
               "check_flow": ok}
    return summary, edges


def run(cfg=None):
    cfg = cfg or load_config()
    RESULTS_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    network, depots, warehouses = from_config(cfg)
    weights = network.failure_weights()

    # 3.2 — проверка оптимальности кратчайших путей из всех депо и складов
    verified = {f.id: network.verify_route(f.node) for f in [*depots, *warehouses]}
    routes = example_routes(network, depots, warehouses)

    # 3.3 — поток деталей
    flow_summary, flow_edges = parts_flow_example(network, cfg, depots, warehouses, weights)

    # 3.4 — характеристики
    metrics = network.metrics()
    bridges, articulation = network.critical_elements()
    betweenness = network.betweenness()
    strength = network.strength()

    # 3.5 — зоны и размещение склада
    clusters = network.clusters(cfg.network.cluster_resolution, cfg.seed)
    cluster_of = {n: i for i, c in enumerate(clusters, 1) for n in c}
    candidates = warehouse_candidates(network, clusters, warehouses, weights)
    sites = [network.best_site(c, weights) for c in clusters]
    zone_of = network.zones([d.node for d in depots])

    nodes = pd.DataFrame([{
        "node": n, "name": network.G.nodes[n]["name"],
        "stids": ";".join(map(str, network.G.nodes[n]["stids"])),
        "lat": round(network.G.nodes[n]["lat"], 6), "lng": round(network.G.nodes[n]["lng"], 6),
        "degree": network.stops_graph().degree(n), "strength": strength[n],
        "betweenness": round(betweenness[n], 5), "failure_weight": round(weights[n], 6),
        "zone": cluster_of[n], "depot_zone": zone_of[n],
        "articulation": n in set(articulation),
    } for n in network.stops])

    summary = {
        "route_graph": route_graph_metrics(load_graph_csv()),
        "crew_network": metrics,
        "proximity_edges_added": network.n_proximity,
        "routes_verified": verified,
        "parts_flow": flow_summary,
        "zones": len(clusters),
        "best_warehouse_site": candidates.iloc[0].to_dict(),
    }
    (RESULTS_DIR / "network_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    nodes.to_csv(RESULTS_DIR / "network_nodes.csv", index=False)
    routes.to_csv(RESULTS_DIR / "network_routes.csv", index=False)
    flow_edges.to_csv(RESULTS_DIR / "parts_flow.csv", index=False)
    candidates.to_csv(RESULTS_DIR / "warehouse_candidates.csv", index=False)

    plot_network_structure(network, depots, warehouses, FIG_DIR / "network_structure.png")
    plot_critical(network, bridges, articulation, betweenness, depots,
                  FIG_DIR / "network_critical.png")
    plot_clusters(network, clusters, sites, depots, warehouses, FIG_DIR / "network_clusters.png")
    plot_crew_map(network, clusters, sites, bridges, depots, warehouses,
                  RESULTS_DIR / "network_map.html")
    plot_vertex_types(network, articulation, warehouses, FIG_DIR / "network_vertex_types.png")
    plot_vertex_map(network, articulation, warehouses, RESULTS_DIR / "vertex_map.html")
    return summary, nodes, routes, candidates


def main():
    summary, nodes, routes, candidates = run()
    m = summary["crew_network"]
    print(f"Сеть G: {m['nodes']} вершин, {m['edges_route']} перегонов + "
          f"{m['edges_proximity']} рёбер близости; мостов {m['bridges']}, "
          f"кластеризация {m['avg_clustering']:.3f}")
    print(f"Проверка Дейкстры (Беллман — Форд): {summary['routes_verified']}")
    print(f"Поток деталей: {summary['parts_flow']}")
    print(routes.to_string(index=False))
    print(candidates.head(5).to_string(index=False))


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    main()
