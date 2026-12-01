import networkx as nx
import pytest

from src.config import NetworkParams
from src.crew_network import (LINK, PROXIMITY, ROUTE, CrewNetwork, add_proximity_edges,
                              merge_paired_stops)
from src.entities import Depot
from src.graph_builder import OUT_EDGES, OUT_NODES, haversine

LAT0, LNG0 = 56.10, 47.20
STEP = 0.009        # ~560 м по долготе на широте 56°


def _params(**kw):
    p = dict(nodes_csv="", edges_csv="", pair_merge_m=150, proximity_radius_m=300,
             circuity=1.3, crew_speed_kmh=30)
    p.update(kw)
    return NetworkParams(**p)


def _routes(stops, edges):
    """Граф в формате graph_builder: stops = {stid: (name, lat, lng)}, edges = [(u, v, vids)]"""
    G = nx.DiGraph()
    for n, (name, lat, lng) in stops.items():
        G.add_node(n, name=name, lat=lat, lng=lng)
    for u, v, vids in edges:
        a, b = G.nodes[u], G.nodes[v]
        d = haversine(a["lat"], a["lng"], b["lat"], b["lng"])
        for x, y in ((u, v), (v, u)):
            G.add_edge(x, y, weight=d, routes=set(vids), n_routes=len(vids))
    return G


def _line(n=5):
    """Цепочка остановок 1..n с шагом ~560 м, по ней ходит машина 'a'"""
    stops = {i: (f"s{i}", LAT0, LNG0 + STEP * i) for i in range(1, n + 1)}
    return _routes(stops, [(i, i + 1, {"a"}) for i in range(1, n)])


def test_merge_paired_stops():
    stops = {1: ("Рынок", LAT0, LNG0), 2: ("«Рынок»", LAT0 + 0.0005, LNG0),   # ~55 м — склеить
             3: ("Рынок", LAT0 + 0.01, LNG0),                               # ~1.1 км — нет
             4: ("Школа", LAT0, LNG0 + STEP)}
    G_routes = _routes(stops, [(1, 4, {"a"}), (2, 4, {"b"}), (1, 2, {"c"}), (3, 4, {"a"})])
    G, stid_map = merge_paired_stops(G_routes, 150)
    assert stid_map[2] == 1 and stid_map[3] == 3
    assert set(G) == {1, 3, 4}
    assert G.nodes[1]["stids"] == (1, 2)
    assert not G.has_edge(1, 1)                       # перегон 1–2 стал петлёй и удалён
    assert G[1][4]["vids"] == {"a", "b"} and G[1][4]["n_routes"] == 2


def test_proximity_edges_only_within_radius():
    stops = {1: ("a", LAT0, LNG0), 2: ("b", LAT0 + 0.002, LNG0),   # 1–2: ~220 м
             3: ("c", LAT0 + 0.006, LNG0)}                         # 2–3: ~445 м, 1–3: ~670 м
    G, _ = merge_paired_stops(_routes(stops, []), 150)
    assert add_proximity_edges(G, 300, 1.3) == 1
    assert G.has_edge(1, 2) and not G.has_edge(2, 3) and not G.has_edge(1, 3)
    d = haversine(LAT0, LNG0, LAT0 + 0.002, LNG0)
    assert G[1][2]["kind"] == PROXIMITY
    assert G[1][2]["length_m"] == pytest.approx(d * 1.3, rel=0.01)


def test_travel_time_route_and_via():
    net = CrewNetwork(_line(5), _params())
    t12 = net.G[1][2]["time_h"]
    assert t12 == pytest.approx(net.G[1][2]["length_m"] / 1000 / 30)
    assert net.route(1, 5) == [1, 2, 3, 4, 5]
    assert net.travel_time(1, 5) == pytest.approx(4 * t12, rel=0.01)
    path = net.route_via(1, 5, 3)
    assert path == [1, 2, 3, 4, 5, 4, 3]
    assert net.path_time(path) == pytest.approx(net.travel_time(1, 5) + net.travel_time(5, 3))


def test_verify_route_detects_wrong_distances():
    net = CrewNetwork(_line(5), _params())
    assert net.verify_route(1)
    dist, paths = net._shortest(1)
    dist[5] += 1.0                                   # испортили результат Дейкстры
    assert not net.verify_route(1)


def test_attach_depot_creates_vertex_with_links():
    net = CrewNetwork(_line(5), _params())
    depot = Depot(id="D", lat=LAT0 + 0.001, lng=LNG0 + STEP * 3)   # ~110 м от остановки 3
    net.attach_facility(depot)
    assert depot.node == "D"
    assert set(net.G["D"]) == {3}
    assert net.G["D"][3]["kind"] == LINK
    assert net.nearest_node(depot.lat, depot.lng) == 3
    assert net.verify_route("D")


def test_attach_facility_at_stid_uses_merged_node():
    stops = {1: ("Рынок", LAT0, LNG0), 2: ("Рынок", LAT0 + 0.0005, LNG0), 3: ("x", LAT0, LNG0 + STEP)}
    net = CrewNetwork(_routes(stops, [(2, 3, {"a"})]), _params())
    depot = Depot(id="D", lat=LAT0, lng=LNG0, node=2)
    net.attach_facility(depot)
    assert depot.node == 1                           # остановка 2 склеена с 1


def test_parts_flow_respects_capacity_and_balance():
    # квадрат 1-2-3-4: склад в 1, депо в 3; по каждому ребру не больше 3 деталей
    stops = {1: ("a", LAT0, LNG0), 2: ("b", LAT0, LNG0 + STEP),
             3: ("c", LAT0 + 0.005, LNG0 + STEP), 4: ("d", LAT0 + 0.005, LNG0)}
    G = _routes(stops, [(1, 2, {"v"}), (2, 3, {"v"}), (3, 4, {"v"}), (4, 1, {"v"})])
    net = CrewNetwork(G, _params(proximity_radius_m=1))
    supply, demand = {1: 10}, {3: 5}
    flow, cost = net.parts_flow(supply, demand, capacity=3)
    assert net.check_flow(flow, supply, demand, 3)
    assert max(flow.values()) <= 3
    assert flow.get((1, 2), 0) + flow.get((1, 4), 0) == 5     # поток разделился на два пути
    assert cost > 0
    broken = dict(flow)
    broken[(1, 2)] = broken.get((1, 2), 0) + 1
    assert not net.check_flow(broken, supply, demand, 3)
    with pytest.raises(ValueError):
        net.parts_flow({1: 2}, {3: 5}, capacity=3)


def test_failure_weights_and_best_site():
    net = CrewNetwork(_line(5), _params(proximity_radius_m=1))
    w = net.failure_weights()
    assert sum(w.values()) == pytest.approx(1)
    assert w[3] > w[1]                               # у внутренней остановки два перегона
    assert net.best_site(set(net.stops), w) == 3     # 1-медиана цепочки — середина


def test_zones_assign_nearest_center():
    net = CrewNetwork(_line(5), _params(proximity_radius_m=1))
    zones = net.zones([1, 5])
    assert zones[2] == 1 and zones[4] == 5


@pytest.mark.skipif(not (OUT_NODES.exists() and OUT_EDGES.exists()), reason="нет data/*.csv")
def test_real_network():
    from src.config import load_config
    from src.crew_network import from_config

    cfg = load_config()
    net, depots, warehouses = from_config(cfg)
    m = net.metrics()
    assert m["components"] == 1                      # рёбра близости связали всю сеть
    assert m["edges_route"] > 0 and m["edges_proximity"] > 0
    for f in [*depots, *warehouses]:
        assert net.verify_route(f.node)
    kinds = {k for *_, k in net.G.edges(data="kind")}
    assert kinds == {ROUTE, PROXIMITY, LINK}
