# src/crew_network.py
"""
Граф G — сервисная сеть (этап 3): по ней едут ремонтные бригады и везут детали.

Строится из графа маршрутов: парные остановки «в центр / из центра» склеиваются,
близкие остановки соединяются рёбрами близости (бригада ездит по любым улицам,
а не только по маршрутам), депо и склады привязываются к сети.
Вес ребра — время в пути, ч.
"""
import networkx as nx
import numpy as np
from collections import Counter

from scipy.spatial import cKDTree

from src.entities import Depot, Warehouse
from src.graph_builder import haversine, load_graph_csv
from src.snapshot import to_meters

ROUTE, PROXIMITY, LINK = "route", "proximity", "link"   # виды рёбер
STOP, FACILITY = "stop", "facility"                     # виды вершин
SEC_PER_H = 3600
EPS = 1e-9


def _norm_name(name):
    """Название остановки без регистра, кавычек и лишних пробелов"""
    for ch in '"«»':
        name = name.replace(ch, "")
    return " ".join(name.lower().split())


def merge_paired_stops(G_routes, max_dist_m):
    """
    Склейка одноимённых остановок ближе max_dist_m в одну вершину (система
    непересекающихся множеств). Возвращает неориентированный граф и словарь stid → вершина.
    Вершина — наименьший stid группы, координаты — среднее по группе.
    """
    parent = {n: n for n in G_routes}

    def find(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    by_name = {}
    for n, a in G_routes.nodes(data=True):
        by_name.setdefault(_norm_name(a["name"]), []).append(n)
    for group in by_name.values():
        for i, u in enumerate(group):
            for v in group[i + 1:]:
                a, b = G_routes.nodes[u], G_routes.nodes[v]
                if haversine(a["lat"], a["lng"], b["lat"], b["lng"]) < max_dist_m:
                    ru, rv = find(u), find(v)
                    if ru != rv:
                        parent[max(ru, rv)] = min(ru, rv)

    stid_map = {n: find(n) for n in G_routes}
    G = nx.Graph()
    for root in set(stid_map.values()):
        members = sorted(n for n, r in stid_map.items() if r == root)
        G.add_node(root, kind=STOP, name=G_routes.nodes[root]["name"], stids=tuple(members),
                   lat=float(np.mean([G_routes.nodes[m]["lat"] for m in members])),
                   lng=float(np.mean([G_routes.nodes[m]["lng"] for m in members])))

    for u, v, data in G_routes.edges(data=True):
        a, b = stid_map[u], stid_map[v]
        if a == b:
            continue
        if G.has_edge(a, b):
            e = G[a][b]
            e["vids"] |= data["routes"]
            e["length_m"] = min(e["length_m"], data["weight"])
        else:
            G.add_edge(a, b, kind=ROUTE, length_m=data["weight"], vids=set(data["routes"]))
        G[a][b]["n_routes"] = len(G[a][b]["vids"])
    return G, stid_map


def add_proximity_edges(G, radius_m, circuity):
    """
    Рёбра близости между остановками в радиусе radius_m, если их ещё не связывает
    перегон. Длина = расстояние по прямой × коэффициент извилистости дорог.
    """
    stops = [n for n, k in G.nodes(data="kind") if k == STOP]
    xy = to_meters([G.nodes[n]["lat"] for n in stops], [G.nodes[n]["lng"] for n in stops])
    added = 0
    for i, j in cKDTree(xy).query_pairs(radius_m):
        u, v = stops[i], stops[j]
        if not G.has_edge(u, v):
            d = float(np.hypot(*(xy[i] - xy[j])))
            G.add_edge(u, v, kind=PROXIMITY, length_m=d * circuity, vids=set(), n_routes=0)
            added += 1
    return added


def set_travel_times(G, speed_kmh):
    """Вес ребра time_h = длина / скорость бригады"""
    for _, _, data in G.edges(data=True):
        data["time_h"] = data["length_m"] / 1000 / speed_kmh


class CrewNetwork:
    def __init__(self, G_routes, cfg):
        self.cfg = cfg
        self.G, self.stid_map = merge_paired_stops(G_routes, cfg.pair_merge_m)
        self.n_proximity = add_proximity_edges(self.G, cfg.proximity_radius_m, cfg.circuity)
        set_travel_times(self.G, cfg.crew_speed_kmh)
        self.stops = [n for n, k in self.G.nodes(data="kind") if k == STOP]
        self._tree = cKDTree(to_meters([self.G.nodes[n]["lat"] for n in self.stops],
                                       [self.G.nodes[n]["lng"] for n in self.stops]))
        self.facilities = {}
        self._sp = {}            # кэш Дейкстры: источник → (времена, пути)
        # состояние сети, которое меняют процессы графа H (обратная связь H → G)
        self.stalled = Counter()     # вершина → число стоящих там отказавших машин
        self.downtime = Counter()    # вершина → накопленный простой машин, ч

    # --- привязка объектов ---

    def node_of(self, stid):
        """Вершина сети, в которую попала остановка stid после склейки"""
        return self.stid_map[stid]

    def nearest_node(self, lat, lng):
        _, i = self._tree.query(to_meters([lat], [lng])[0])
        return self.stops[i]

    def attach_facility(self, facility):
        """
        Объект с node=None становится отдельной вершиной (id объекта) и соединяется
        рёбрами с остановками в радиусе рёбер близости (не меньше чем с ближайшей).
        Объект с заданным node (stid) привязывается к этой остановке.
        """
        if facility.node is not None:
            facility.node = self.node_of(facility.node)
        else:
            node = facility.id
            self.G.add_node(node, kind=FACILITY, name=facility.name or node,
                            lat=facility.lat, lng=facility.lng)
            xy = to_meters([facility.lat], [facility.lng])[0]
            near = self._tree.query_ball_point(xy, self.cfg.proximity_radius_m)
            if not near:
                near = [self._tree.query(xy)[1]]
            for i in near:
                stop = self.stops[i]
                a = self.G.nodes[stop]
                d = haversine(facility.lat, facility.lng, a["lat"], a["lng"]) * self.cfg.circuity
                self.G.add_edge(node, stop, kind=LINK, length_m=d, vids=set(), n_routes=0,
                                time_h=d / 1000 / self.cfg.crew_speed_kmh)
            facility.node = node
        self.facilities[facility.id] = facility
        self._sp.clear()

    # --- кратчайшие пути (3.2) ---

    def _shortest(self, source):
        if source not in self._sp:
            self._sp[source] = nx.single_source_dijkstra(self.G, source, weight="time_h")
        return self._sp[source]

    def travel_time(self, u, v):
        """Время в пути u → v, ч (Дейкстра, с кэшем по источнику)"""
        return self._shortest(u)[0][v]

    def route(self, u, v):
        return self._shortest(u)[1][v]

    def route_via(self, u, via, v):
        """Маршрут u → via → v (например, депо → склад → место отказа)"""
        return self.route(u, via) + self.route(via, v)[1:]

    def path_time(self, path):
        return sum(self.G[a][b]["time_h"] for a, b in zip(path, path[1:]))

    def precompute(self):
        """Кратчайшие пути из всех вершин сразу — для имитации (сотни запросов в час)"""
        for n in self.G:
            self._shortest(n)

    def congested_time(self, u, v, delay_h):
        """
        Время u → v с учётом заторов: каждая отказавшая машина, стоящая на вершине пути,
        добавляет delay_h (обратная связь H → G: простой машины замедляет проезд).
        """
        t = self.travel_time(u, v)
        if delay_h and self.stalled:
            t += delay_h * sum(self.stalled[n] for n in self.route(u, v))
        return t

    def reset_state(self):
        self.stalled.clear()
        self.downtime.clear()

    def verify_route(self, u):
        """
        Проверка оптимальности кратчайших путей из u:
        1) расстояния Дейкстры совпадают с Беллманом — Фордом;
        2) для всех рёбер выполняется d(v) ≤ d(u) + w(u, v).
        """
        dist = self._shortest(u)[0]
        bf = nx.single_source_bellman_ford_path_length(self.G, u, weight="time_h")
        if set(bf) != set(dist) or any(abs(bf[n] - dist[n]) > EPS for n in dist):
            return False
        for a, b, w in self.G.edges(data="time_h"):
            if a in dist and (dist[b] > dist[a] + w + EPS or dist[a] > dist[b] + w + EPS):
                return False
        return True

    # --- поток минимальной стоимости (3.3) ---

    def _flow_digraph(self, capacity):
        D = nx.DiGraph()
        for a, b, w in self.G.edges(data="time_h"):
            sec = max(1, round(w * SEC_PER_H))      # min_cost_flow требует целые веса
            D.add_edge(a, b, weight=sec, capacity=capacity)
            D.add_edge(b, a, weight=sec, capacity=capacity)
        return D

    def parts_flow(self, supply, demand, capacity):
        """
        Распределение деталей со складов (supply: вершина → шт., b_i < 0) по депо
        (demand: вершина → шт., b_j > 0) с минимумом суммарного времени перевозки.
        capacity — сколько деталей можно провезти по ребру. Излишек остаётся на складах.
        Возвращает (поток {(u, v): шт.}, стоимость в деталь-часах).
        """
        total_s, total_d = sum(supply.values()), sum(demand.values())
        if total_s < total_d:
            raise ValueError(f"запас {total_s} меньше потребности {total_d}")
        D = self._flow_digraph(capacity)
        for n in D:
            D.nodes[n]["demand"] = demand.get(n, 0) - supply.get(n, 0)
        if total_s > total_d:
            D.add_node("_excess", demand=total_s - total_d)
            for n, q in supply.items():
                D.add_edge(n, "_excess", weight=0, capacity=q)
        flow_dict = nx.min_cost_flow(D)
        flow = {(a, b): f for a, out in flow_dict.items() for b, f in out.items()
                if f > 0 and b != "_excess"}
        cost = sum(f * self.G[a][b]["time_h"] for (a, b), f in flow.items())
        return flow, cost

    def check_flow(self, flow, supply, demand, capacity):
        """Проверка потока: 0 ≤ f ≤ c на рёбрах, баланс вход − выход в вершинах"""
        if any(f < 0 or f > capacity or not self.G.has_edge(a, b) for (a, b), f in flow.items()):
            return False
        balance = dict.fromkeys(self.G, 0)
        for (a, b), f in flow.items():
            balance[a] -= f
            balance[b] += f
        for n, net in balance.items():
            need = demand.get(n, 0)
            if n in supply:
                # склад отдаёт не больше запаса: net = −отгружено (+ свой спрос)
                if not (-supply[n] <= net - need <= 0):
                    return False
            elif net != need:
                return False
        return True

    # --- интенсивность отказов по вершинам ---

    def failure_weights(self):
        """
        Доля отказов, приходящаяся на вершину: отказ случается на перегоне с вероятностью
        ∝ длина × число машин; половина веса перегона — каждому концу. Сумма = 1.
        """
        w = dict.fromkeys(self.stops, 0.0)
        for a, b, data in self.G.edges(data=True):
            if data["kind"] == ROUTE:
                x = data["length_m"] * data["n_routes"] / 2
                w[a] += x
                w[b] += x
        total = sum(w.values())
        return {n: x / total for n, x in w.items()}

    def zones(self, centers):
        """Зона обслуживания: каждой остановке — ближайший по времени центр (депо, склад)"""
        _, paths = nx.multi_source_dijkstra(self.G, set(centers), weight="time_h")
        return {n: paths[n][0] for n in self.stops}

    # --- характеристики (3.4) ---

    def stops_graph(self):
        return self.G.subgraph(self.stops)

    def metrics(self):
        S = self.stops_graph()
        kinds = [k for _, _, k in S.edges(data="kind")]
        times = dict(nx.all_pairs_dijkstra_path_length(S, weight="time_h"))
        pair_times = [t for u, row in times.items() for v, t in row.items() if u != v]
        depots = [f.node for f in self.facilities.values() if isinstance(f, Depot)]
        m = {
            "nodes": S.number_of_nodes(),
            "edges_route": kinds.count(ROUTE),
            "edges_proximity": kinds.count(PROXIMITY),
            "components": nx.number_connected_components(S),
            "bridges": sum(1 for _ in nx.bridges(S)),
            "articulation_points": sum(1 for _ in nx.articulation_points(S)),
            "avg_clustering": nx.average_clustering(S),
            "avg_degree": 2 * S.number_of_edges() / S.number_of_nodes(),
            "diameter_h": max(pair_times),
            "mean_time_h": float(np.mean(pair_times)),
        }
        if depots:
            cover = {n: min(self.travel_time(d, n) for d in depots) for n in self.stops}
            w = self.failure_weights()
            m["depot_max_time_h"] = max(cover.values())
            m["depot_mean_time_h"] = sum(w[n] * t for n, t in cover.items())
        return m

    def betweenness(self):
        """Центральность по посредничеству (по времени в пути) — узлы-«перекрёстки» бригад"""
        return nx.betweenness_centrality(self.stops_graph(), weight="time_h")

    def strength(self):
        """Сила вершины: число машин, проходящих через остановку (сумма n_routes / 2)"""
        return {n: sum(d["n_routes"] for _, _, d in self.G.edges(n, data=True)) / 2
                for n in self.stops}

    def critical_elements(self):
        """Мосты и точки сочленения сети остановок — участки, перекрытие которых режет сеть"""
        S = self.stops_graph()
        return list(nx.bridges(S)), list(nx.articulation_points(S))

    # --- кластеризация и размещение (3.5) ---

    def clusters(self, resolution=1.0, seed=42):
        """Зоны обслуживания: Louvain по близости (вес ребра 1 / время)"""
        S = self.stops_graph().copy()
        for _, _, d in S.edges(data=True):
            d["affinity"] = 1 / d["time_h"]
        parts = nx.community.louvain_communities(S, weight="affinity",
                                                 resolution=resolution, seed=seed)
        return sorted(parts, key=len, reverse=True)

    def best_site(self, cluster, weights=None):
        """
        Задача 1-медианы в кластере: вершина с минимальным взвешенным временем до его
        остановок (вес — доля отказов). Кандидат на склад / ремонтный пункт.
        """
        weights = weights or self.failure_weights()
        return min(cluster, key=lambda c: sum(weights[n] * self.travel_time(c, n)
                                              for n in cluster))


def facilities_from_config(cfg, network):
    """Депо и склады из ScenarioConfig, привязанные к сети"""
    depots, warehouses = [], []
    for d in cfg.depots:
        if d.lat is None:      # координат нет — депо у остановки stid
            a = network.G.nodes[network.node_of(d.stid)]
            depot = Depot(id=d.id, lat=a["lat"], lng=a["lng"], node=d.stid, name=d.name,
                          kind=d.kind)
        else:
            depot = Depot(id=d.id, lat=d.lat, lng=d.lng, name=d.name, kind=d.kind)
        network.attach_facility(depot)
        depots.append(depot)
    for w in cfg.warehouses:
        node = network.node_of(w.stid)
        a = network.G.nodes[node]
        wh = Warehouse(id=w.id, lat=a["lat"], lng=a["lng"], node=w.stid, name=a["name"],
                       capacity=w.capacity, stock=dict(w.stock), max_stock=dict(w.stock),
                       reorder_point=dict(w.reorder_point))
        network.attach_facility(wh)
        warehouses.append(wh)
    return depots, warehouses


def from_config(cfg):
    """Сеть G для сценария: граф маршрутов + депо и склады из конфига"""
    network = CrewNetwork(load_graph_csv(), cfg.network)
    depots, warehouses = facilities_from_config(cfg, network)
    return network, depots, warehouses
