# src/graph_builder.py
import json
import pathlib
import csv
import math
import networkx as nx

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "cheb_data"    # сырые JSON маршрутов с buscheb.ru (в git не храним)
DATA_DIR = ROOT / "data"
OUT_NODES = DATA_DIR / "nodes.csv"
OUT_EDGES = DATA_DIR / "edges.csv"

ROUTES_SEP = ";"  # разделитель списка маршрутов в edges.csv


def haversine(lat1, lng1, lat2, lng2):
    """Расчёт расстояния между двумя точками по формуле Haversine (в метрах)"""
    R = 6371000
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lng2 - lng1)

    a = math.sin(delta_phi/2)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda/2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))

    return R * c


def parse_coord(value):
    """Координата с сайта хранится как целое число микроградусов"""
    return int(value) / 1_000_000


def stop_coords(stop):
    """(lat, lng) остановки; lat1/lng1 на сайте битые, берём только lat0/lng0"""
    return parse_coord(stop["lat0"]), parse_coord(stop["lng0"])


def load_route_data(raw_dir=RAW_DIR):
    """Загружает все непустые маршруты из JSON-файлов"""
    all_routes = []
    for file_path in pathlib.Path(raw_dir).glob("*.json"):
        if file_path.name == "all.json":
            continue
        with open(file_path, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                continue
        if data:
            route_id = file_path.stem  # Имя файла = ID маршрута
            all_routes.append((route_id, data))
    return all_routes


def add_route_edge(G, u, v, distance, route_id):
    """Добавляет ребро u→v; если оно уже есть — дописывает маршрут в его атрибуты"""
    if G.has_edge(u, v):
        data = G[u][v]
        data["routes"].add(route_id)
        data["weight"] = min(data["weight"], distance)
    else:
        G.add_edge(u, v, weight=distance, routes={route_id})
    G[u][v]["n_routes"] = len(G[u][v]["routes"])


def build_graph(raw_dir=RAW_DIR, save=True):
    """
    Строит граф остановок из данных маршрутов.

    DiGraph: одно ребро на пару остановок, маршруты — в атрибуте routes,
    их число — n_routes (сила связи). Рёбра двунаправленные: граф описывает
    перемещение ремонтной бригады по улично-дорожной сети, а не движение автобуса.
    """
    routes = load_route_data(raw_dir)
    G = nx.DiGraph()

    for route_id, route_data in routes:
        # Сортируем остановки по времени прибытия
        route_data.sort(key=lambda x: int(x.get("arrt", 0)), reverse=True)

        for stop in route_data:
            stid = int(stop["stid"])
            if stid not in G:
                lat, lng = stop_coords(stop)
                G.add_node(stid, name=stop["stname"].strip(), lat=lat, lng=lng)

        for prev, nxt in zip(route_data, route_data[1:]):
            st_from, st_to = int(prev["stid"]), int(nxt["stid"])
            if st_from == st_to:
                continue
            distance = haversine(*stop_coords(prev), *stop_coords(nxt))
            add_route_edge(G, st_from, st_to, distance, route_id)
            add_route_edge(G, st_to, st_from, distance, route_id)

    if save:
        save_graph_csv(G)

    print(f"Построен граф: узлов {G.number_of_nodes()}, рёбер {G.number_of_edges()}, "
          f"маршрутов {len(routes)}")
    return G


def save_graph_csv(G, nodes_path=OUT_NODES, edges_path=OUT_EDGES):
    """Сохраняет вершины и рёбра графа в CSV"""
    pathlib.Path(nodes_path).parent.mkdir(parents=True, exist_ok=True)

    with open(nodes_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["stid", "stname", "lat", "lng"])
        for stid, info in G.nodes(data=True):
            writer.writerow([stid, info["name"], info["lat"], info["lng"]])

    with open(edges_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "target", "weight", "n_routes", "routes"])
        for u, v, info in G.edges(data=True):
            writer.writerow([u, v, round(info["weight"], 2), info["n_routes"],
                             ROUTES_SEP.join(sorted(info["routes"]))])


def load_graph_csv(nodes_path=OUT_NODES, edges_path=OUT_EDGES):
    """Загружает граф из CSV — без повторного разбора сырых JSON"""
    G = nx.DiGraph()

    with open(nodes_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            G.add_node(int(row["stid"]), name=row["stname"],
                       lat=float(row["lat"]), lng=float(row["lng"]))

    with open(edges_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            routes = set(row["routes"].split(ROUTES_SEP)) if row["routes"] else set()
            G.add_edge(int(row["source"]), int(row["target"]),
                       weight=float(row["weight"]), n_routes=int(row["n_routes"]),
                       routes=routes)
    return G


if __name__ == "__main__":
    build_graph()
