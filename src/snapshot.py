# src/snapshot.py
"""
Снапшот машин на линии (vehicles_snapshot_*.csv от bus_parser):
декодирование координат, тип машины, парк по маршрутам, поиск депо.
"""
import json
import pathlib
import sys
from collections import Counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

from src.entities import BUS, TROLLEYBUS
from src.graph_builder import DATA_DIR, RAW_DIR, ROOT, load_graph_csv

SNAPSHOT_CSV = ROOT / "vehicles_snapshot_cheboksary.csv"
OUT_VEHICLES = DATA_DIR / "vehicles.csv"
OUT_ROUTE_FLEET = DATA_DIR / "route_fleet.csv"

# Координаты в getVehiclesMarkers.php не в градусах: raw = scale * градусы + offset.
# Масштабы точные (1.2e6 и 1.8e6), сдвиги подобраны calibrate() по графу остановок:
# медианное расстояние машины до ближайшего перегона ≈ 9 м
LAT_SCALE, LAT_OFFSET = 1.2e6, -3_193_763.35
LNG_SCALE, LNG_OFFSET = 1.8e6, -3_962_580.24

M_PER_DEG = 111_195            # метров в 1° широты
STOP_SPEED_M = 5               # смещение за снапшот меньше — машина стоит


def decode_coords(lat_raw, lng_raw):
    """Сырые координаты сайта → градусы WGS-84"""
    lat = (np.asarray(lat_raw, dtype=float) - LAT_OFFSET) / LAT_SCALE
    lng = (np.asarray(lng_raw, dtype=float) - LNG_OFFSET) / LNG_SCALE
    return lat, lng


def vehicle_type(gos_num):
    """Только цифры — бортовой номер троллейбуса, иначе госномер автобуса"""
    num = str(gos_num).strip()
    return TROLLEYBUS if num.isdigit() else BUS


def to_meters(lat, lng, lat0=56.1):
    """Локальная плоская проекция: (север, восток) в метрах"""
    k = np.cos(np.radians(lat0))
    return np.c_[np.asarray(lat) * M_PER_DEG, np.asarray(lng) * M_PER_DEG * k]


def network_tree(G, step_m=20):
    """KD-дерево точек вдоль перегонов графа (шаг ~step_m)"""
    pts = []
    for u, v, data in G.edges(data=True):
        p = np.array([G.nodes[u]["lat"], G.nodes[u]["lng"]])
        q = np.array([G.nodes[v]["lat"], G.nodes[v]["lng"]])
        n = max(2, int(data["weight"] // step_m) + 1)
        pts.extend(p + (q - p) * t for t in np.linspace(0, 1, n))
    pts = np.array(pts)
    return cKDTree(to_meters(pts[:, 0], pts[:, 1]))


def dist_to_network(tree, lat, lng):
    """Расстояние от точек до ближайшего перегона, м"""
    d, _ = tree.query(to_meters(lat, lng))
    return d


def calibrate(snapshot, G, cap_m=300):
    """
    Подбор сдвигов LAT_OFFSET, LNG_OFFSET: минимизируем среднее расстояние
    машин до сети маршрутов (выбросы обрезаны на cap_m). Возвращает (offsets, медиана, м).
    """
    tree = network_tree(G)
    raw = snapshot.drop_duplicates("vid")[["lat", "lon"]].to_numpy()

    def cost(off):
        lat = (raw[:, 0] - off[0]) / LAT_SCALE
        lng = (raw[:, 1] - off[1]) / LNG_SCALE
        return np.mean(np.minimum(dist_to_network(tree, lat, lng), cap_m))

    res = minimize(cost, [LAT_OFFSET, LNG_OFFSET], method="Nelder-Mead",
                   options={"xatol": 1, "fatol": 1e-4})
    lat = (raw[:, 0] - res.x[0]) / LAT_SCALE
    lng = (raw[:, 1] - res.x[1]) / LNG_SCALE
    return res.x, float(np.median(dist_to_network(tree, lat, lng)))


def load_snapshot(path=SNAPSHOT_CSV):
    """Снапшот с координатами в градусах и типом машины"""
    df = pd.read_csv(path, dtype={"vid": str, "rnum": str, "gos_num": str})
    df["lat"], df["lng"] = decode_coords(df.pop("lat"), df.pop("lon"))
    df["type"] = df["gos_num"].map(vehicle_type)
    return df


def vehicles_table(snapshot):
    """Одна строка на машину: маршрут, тип, средняя позиция, смещение за снапшот"""
    g = snapshot.groupby("vid")
    vt = g.agg(rid=("rid", "first"), rnum=("rnum", "first"), gos_num=("gos_num", "first"),
               type=("type", "first"), lat=("lat", "mean"), lng=("lng", "mean"),
               n_obs=("timestamp", "size"))
    xy = to_meters(snapshot["lat"], snapshot["lng"])
    spread = pd.DataFrame(xy, index=snapshot["vid"]).groupby(level=0).agg(np.ptp)
    vt["moved_m"] = np.hypot(spread[0], spread[1]).round(1)
    vt["lat"], vt["lng"] = vt["lat"].round(6), vt["lng"].round(6)
    return vt.reset_index()


def route_fleet(vehicles):
    """Число машин на каждом маршруте и их тип"""
    rf = vehicles.groupby("rnum").agg(n_vehicles=("vid", "size"),
                                      type=("type", lambda t: t.mode()[0]))
    return rf.sort_values("n_vehicles", ascending=False).reset_index()


def find_depots(vehicles, tree, eps_m=150, min_samples=5, off_network_m=100):
    """
    Депо = скопления стоящих машин вне сети маршрутов (DBSCAN).
    Рассчитано на ночной снапшот: днём в депо машин почти нет.
    """
    parked = vehicles[vehicles["moved_m"] < STOP_SPEED_M].copy()
    parked["net_m"] = dist_to_network(tree, parked["lat"], parked["lng"])
    parked = parked[parked["net_m"] > off_network_m]
    if len(parked) < min_samples:
        return pd.DataFrame(columns=["cluster", "n_vehicles", "lat", "lng", "types"])
    parked["cluster"] = DBSCAN(eps=eps_m, min_samples=min_samples).fit_predict(
        to_meters(parked["lat"], parked["lng"]))
    parked = parked[parked["cluster"] >= 0]
    return parked.groupby("cluster").agg(
        n_vehicles=("vid", "size"), lat=("lat", "mean"), lng=("lng", "mean"),
        types=("type", lambda t: ",".join(sorted(set(t))))).reset_index()


def terminal_stops(raw_dir=RAW_DIR):
    """Конечные остановки: последняя остановка в прогнозе каждой машины → число машин"""
    ends = Counter()
    for path in pathlib.Path(raw_dir).glob("*.json"):
        try:
            stops = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if stops:
            ends[int(max(stops, key=lambda s: int(s.get("arrt", 0)))["stid"])] += 1
    return ends


def excluded_vids(fleet):
    """vid машин маршрутов fleet.excluded_routes (по таблице машин из снапшота)"""
    vehicles = pd.read_csv(ROOT / fleet.vehicles_csv, dtype={"vid": str, "rnum": str})
    return set(vehicles.loc[vehicles["rnum"].isin(fleet.excluded_routes), "vid"])


def load_fleet(fleet):
    """Машины модели: таблица снапшота без неучитываемых маршрутов"""
    vehicles = pd.read_csv(ROOT / fleet.vehicles_csv, dtype={"vid": str, "rnum": str})
    return vehicles[~vehicles["rnum"].isin(fleet.excluded_routes)].reset_index(drop=True)


def main(path=SNAPSHOT_CSV):
    snap = load_snapshot(path)
    vehicles = vehicles_table(snap)
    fleet = route_fleet(vehicles)
    vehicles.to_csv(OUT_VEHICLES, index=False)
    fleet.to_csv(OUT_ROUTE_FLEET, index=False)

    print(f"Машин: {len(vehicles)} ({vehicles['type'].value_counts().to_dict()}), "
          f"маршрутов: {len(fleet)}, снимков: {snap['timestamp'].nunique()}")

    G = load_graph_csv()
    depots = find_depots(vehicles, network_tree(G))
    if depots.empty:
        print("Депо не найдены: нужен ночной снапшот (python -m src.bus_parser --night)")
    else:
        print("Кандидаты в депо:\n" + depots.to_string(index=False))


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1] if len(sys.argv) > 1 else SNAPSHOT_CSV)
