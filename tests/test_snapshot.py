import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.graph_builder import OUT_EDGES, OUT_NODES, ROOT, load_graph_csv
from src.snapshot import (BUS, LAT_OFFSET, LAT_SCALE, LNG_OFFSET, LNG_SCALE, TROLLEYBUS,
                          decode_coords, excluded_vids, find_depots, load_fleet,
                          network_tree, route_fleet, to_meters, vehicle_type,
                          vehicles_table)


def test_decode_coords_inverse():
    lat, lng = 56.1, 47.25
    raw_lat, raw_lng = lat * LAT_SCALE + LAT_OFFSET, lng * LNG_SCALE + LNG_OFFSET
    dlat, dlng = decode_coords([raw_lat], [raw_lng])
    assert dlat[0] == pytest.approx(lat) and dlng[0] == pytest.approx(lng)


def test_decode_real_sample_in_cheboksary():
    # строка из снапшота 21.10.2026: машина маршрута 65
    lat, lng = decode_coords([64148463.6], [81041307.4])
    assert 56.0 < lat[0] < 56.2 and 47.1 < lng[0] < 47.5


@pytest.mark.parametrize("num, kind", [("1256", TROLLEYBUS), ("Н264МО (65)", BUS),
                                       ("АР162/21", BUS), (" 940 ", TROLLEYBUS)])
def test_vehicle_type(num, kind):
    assert vehicle_type(num) == kind


def _snapshot(rows):
    df = pd.DataFrame(rows, columns=["timestamp", "vid", "rid", "rnum", "gos_num", "lat", "lng"])
    df["type"] = df["gos_num"].map(vehicle_type)
    return df


def test_vehicles_table_and_fleet():
    snap = _snapshot([
        ("t1", "a", 1, "1", "1256", 56.10, 47.20),
        ("t2", "a", 1, "1", "1256", 56.10, 47.21),     # сдвинулась ~620 м
        ("t1", "b", 1, "1", "1257", 56.12, 47.30),
        ("t2", "b", 1, "1", "1257", 56.12, 47.30),     # стоит
        ("t1", "c", 2, "65", "Н264МО", 56.11, 47.25),
    ])
    vt = vehicles_table(snap).set_index("vid")
    assert vt.loc["b", "moved_m"] == 0
    assert vt.loc["a", "moved_m"] == pytest.approx(620, rel=0.05)
    fleet = route_fleet(vt.reset_index()).set_index("rnum")
    assert fleet.loc["1", "n_vehicles"] == 2 and fleet.loc["1", "type"] == TROLLEYBUS
    assert fleet.loc["65", "type"] == BUS


@pytest.mark.skipif(not (OUT_NODES.exists() and OUT_EDGES.exists()), reason="нет data/*.csv")
def test_find_depots_detects_parked_cluster():
    G = load_graph_csv()
    tree = network_tree(G)
    # точка в 1 км к северу от самой северной остановки — заведомо вне сети
    north = max(G.nodes(data=True), key=lambda n: n[1]["lat"])[1]
    lat0, lng0 = north["lat"] + 0.009, north["lng"]
    rng = np.random.default_rng(0)
    vehicles = pd.DataFrame({
        "vid": [f"v{i}" for i in range(8)],
        "lat": lat0 + rng.normal(0, 0.0003, 8), "lng": lng0 + rng.normal(0, 0.0005, 8),
        "moved_m": 0.0, "type": TROLLEYBUS,
    })
    depots = find_depots(vehicles, tree)
    assert len(depots) == 1 and depots.iloc[0]["n_vehicles"] == 8
    d = np.hypot(*(to_meters(depots["lat"], depots["lng"])[0] - to_meters([lat0], [lng0])[0]))
    assert d < 100


@pytest.mark.skipif(not (ROOT / "data/vehicles.csv").exists(), reason="нет data/vehicles.csv")
def test_excluded_routes_not_in_fleet():
    fleet_cfg = load_config().fleet
    fleet = load_fleet(fleet_cfg)
    assert not set(fleet["rnum"]) & set(fleet_cfg.excluded_routes)
    assert {"101", "101с", "204"} <= set(fleet["rnum"])
    assert len(excluded_vids(fleet_cfg)) + len(fleet) == len(pd.read_csv(ROOT / fleet_cfg.vehicles_csv))
