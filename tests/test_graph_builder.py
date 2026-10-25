import pytest

import networkx as nx

from src.graph_builder import (OUT_EDGES, OUT_NODES, drop_detached, haversine,
                               load_graph_csv, parse_coord)


def test_parse_coord():
    assert parse_coord("56126207") == pytest.approx(56.126207)


def test_haversine_zero_and_symmetry():
    assert haversine(56.1, 47.2, 56.1, 47.2) == 0
    d1 = haversine(56.1, 47.2, 56.2, 47.3)
    d2 = haversine(56.2, 47.3, 56.1, 47.2)
    assert d1 == pytest.approx(d2)


def test_haversine_one_degree_latitude():
    # 1° широты ≈ 111.2 км
    assert haversine(56.0, 47.0, 57.0, 47.0) == pytest.approx(111_195, rel=1e-3)


@pytest.mark.skipif(not (OUT_NODES.exists() and OUT_EDGES.exists()), reason="нет data/*.csv")
def test_graph_invariants():
    G = load_graph_csv()
    assert G.number_of_nodes() > 0
    for u, v, data in G.edges(data=True):
        assert u != v                           # нет петель
        assert data["weight"] > 0               # расстояния положительны
        assert G.has_edge(v, u)                 # граф двунаправленный
        assert data["n_routes"] == len(data["routes"])


def _line(G, start, n, lat0):
    """Цепочка из n остановок на широте lat0, шаг ~550 м по долготе"""
    for i in range(n):
        G.add_node(start + i, name=f"s{start + i}", lat=lat0, lng=47.2 + 0.009 * i)
        if i:
            G.add_edge(start + i - 1, start + i)


def test_drop_detached_removes_only_far_components():
    G = nx.DiGraph()
    _line(G, 0, 5, 56.10)       # основная компонента
    _line(G, 100, 2, 56.105)    # ~550 м к северу — остаётся
    _line(G, 200, 3, 56.20)     # ~11 км — пригород, удаляется
    dropped = drop_detached(G, max_gap_m=1000)
    assert dropped == ["s200"]
    assert set(G) == {0, 1, 2, 3, 4, 100, 101}


@pytest.mark.skipif(not (OUT_NODES.exists() and OUT_EDGES.exists()), reason="нет data/*.csv")
def test_graph_has_no_far_components():
    G = load_graph_csv()
    assert drop_detached(G.copy()) == []
