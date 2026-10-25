import pytest

from src.graph_builder import (OUT_EDGES, OUT_NODES, haversine, load_graph_csv,
                               parse_coord)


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
