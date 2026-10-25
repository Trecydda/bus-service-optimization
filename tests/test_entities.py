import pytest

from src.entities import BUS, GENERAL, TROLLEYBUS, Depot


def _depot(kind):
    return Depot(id="D", node=1, lat=56.1, lng=47.2, kind=kind)


def test_general_depot_serves_all():
    d = _depot(GENERAL)
    assert d.serves(BUS) and d.serves(TROLLEYBUS)


@pytest.mark.parametrize("kind, other", [(BUS, TROLLEYBUS), (TROLLEYBUS, BUS)])
def test_specialized_depot_serves_own_type_only(kind, other):
    d = _depot(kind)
    assert d.serves(kind) and not d.serves(other)


def test_default_kind_is_general():
    assert Depot(id="D", node=1, lat=56.1, lng=47.2).kind == GENERAL


def test_unknown_kind_rejected():
    with pytest.raises(ValueError):
        _depot("tram")
