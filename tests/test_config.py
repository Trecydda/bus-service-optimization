import dataclasses

import pytest

from src.config import (BASELINE, from_dict, load_config, merge_configs, read_raw,
                        validate)
from src.graph_builder import OUT_EDGES, OUT_NODES, load_graph_csv


def test_baseline_loads_and_valid():
    cfg = load_config()
    assert cfg.name == "baseline"
    assert cfg.simulation.min_cycles >= 1000
    assert len(cfg.crews) == len(cfg.depots) == 4


def test_merge_configs_deep_and_lists_replaced():
    base = {"a": {"x": 1, "y": 2}, "lst": [1, 2], "k": 0}
    over = {"a": {"y": 20}, "lst": [3]}
    merged = merge_configs(base, over)
    assert merged == {"a": {"x": 1, "y": 20}, "lst": [3], "k": 0}
    assert base["a"]["y"] == 2          # исходник не изменён


def test_inheritance_via_base_key(tmp_path):
    alt = tmp_path / "alt.yaml"
    alt.write_text(f"base: {BASELINE.as_posix()}\nname: alt\nsimulation: {{seed: 7}}\n",
                   encoding="utf-8")
    cfg = load_config(alt)
    assert cfg.name == "alt" and cfg.seed == 7
    assert cfg.simulation.horizon_h == load_config().simulation.horizon_h


def test_validate_rejects_bad_values():
    raw = read_raw(BASELINE)
    raw["failures"][0]["criticality"] = 1.5      # U вне [0.6; 1]
    raw["crews"][0]["depot"] = "nowhere"
    with pytest.raises(ValueError, match="U вне|нет депо"):
        validate(from_dict(raw))


def test_failure_shares_per_type():
    cfg = load_config()
    bus = cfg.failure_shares("bus")
    trolley = cfg.failure_shares("trolleybus")
    assert "collector" not in bus and "collector" in trolley
    assert sum(bus.values()) == pytest.approx(1)
    assert sum(trolley.values()) == pytest.approx(1)


def test_costs():
    cfg = load_config()
    c = cfg.costs
    assert c.downtime_rub_h == c.passengers_per_h * c.fare_rub + c.penalty_rub_h
    wheel = cfg.part("wheel_bus")
    assert c.holding_rub_day(wheel) == pytest.approx(wheel.price_rub * 0.25 / 365)


def test_part_for_resolves_by_vehicle_type():
    cfg = load_config()
    tire = next(f for f in cfg.failures if f.id == "tire")
    assert cfg.part_for(tire, "bus").id == "wheel_bus"
    assert cfg.part_for(tire, "trolleybus").id == "wheel_trolleybus"
    minor = next(f for f in cfg.failures if f.id == "minor")
    assert cfg.part_for(minor, "bus") is None


def test_validate_requires_part_for_each_vehicle_type():
    raw = read_raw(BASELINE)
    raw["parts"] = [p for p in raw["parts"] if p["id"] != "door_trolleybus"]
    raw["warehouses"][0]["stock"].pop("door_trolleybus")
    raw["warehouses"][0]["reorder_point"].pop("door_trolleybus")
    with pytest.raises(ValueError, match="door, trolleybus"):
        validate(from_dict(raw))


def test_validate_evacuation_without_part():
    raw = read_raw(BASELINE)
    engine = next(f for f in raw["failures"] if f["id"] == "engine")
    engine["part"] = "door"      # эвакуируемый отказ не берёт деталь со склада
    with pytest.raises(ValueError, match="эвакуация"):
        validate(from_dict(raw))


def test_tow_time():
    srv = load_config().service
    assert srv.tow_time_h(0) == pytest.approx(10 / 60)
    assert srv.tow_time_h(15) == pytest.approx(10 / 60 + 0.5)    # 15 км при 30 км/ч


def test_depot_kind_validated():
    raw = read_raw(BASELINE)
    raw["depots"][0]["kind"] = "tram"
    with pytest.raises(ValueError, match="kind"):
        validate(from_dict(raw))


@pytest.mark.skipif(not (OUT_NODES.exists() and OUT_EDGES.exists()), reason="нет data/*.csv")
def test_facilities_on_graph():
    cfg = load_config()
    G = load_graph_csv()
    for f in [*cfg.depots, *cfg.warehouses]:
        assert f.stid in G, f"{f.id}: остановки {f.stid} нет в графе"


def test_config_is_plain_dataclass():
    # всё, что нужно модулям, — поля dataclass, без «магических» чисел в коде
    assert dataclasses.is_dataclass(load_config())
