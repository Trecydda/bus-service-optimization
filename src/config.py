# src/config.py
"""
Конфигурация сценария (п. 5.4 задания): все числа модели — из YAML.
Альтернативный сценарий хранит только отличия от базового: ключ `base: baseline.yaml`.
"""
import copy
import pathlib
from dataclasses import dataclass, field

import yaml

from src.entities import DEPOT_KINDS, GENERAL, VEHICLE_TYPES
from src.graph_builder import ROOT

CONFIG_DIR = ROOT / "config"
BASELINE = CONFIG_DIR / "baseline.yaml"

U_RANGE = (0.6, 1.0)     # критичность отказа U
E_RANGE = (0.8, 1.2)     # приоритет машины E


@dataclass
class SimulationParams:
    seed: int
    n_replications: int
    min_cycles: int
    horizon_h: float
    warmup_h: float
    confidence: float = 0.95
    rel_precision: float = 0.05


@dataclass
class NetworkParams:
    nodes_csv: str
    edges_csv: str
    pair_merge_m: float
    proximity_radius_m: float
    circuity: float
    crew_speed_kmh: float
    cluster_resolution: float = 1.0
    parts_flow_capacity: int = 10
    congestion_delay_min: float = 0.0


@dataclass
class FleetParams:
    vehicles_csv: str
    hours_per_day: float
    failure_rate_per_h: float
    priority: dict[str, float]
    low_frequency_max_vehicles: int
    excluded_routes: list[str] = field(default_factory=list)   # номера маршрутов вне модели
    stress: dict = field(default_factory=lambda: {"share": 0.0, "vehicle_type": "bus",
                                                  "rate_multiplier": 1.0})


@dataclass
class DepotParams:
    id: str
    stid: int
    name: str = ""
    kind: str = GENERAL          # general / bus / trolleybus — каких машин обслуживает
    lat: float | None = None     # точное положение депо (вершина графа G на этапе 3)
    lng: float | None = None


@dataclass
class CrewParams:
    id: str
    depot: str
    skill: float = 1.0


@dataclass
class PartParams:
    id: str
    family: str                  # вид детали, на который ссылается отказ (wheel, brake…)
    name: str
    price_rub: float
    vehicle_type: str | None = None    # для какого типа машин; None — для всех


@dataclass
class WarehouseParams:
    id: str
    stid: int
    capacity: int
    stock: dict[str, int]
    reorder_point: dict[str, int] = field(default_factory=dict)


@dataclass
class FailureParams:
    id: str
    name: str
    share: float
    criticality: float
    part: str | None             # вид детали (PartParams.family) или None
    repair_h: float
    only: str | None = None      # вид отказа только у этого типа машин
    evacuate: bool = False       # ремонт не на линии: бригада буксирует машину в депо
                                 # (ServiceParams.tow_time_h), ремонт в депо repair_h


@dataclass
class ServiceParams:
    diag_h: float
    control_h: float
    repeat_prob: float
    part_load_h: float
    replenish_lead_d: float
    tow_hitch_min: float         # сцепка перед буксировкой
    tow_speed_kmh: float         # скорость буксировки

    def tow_time_h(self, dist_km: float) -> float:
        """Время буксировки до депо: сцепка + путь с буксирной скоростью"""
        return self.tow_hitch_min / 60 + dist_km / self.tow_speed_kmh


@dataclass
class CostParams:
    crew_rub_h: float
    passengers_per_h: float
    fare_rub: float
    penalty_rub_h: float
    holding_rate_per_year: float
    training_rub: float
    skill_step: float

    @property
    def downtime_rub_h(self) -> float:
        """Стоимость часа простоя машины: упущенная выручка + штраф"""
        return self.passengers_per_h * self.fare_rub + self.penalty_rub_h

    def holding_rub_day(self, part: PartParams) -> float:
        """Стоимость хранения одной детали в сутки"""
        return part.price_rub * self.holding_rate_per_year / 365


@dataclass
class ScenarioConfig:
    name: str
    simulation: SimulationParams
    network: NetworkParams
    fleet: FleetParams
    depots: list[DepotParams]
    crews: list[CrewParams]
    parts: list[PartParams]
    warehouses: list[WarehouseParams]
    failures: list[FailureParams]
    service: ServiceParams
    costs: CostParams

    @property
    def seed(self) -> int:
        return self.simulation.seed

    def part(self, part_id) -> PartParams:
        return next(p for p in self.parts if p.id == part_id)

    def part_for(self, failure: FailureParams, vehicle_type) -> PartParams | None:
        """Конкретная деталь, нужная при отказе failure у машины vehicle_type"""
        if failure.part is None:
            return None
        return next(p for p in self.parts if p.family == failure.part
                    and p.vehicle_type in (None, vehicle_type))

    def vehicle_types_for(self, failure: FailureParams) -> tuple[str, ...]:
        return (failure.only,) if failure.only else VEHICLE_TYPES

    def failure_shares(self, vehicle_type) -> dict[str, float]:
        """Доли видов отказов для типа машины (без чужих видов, сумма = 1)"""
        own = {f.id: f.share for f in self.failures if f.only in (None, vehicle_type)}
        total = sum(own.values())
        return {k: v / total for k, v in own.items()}


def merge_configs(base: dict, override: dict) -> dict:
    """Рекурсивное слияние: словари сливаются, списки и значения заменяются целиком"""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def read_raw(path) -> dict:
    """YAML с учётом наследования (ключ base — путь относительно файла)"""
    path = pathlib.Path(path)
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    base = raw.pop("base", None)
    if base:
        raw = merge_configs(read_raw(path.parent / base), raw)
    return raw


def from_dict(raw: dict) -> ScenarioConfig:
    return ScenarioConfig(
        name=raw["name"],
        simulation=SimulationParams(**raw["simulation"]),
        network=NetworkParams(**raw["network"]),
        fleet=FleetParams(**raw["fleet"]),
        depots=[DepotParams(**d) for d in raw["depots"]],
        crews=[CrewParams(**c) for c in raw["crews"]],
        parts=[PartParams(**p) for p in raw["parts"]],
        warehouses=[WarehouseParams(**w) for w in raw["warehouses"]],
        failures=[FailureParams(**f) for f in raw["failures"]],
        service=ServiceParams(**raw["service"]),
        costs=CostParams(**raw["costs"]),
    )


def validate(cfg: ScenarioConfig) -> None:
    """Проверка диапазонов и ссылок; бросает ValueError с перечнем нарушений"""
    errors = []

    def check(cond, msg):
        if not cond:
            errors.append(msg)

    sim = cfg.simulation
    check(sim.horizon_h > sim.warmup_h >= 0, "нужно horizon_h > warmup_h ≥ 0")
    check(0 < sim.confidence < 1, "confidence в (0; 1)")
    check(sim.n_replications >= 1 and sim.min_cycles >= 1000, "min_cycles ≥ 1000 (п. 6.3)")

    net = cfg.network
    check(net.crew_speed_kmh > 0 and net.circuity >= 1, "скорость > 0, извилистость ≥ 1")
    check(net.cluster_resolution > 0 and net.parts_flow_capacity > 0,
          "cluster_resolution > 0, parts_flow_capacity > 0")

    check(cfg.fleet.failure_rate_per_h > 0, "λ > 0")
    st = cfg.fleet.stress
    check(0 <= st.get("share", 0) <= 1 and st.get("rate_multiplier", 1) > 0
          and st.get("vehicle_type") in VEHICLE_TYPES, "stress: share в [0; 1], множитель > 0")
    for kind, e in cfg.fleet.priority.items():
        check(E_RANGE[0] <= e <= E_RANGE[1], f"приоритет {kind}={e} вне {E_RANGE}")

    depot_ids = {d.id for d in cfg.depots}
    part_ids = {p.id for p in cfg.parts}
    for d in cfg.depots:
        check(d.kind in DEPOT_KINDS, f"депо {d.id}: kind {d.kind} не из {DEPOT_KINDS}")
    check(len(cfg.crews) > 0, "нужна хотя бы одна бригада")
    for c in cfg.crews:
        check(c.depot in depot_ids, f"бригада {c.id}: нет депо {c.depot}")
        check(c.skill > 0, f"бригада {c.id}: skill > 0")
    check(len(part_ids) == len(cfg.parts), "id деталей повторяются")
    for p in cfg.parts:
        check(p.price_rub > 0, f"деталь {p.id}: цена > 0")
        check(p.vehicle_type in (None, *VEHICLE_TYPES), f"деталь {p.id}: тип {p.vehicle_type}")
    for w in cfg.warehouses:
        check(set(w.stock) <= part_ids, f"склад {w.id}: неизвестные детали")
        check(all(q >= 0 for q in w.stock.values()), f"склад {w.id}: отрицательный запас")
        check(sum(w.stock.values()) <= w.capacity, f"склад {w.id}: запас больше вместимости")
        for pid, s in w.reorder_point.items():
            check(0 <= s < w.stock.get(pid, 0), f"склад {w.id}: reorder_point {pid} ≥ максимума")

    check(abs(sum(f.share for f in cfg.failures) - 1) < 1e-9, "доли отказов в сумме ≠ 1")
    for f in cfg.failures:
        check(U_RANGE[0] <= f.criticality <= U_RANGE[1], f"отказ {f.id}: U вне {U_RANGE}")
        check(f.repair_h > 0, f"отказ {f.id}: repair_h > 0")
        check(f.part is None or not f.evacuate, f"отказ {f.id}: эвакуация без детали со склада")
        if f.part is not None:
            for vt in cfg.vehicle_types_for(f):
                found = [p for p in cfg.parts
                         if p.family == f.part and p.vehicle_type in (None, vt)]
                check(len(found) == 1, f"отказ {f.id}, {vt}: деталей вида {f.part} — {len(found)}, нужна 1")

    srv = cfg.service
    check(0 <= srv.repeat_prob < 1, "q в [0; 1)")
    check(min(srv.diag_h, srv.control_h, srv.replenish_lead_d) > 0, "времена обслуживания > 0")
    check(srv.tow_hitch_min >= 0 and srv.tow_speed_kmh > 0, "сцепка ≥ 0, скорость буксировки > 0")

    if errors:
        raise ValueError("Ошибки конфигурации:\n  " + "\n  ".join(errors))


def load_config(path=BASELINE) -> ScenarioConfig:
    cfg = from_dict(read_raw(path))
    validate(cfg)
    return cfg


def config_with(override: dict, base=BASELINE) -> ScenarioConfig:
    """Сценарий «базовый + изменения» без отдельного файла (проверки, анализ чувствительности)"""
    cfg = from_dict(merge_configs(read_raw(base), override))
    validate(cfg)
    return cfg
