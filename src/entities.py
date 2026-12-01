# src/entities.py
"""Объекты предметной области: депо, склады, машины, бригады, заявки"""
from dataclasses import dataclass, field

# Типы машин (совпадают со значениями data/vehicles.csv)
BUS, TROLLEYBUS = "bus", "trolleybus"
VEHICLE_TYPES = (BUS, TROLLEYBUS)

# Назначение депо: общее обслуживает любые машины, остальные — только свой тип
GENERAL = "general"
DEPOT_KINDS = (GENERAL, BUS, TROLLEYBUS)


@dataclass
class Facility:
    """Базовый объект сети; node — вершина графа G (назначается при привязке к сети)"""
    id: str
    lat: float
    lng: float
    node: int | str | None = None
    name: str = ""


@dataclass
class Depot(Facility):
    """База ремонтных бригад"""
    kind: str = GENERAL

    def __post_init__(self):
        if self.kind not in DEPOT_KINDS:
            raise ValueError(f"депо {self.id}: kind={self.kind!r}, допустимо {DEPOT_KINDS}")

    def serves(self, vehicle_type: str) -> bool:
        """Может ли бригада этого депо выехать к машине данного типа"""
        return self.kind == GENERAL or self.kind == vehicle_type


@dataclass
class Warehouse(Facility):
    """Склад запчастей; пополнение по политике (s, S)"""
    capacity: int = 0
    stock: dict[str, int] = field(default_factory=dict)          # текущий запас
    max_stock: dict[str, int] = field(default_factory=dict)      # S — заказ «до уровня»
    reorder_point: dict[str, int] = field(default_factory=dict)  # s — точка заказа
    pending: dict[str, int] = field(default_factory=dict)        # заказано, ещё в пути

    def has(self, part_id: str) -> bool:
        return self.stock.get(part_id, 0) > 0

    def on_order(self, part_id: str) -> int:
        return self.pending.get(part_id, 0)


@dataclass
class Bus:
    """Машина на линии; nodes/weights — где на сети G она может отказать"""
    id: str
    route: str
    vehicle_type: str
    priority: float                    # E
    failure_rate: float                # λ, 1/ч (в стресс-сценарии повышена)
    nodes: list = field(default_factory=list)
    weights: list = field(default_factory=list)


@dataclass
class RepairCrew:
    """Выездная ремонтная бригада"""
    id: str
    depot: Depot
    skill: float = 1.0
    location: int | str | None = None  # вершина G, где бригада сейчас (или куда едет)
    job: "Breakdown | None" = None
    busy_since: float = 0.0
    busy_time: float = 0.0             # суммарная занятость, ч (после разогрева)
    jobs: int = 0
    home_version: int = 0              # отменяет устаревшее «возвращение в депо»

    @property
    def free(self) -> bool:
        return self.job is None


@dataclass
class Breakdown:
    """Заявка на ремонт: проходит состояния графа H"""
    id: int
    bus: Bus
    node: int | str
    failure: object                    # FailureParams
    created_at: float
    state: int = 0
    crew: RepairCrew | None = None
    dispatched_at: float | None = None
    arrived_at: float | None = None
    closed_at: float | None = None
    waited_part: bool = False
    diagnosed: bool = False
    on_line: bool = False              # машина стоит на вершине G (создаёт затор)
    part_id: str | None = None
    history: list = field(default_factory=list)   # [(время, состояние)]

    @property
    def urgency_priority(self) -> float:
        """Приоритет в очереди диспетчера: U · E"""
        return self.failure.criticality * self.bus.priority
