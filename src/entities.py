# src/entities.py
"""Объекты предметной области: депо, склады и другие сущности сервисной сети"""
from dataclasses import dataclass

# Типы машин (совпадают со значениями data/vehicles.csv)
BUS, TROLLEYBUS = "bus", "trolleybus"
VEHICLE_TYPES = (BUS, TROLLEYBUS)

# Назначение депо: общее обслуживает любые машины, остальные — только свой тип
GENERAL = "general"
DEPOT_KINDS = (GENERAL, BUS, TROLLEYBUS)


@dataclass
class Facility:
    """Базовый объект сети, привязанный к вершине графа G"""
    id: str
    node: int
    lat: float
    lng: float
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
