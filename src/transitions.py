# src/transitions.py
"""
Связь G ↔ H: вероятности переходов графа состояний как функции состояния сети
(формулы — глава 1, п. 1.4). Этап 4 использует базовые функции; этап 5 добавит
TransitionModel, пересчитывающую Q по текущему состоянию сети.
"""
from src.markov import State as S
from src.markov import build_generator


def spare_availability(stock, demand):
    """A = min(запас / потребность, 1); нет потребности — деталь доступна"""
    if demand <= 0:
        return 1.0
    return min(max(stock, 0) / demand, 1.0)


def p_wait_part(A, U, E):
    """
    Вероятность ждать деталь: P = (1 − A)^(1 / (U·E)).
    A = 1 → 0; A = 0 → 1; растёт с критичностью U и приоритетом E.
    """
    if not 0 <= A <= 1:
        raise ValueError(f"A = {A} вне [0; 1]")
    if A >= 1:
        return 0.0
    return (1 - A) ** (1 / (U * E))


def expected_on_hand(reorder_point, max_stock, lead_demand):
    """
    Средний запас под рукой при политике (s, S) и спросе за срок поставки μ_L:
    перед поступлением заказа в среднем s − μ_L, после — S − μ_L (не меньше нуля).
    """
    low = max(reorder_point - lead_demand, 0)
    return low + (max_stock - reorder_point) / 2


def urgency(failure):
    """U — коэффициент срочности вида отказа, [0.6; 1] (из конфига)"""
    return failure.criticality


def priority(vehicle_type, route_size, fleet_cfg):
    """
    E — приоритет машины, [0.8; 1.2]: троллейбус блокирует линию (1.2), автобус — 1.0,
    машина малочисленного маршрута — 0.8.
    """
    if route_size <= fleet_cfg.low_frequency_max_vehicles:
        return fleet_cfg.priority["low_frequency"]
    return fleet_cfg.priority[vehicle_type]


class TransitionModel:
    """
    Мост G ↔ H. Читает текущие атрибуты сети (запасы складов, положение и занятость
    бригад, заторы) и выдаёт интенсивности переходов H для конкретной заявки (G → H);
    после перехода записывает изменения обратно в сеть (H → G).
    """

    def __init__(self, network, cfg, warehouses, lead_demand):
        self.network = network
        self.cfg = cfg
        self.warehouses = warehouses
        self.lead_demand = lead_demand          # деталь → спрос за срок поставки, шт.
        self.delay_h = cfg.network.congestion_delay_min / 60

    # --- G → H ---

    def availability(self, part_id):
        """A — доступность детали: суммарный запас складов / спрос за срок поставки"""
        stock = sum(w.stock.get(part_id, 0) for w in self.warehouses)
        return spare_availability(stock, self.lead_demand.get(part_id, 0))

    def p_wait(self, breakdown, vehicle_type=None):
        """P_wait для заявки: 0 — деталь не нужна; иначе (1 − A)^(1/(U·E))"""
        f = breakdown.failure
        if f.part is None:
            return 0.0
        part = self.cfg.part_for(f, vehicle_type or breakdown.bus.vehicle_type)
        return p_wait_part(self.availability(part.id), urgency(f), breakdown.bus.priority)

    def nearest_stock(self, part_id, node):
        """Ближайший (по времени с учётом заторов) склад, где деталь есть, и время доставки"""
        options = [(self.network.congested_time(w.node, node, self.delay_h), w)
                   for w in self.warehouses if w.has(part_id)]
        if not options:
            return None, None
        t, w = min(options, key=lambda x: x[0])
        return w, self.cfg.service.part_load_h + t

    def tow_time(self, node):
        """Буксировка в ближайшее депо: 10 мин + путь / 30 км/ч; возвращает (депо, время)"""
        depots = [f for f in self.network.facilities.values() if hasattr(f, "kind")]
        d = min(depots, key=lambda d: self.network.travel_time(node, d.node))
        km = self.network.travel_time(node, d.node) * self.cfg.network.crew_speed_kmh
        return d, self.cfg.service.tow_time_h(km)

    def rates_for(self, breakdown, crew_eta_h):
        """
        Интенсивности графа H для этой заявки при текущем состоянии сети, 1/ч.
        crew_eta_h — ожидаемое время до прибытия бригады (очередь + дорога).
        """
        f, srv = breakdown.failure, self.cfg.service
        skill = breakdown.crew.skill if breakdown.crew else 1.0
        r = {(S.WORK, S.WAIT_CREW): breakdown.bus.failure_rate,
             (S.WAIT_CREW, S.DIAG): 1 / max(crew_eta_h, 1e-6),
             (S.REPAIR, S.CONTROL): skill / f.repair_h if not f.evacuate else 1 / f.repair_h,
             (S.CONTROL, S.WORK): (1 - srv.repeat_prob) / srv.control_h,
             (S.CONTROL, S.REPAIR): srv.repeat_prob / srv.control_h}
        if f.evacuate:
            _, t_tow = self.tow_time(breakdown.node)
            r[(S.DIAG, S.TOW)] = 1 / srv.diag_h
            r[(S.TOW, S.DEPOT_REPAIR)] = 1 / t_tow
            r[(S.DEPOT_REPAIR, S.CONTROL)] = 1 / f.repair_h
            r[(S.REPAIR, S.CONTROL)] = 1 / f.repair_h
        else:
            p = self.p_wait(breakdown)
            r[(S.DIAG, S.REPAIR)] = (1 - p) / srv.diag_h
            if p > 0:
                r[(S.DIAG, S.WAIT_PART)] = p / srv.diag_h
            part = self.cfg.part_for(f, breakdown.bus.vehicle_type)
            _, t_part = self.nearest_stock(part.id, breakdown.node) if part else (None, None)
            t_part = t_part or srv.part_load_h + srv.replenish_lead_d * self.cfg.fleet.hours_per_day
            r[(S.WAIT_PART, S.REPAIR)] = 1 / t_part
        return {k: v for k, v in r.items() if v > 0}

    def build_Q(self, breakdown, crew_eta_h):
        """Генератор Q(G) для заявки — матрица, зависящая от состояния сети"""
        return build_generator(self.rates_for(breakdown, crew_eta_h))

    # --- H → G ---

    def apply_to_network(self, breakdown, new_state, now):
        """
        Обновление сети после перехода заявки в new_state:
        отказ — машина встаёт на вершине (затор, начинается простой);
        возврат в «Работу» — освобождает вершину, простой копится в атрибуте вершины.
        Списание деталей и загрузка бригад меняются в take_part и симуляторе.
        """
        node = breakdown.node
        if new_state == S.WAIT_CREW and not breakdown.on_line:
            self.network.stalled[node] += 1
            breakdown.on_line = True
        elif new_state in (S.TOW, S.WORK) and breakdown.on_line:
            # машину увели в депо или она уехала сама — затор снят
            self.network.stalled[node] -= 1
            if not self.network.stalled[node]:
                del self.network.stalled[node]
            breakdown.on_line = False
        if new_state == S.WORK:
            self.network.downtime[node] += now - breakdown.created_at
        breakdown.state = new_state
        breakdown.history.append((now, new_state))

    def take_part(self, warehouse, part_id):
        """Списание детали со склада (H → G): падает A у следующих заявок"""
        warehouse.stock[part_id] -= 1
