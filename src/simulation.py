# src/simulation.py
"""
Имитационная модель (этап 6): дискретно-событийный симулятор аварийного обслуживания.
Каждая заявка проходит состояния графа H; вероятности и времена переходов берутся из
TransitionModel по текущему состоянию сети G, а переходы обновляют сеть (H → G).
Время модели — часы работы линии.
"""
import copy
import math
import heapq
import itertools
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.crew_network import ROUTE, from_config
from src.entities import Breakdown, Bus, RepairCrew
from src.markov import STATE_NAMES
from src.markov import State as S
from src.snapshot import load_fleet
from src.transitions import TransitionModel, priority

# Независимые потоки случайных чисел: при общих seed сценарии получают одни и те же
# отказы (общие случайные числа), даже если различаются обслуживанием
STREAMS = ("failures", "location", "type", "service", "branch")


@dataclass(order=True)
class Event:
    time: float
    seq: int
    kind: str = field(compare=False)
    payload: tuple = field(compare=False, default=())


class EventLog:
    """Журнал переходов заявок по состояниям H"""
    COLUMNS = ["time_h", "breakdown", "bus", "vehicle_type", "node", "failure", "state", "crew"]

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.rows = []

    def record(self, time, breakdown, state):
        if self.enabled:
            self.rows.append((round(time, 4), breakdown.id, breakdown.bus.id,
                              breakdown.bus.vehicle_type, breakdown.node, breakdown.failure.id,
                              STATE_NAMES[state], breakdown.crew.id if breakdown.crew else ""))

    def to_dataframe(self):
        return pd.DataFrame(self.rows, columns=self.COLUMNS)


def build_buses(cfg, network):
    """
    Машины модели. Место отказа машины — вершины перегонов, по которым она ездит
    (вес ∝ длине перегона); если её прогноза нет в данных — по весам отказов всей сети.
    Стресс (п. 6.7): у доли машин типа vehicle_type λ умножается на rate_multiplier;
    выбор машин фиксирован seed сценария.
    """
    fleet = load_fleet(cfg.fleet)
    sizes = fleet["rnum"].map(fleet["rnum"].value_counts())
    by_vid = defaultdict(Counter)
    for a, b, d in network.G.edges(data=True):
        if d["kind"] == ROUTE:
            for vid in d["vids"]:
                by_vid[vid][a] += d["length_m"] / 2
                by_vid[vid][b] += d["length_m"] / 2
    global_w = network.failure_weights()

    st = cfg.fleet.stress
    stressed = set()
    if st.get("share", 0) > 0:
        pool = fleet.index[fleet["type"] == st["vehicle_type"]].to_numpy()
        k = round(st["share"] * len(pool))
        stressed = set(np.random.default_rng(cfg.seed).choice(pool, k, replace=False))

    buses = []
    for i, row in fleet.iterrows():
        w = by_vid.get(row["vid"]) or global_w
        nodes = list(w)
        weights = np.array([w[n] for n in nodes], dtype=float)
        rate = cfg.fleet.failure_rate_per_h * (st["rate_multiplier"] if i in stressed else 1.0)
        buses.append(Bus(id=row["vid"], route=row["rnum"], vehicle_type=row["type"],
                         priority=priority(row["type"], sizes[i], cfg.fleet),
                         failure_rate=rate, nodes=nodes, weights=weights / weights.sum()))
    return buses


def lead_demand(cfg, buses):
    """Спрос на каждую деталь за срок поставки, шт. — знаменатель доступности A"""
    per_h = Counter()
    for bus in buses:
        for f_id, share in cfg.failure_shares(bus.vehicle_type).items():
            f = next(f for f in cfg.failures if f.id == f_id)
            if f.part is not None:
                per_h[cfg.part_for(f, bus.vehicle_type).id] += bus.failure_rate * share
    lead_h = cfg.service.replenish_lead_d * cfg.fleet.hours_per_day
    return {p: r * lead_h for p, r in per_h.items()}


class Simulator:
    def __init__(self, cfg, network, depots, warehouses, buses, rep=0, log=False):
        self.cfg = cfg
        self.network = network
        self.buses = buses
        self.rng = {name: np.random.default_rng([cfg.seed, rep, i])
                    for i, name in enumerate(STREAMS)}
        self.warehouses = copy.deepcopy(warehouses)   # запасы меняются в каждом прогоне
        for w in self.warehouses:
            w.pending = {}
        depot_by_id = {d.id: d for d in depots}
        self.crews = [RepairCrew(id=c.id, depot=depot_by_id[c.depot], skill=c.skill,
                                 location=depot_by_id[c.depot].node) for c in cfg.crews]
        self.tm = TransitionModel(network, cfg, self.warehouses, lead_demand(cfg, buses))
        self.log = EventLog(log)
        self.shares = {t: cfg.failure_shares(t) for t in {b.vehicle_type for b in buses}}
        self.failures = {f.id: f for f in cfg.failures}
        online = [f for f in cfg.failures if not f.evacuate]
        self.online_repair_h = sum(f.share * f.repair_h for f in online) / sum(f.share for f in online)

        self.events = []
        self.seq = itertools.count()
        self.now = 0.0
        self.queue = []                       # заявки, ждущие свободную бригаду
        self.backorders = defaultdict(list)   # деталь → заявки, ждущие пополнения склада
        self.breakdowns = []
        self.stock_area = Counter()           # ∫ запас dt после разогрева, по деталям
        self.zero_time = Counter()            # время с нулевым запасом, по деталям
        self.stock_t = 0.0
        self.orders = 0
        network.reset_state()

    # --- календарь событий ---

    def schedule(self, delay, kind, *payload):
        heapq.heappush(self.events, Event(self.now + delay, next(self.seq), kind, payload))

    def _exp(self, mean):
        return self.rng["service"].exponential(mean)

    def run(self, horizon=None):
        horizon = horizon or self.cfg.simulation.horizon_h
        self.horizon = horizon
        self.warmup = self.cfg.simulation.warmup_h
        for bus in self.buses:
            self.schedule(self.rng["failures"].exponential(1 / bus.failure_rate), "failure", bus)
        while self.events:
            ev = heapq.heappop(self.events)
            if ev.time > horizon:
                break
            self._integrate_stock(ev.time)
            self.now = ev.time
            getattr(self, f"_on_{ev.kind}")(*ev.payload)
        self._integrate_stock(horizon)
        self.now = horizon
        for c in self.crews:
            if not c.free:
                self._account_busy(c)
        return self.log

    # --- переходы H ---

    def _transition(self, bd, state):
        self.tm.apply_to_network(bd, state, self.now)
        self.log.record(self.now, bd, state)

    def _on_failure(self, bus):
        shares = self.shares[bus.vehicle_type]
        f_id = self.rng["type"].choice(list(shares), p=list(shares.values()))
        node = bus.nodes[self.rng["location"].choice(len(bus.nodes), p=bus.weights)]
        bd = Breakdown(id=len(self.breakdowns), bus=bus, node=node,
                       failure=self.failures[f_id], created_at=self.now, state=S.WORK)
        self.breakdowns.append(bd)
        self._transition(bd, S.WAIT_CREW)
        self.dispatch_crew(bd)

    def dispatch_crew(self, bd):
        """Ближайшая свободная бригада подходящего депо; иначе — очередь с приоритетом U·E"""
        free = [c for c in self.crews if c.free and c.depot.serves(bd.bus.vehicle_type)]
        if not free:
            self.queue.append(bd)
            return None
        delay = self.tm.delay_h
        crew = min(free, key=lambda c: self.network.congested_time(c.location, bd.node, delay))
        self._assign(crew, bd)
        return crew

    def _assign(self, crew, bd):
        eta = self.network.congested_time(crew.location, bd.node, self.tm.delay_h)
        crew.job = bd
        crew.busy_since = self.now
        crew.home_version += 1             # отменяет возвращение в депо
        crew.location = bd.node
        bd.crew = crew
        if bd.dispatched_at is None:       # повторный выезд с деталью — не первое назначение
            bd.dispatched_at = self.now
        self.schedule(eta, "crew_arrival", bd)

    def _account_busy(self, crew):
        lo, hi = max(crew.busy_since, self.warmup), min(self.now, self.horizon)
        if hi > lo:
            crew.busy_time += hi - lo

    def _release(self, crew):
        self._account_busy(crew)
        crew.job = None
        crew.jobs += 1
        waiting = [bd for bd in self.queue if crew.depot.serves(bd.bus.vehicle_type)]
        if waiting:
            bd = max(waiting, key=lambda b: (b.urgency_priority, -b.created_at))
            self.queue.remove(bd)
            self._assign(crew, bd)
        else:
            home = self.network.travel_time(crew.location, crew.depot.node)
            self.schedule(home, "crew_home", crew, crew.home_version)

    def _on_crew_home(self, crew, version):
        if crew.free and crew.home_version == version:
            crew.location = crew.depot.node

    def _on_crew_arrival(self, bd):
        if bd.diagnosed:                     # вернулись к машине с привезённой деталью
            self._start_repair(bd)
            return
        bd.arrived_at = self.now
        self._transition(bd, S.DIAG)
        self.schedule(self._exp(self.cfg.service.diag_h), "diag_done", bd)

    def _on_diag_done(self, bd):
        bd.diagnosed = True
        f = bd.failure
        if f.evacuate:
            depot, t_tow = self.tm.tow_time(bd.node)
            self._transition(bd, S.TOW)
            self.schedule(t_tow, "tow_done", bd, depot)
            return
        if f.part is None:
            self._start_repair(bd)
            return
        part = self.cfg.part_for(f, bd.bus.vehicle_type).id
        bd.part_id = part
        p_wait = self.tm.p_wait(bd)
        wait = self.rng["branch"].random() < p_wait
        wh, t_delivery = self.tm.nearest_stock(part, bd.node)
        if wh is None:
            # детали нет ни на одном складе: бригада не ждёт поставку (сутки) и уезжает;
            # когда деталь привезут, к машине снова направят бригаду
            bd.waited_part = True
            self._transition(bd, S.WAIT_PART)
            self.backorders[part].append(bd)
            crew = bd.crew
            bd.crew = None
            self._release(crew)
            return
        self._take(wh, part)
        if wait:                             # в ходовом запасе нет — везут со склада
            bd.waited_part = True
            self._transition(bd, S.WAIT_PART)
            self.schedule(t_delivery, "part_arrival", bd)
        else:                                # деталь из ходового запаса бригады
            self._start_repair(bd)

    def _on_part_arrival(self, bd):
        if bd.crew is None:                  # бригада уезжала — нужен новый выезд
            self.dispatch_crew(bd)
        else:
            self._start_repair(bd)

    def _start_repair(self, bd):
        self._transition(bd, S.REPAIR)
        if bd.crew is None:                  # повторный ремонт в депо — силами депо
            mean = self.online_repair_h
        else:
            mean = bd.failure.repair_h / bd.crew.skill
        self.schedule(self._exp(mean), "repair_done", bd)

    def _on_repair_done(self, bd):
        self._transition(bd, S.CONTROL)
        self.schedule(self._exp(self.cfg.service.control_h), "control_done", bd)

    def _on_control_done(self, bd):
        if self.rng["branch"].random() < self.cfg.service.repeat_prob:
            self._start_repair(bd)
            return
        self._transition(bd, S.WORK)
        bd.closed_at = self.now
        if bd.crew is not None:
            self._release(bd.crew)
        self.schedule(self.rng["failures"].exponential(1 / bd.bus.failure_rate), "failure", bd.bus)

    def _on_tow_done(self, bd, depot):
        crew = bd.crew
        crew.location = depot.node
        bd.crew = None                       # дальше машиной занимается депо
        self._release(crew)
        self._transition(bd, S.DEPOT_REPAIR)
        self.schedule(self._exp(bd.failure.repair_h), "repair_done", bd)

    # --- склад: списание и пополнение (s, S) ---

    def _integrate_stock(self, t):
        lo, hi = max(self.stock_t, self.warmup), min(t, self.horizon)
        if hi > lo:
            totals = Counter()
            for w in self.warehouses:
                totals.update(w.stock)
            for part, q in totals.items():
                self.stock_area[part] += q * (hi - lo)
                if q <= 0:
                    self.zero_time[part] += hi - lo
        self.stock_t = max(self.stock_t, t)

    def _take(self, wh, part):
        self.tm.take_part(wh, part)
        self._check_reorder(wh, part)

    def _check_reorder(self, wh, part):
        """
        (s, S) по позиции запаса: на складе + в пути − отложенные заявки ≤ s → заказ до S.
        Отложенные заявки (backorders) делятся между складами с этой деталью поровну.
        """
        if part not in wh.max_stock:
            return
        holders = sum(1 for w in self.warehouses if part in w.max_stock)
        backlog = len(self.backorders[part]) / holders
        position = wh.stock[part] + wh.pending.get(part, 0) - backlog
        if position <= wh.reorder_point.get(part, 0):
            room = wh.capacity - sum(wh.stock.values()) - sum(wh.pending.values())
            qty = min(math.ceil(wh.max_stock[part] - position), max(room, 0))
            if qty > 0:
                wh.pending[part] = wh.pending.get(part, 0) + qty
                self.orders += 1
                lead = self.cfg.service.replenish_lead_d * self.cfg.fleet.hours_per_day
                self.schedule(lead, "replenish", wh, part, qty)

    def _on_replenish(self, wh, part, qty):
        wh.stock[part] += qty
        wh.pending[part] -= qty
        waiting = self.backorders[part]
        while waiting and wh.stock[part] > 0:
            bd = waiting.pop(0)
            self.tm.take_part(wh, part)
            t = self.cfg.service.part_load_h + self.network.congested_time(wh.node, bd.node,
                                                                           self.tm.delay_h)
            self.schedule(t, "part_arrival", bd)
        self._check_reorder(wh, part)

    # --- показатели прогона ---

    def kpis(self):
        cfg, W, T = self.cfg, self.warmup, self.horizon
        window = T - W
        days = window / cfg.fleet.hours_per_day
        done = [b for b in self.breakdowns if b.created_at >= W and b.closed_at is not None]
        restore = np.array([b.closed_at - b.created_at for b in done])
        down = sum(max(0.0, min(b.closed_at if b.closed_at is not None else T, T) - max(b.created_at, W))
                   for b in self.breakdowns)
        arrived = [b for b in self.breakdowns if b.created_at >= W and b.arrived_at is not None]
        util = {c.id: c.busy_time / window for c in self.crews}
        avg_stock = {p: a / window for p, a in self.stock_area.items()}
        holding = sum(avg_stock[p] * cfg.costs.holding_rub_day(cfg.part(p)) * days
                      for p in avg_stock)
        crews = len(self.crews) * window * cfg.costs.crew_rub_h
        downtime = down * cfg.costs.downtime_rub_h
        training = sum(round((c.skill - 1) / cfg.costs.skill_step) for c in cfg.crews
                       if c.skill > 1) * cfg.costs.training_rub
        return {
            "cycles": len(done),
            "mttr_h": restore.mean() if len(done) else np.nan,
            "availability": 1 - down / (len(self.buses) * window),
            "wait_crew_h": np.mean([b.arrived_at - b.created_at for b in arrived]),
            "queue_wait_h": np.mean([b.dispatched_at - b.created_at for b in arrived]),
            "share_wait_part": np.mean([b.waited_part for b in done]) if done else np.nan,
            "crew_util_mean": float(np.mean(list(util.values()))),
            "crew_util_max": max(util.values()),
            "stockout_share": max((self.zero_time[p] / window for p in avg_stock), default=0.0),
            "orders": self.orders,
            "cost_crews": crews, "cost_downtime": downtime, "cost_holding": holding,
            "cost_training": training,
            "cost_total": crews + downtime + holding + training,
            "cost_per_day": (crews + downtime + holding + training) / days,
        }

    def details(self):
        """Детали прогона для поиска критических элементов"""
        window = self.horizon - self.warmup
        return {
            "crew_util": {c.id: c.busy_time / window for c in self.crews},
            "crew_jobs": {c.id: c.jobs for c in self.crews},
            "stockout_share": {p: self.zero_time[p] / window for p in self.stock_area},
            "avg_stock": {p: a / window for p, a in self.stock_area.items()},
            "node_downtime": dict(self.network.downtime),
            "restore_h": [b.closed_at - b.created_at for b in self.breakdowns
                          if b.created_at >= self.warmup and b.closed_at is not None],
            "by_failure": Counter(b.failure.id for b in self.breakdowns if b.created_at >= self.warmup),
            # ожидание бригады у заявок, которым деталь не нужна: если оно растёт при дефиците
            # деталей — задержка распространилась через занятость бригад
            "queue_wait_nopart_h": float(np.mean([b.dispatched_at - b.created_at
                                                  for b in self.breakdowns
                                                  if b.created_at >= self.warmup
                                                  and b.dispatched_at is not None
                                                  and b.failure.part is None])),
            "downtime_by_failure": Counter({f: sum(min(b.closed_at or self.horizon, self.horizon)
                                                   - max(b.created_at, self.warmup)
                                                   for b in self.breakdowns
                                                   if b.failure.id == f and
                                                   (b.closed_at or self.horizon) > self.warmup)
                                            for f in self.failures}),
        }


class MonteCarloRunner:
    """Серия прогонов сценария с общими seed (rep = 0..n−1) — общие случайные числа"""

    def __init__(self, cfg, n_reps=None, network_bundle=None):
        self.cfg = cfg
        self.n_reps = n_reps or cfg.simulation.n_replications
        if network_bundle is None:
            network_bundle = from_config(cfg)
            network_bundle[0].precompute()
        self.network, self.depots, self.warehouses = network_bundle
        self.buses = build_buses(cfg, self.network)

    def run(self, keep_log=False, keep_details=True):
        rows, self.details, self.log = [], [], None
        for rep in range(self.n_reps):
            sim = Simulator(self.cfg, self.network, self.depots, self.warehouses, self.buses,
                            rep=rep, log=keep_log and rep == 0)
            log = sim.run()
            if keep_log and rep == 0:
                self.log = log.to_dataframe()
            rows.append({"rep": rep, **sim.kpis()})
            if keep_details:
                self.details.append(sim.details())
        return pd.DataFrame(rows)
