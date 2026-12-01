# src/markov.py
"""
Граф H — жизненный цикл одной машины как цепь Маркова с непрерывным временем (этап 4):
генератор Q, стационарное и переходное распределения, коэффициент готовности, MTTR;
СМО M/M/c для бригад (формула Эрланга C).
"""
import math
from enum import IntEnum

import networkx as nx
import numpy as np
from scipy.linalg import expm

TOL = 1e-9


class State(IntEnum):
    WORK = 0           # на линии
    WAIT_CREW = 1      # отказ, ждёт бригаду
    DIAG = 2           # диагностика на месте
    WAIT_PART = 3      # ждёт деталь со склада
    REPAIR = 4         # ремонт на линии
    TOW = 5            # буксировка в депо (отказ двигателя)
    DEPOT_REPAIR = 6   # ремонт в депо
    CONTROL = 7        # контроль после ремонта


STATE_NAMES = {
    State.WORK: "Работа", State.WAIT_CREW: "Ожидание бригады", State.DIAG: "Диагностика",
    State.WAIT_PART: "Ожидание детали", State.REPAIR: "Ремонт", State.TOW: "Буксировка",
    State.DEPOT_REPAIR: "Ремонт в депо", State.CONTROL: "Контроль",
}


def build_generator(rates):
    """Q по интенсивностям {(из, в): 1/ч}; диагональ q_ii = −Σ q_ij"""
    n = len(State)
    Q = np.zeros((n, n))
    for (i, j), r in rates.items():
        if i == j:
            raise ValueError(f"петля {State(i).name}")
        Q[i, j] += r
    np.fill_diagonal(Q, -Q.sum(axis=1))
    check_generator(Q)
    return Q


def check_generator(Q):
    """Свойства генератора: q_ij ≥ 0 при i ≠ j, Σ_j q_ij = 0; иначе ValueError"""
    off = Q - np.diag(np.diag(Q))
    if (off < -TOL).any():
        i, j = np.argwhere(off < -TOL)[0]
        raise ValueError(f"q[{State(i).name}, {State(j).name}] = {Q[i, j]} < 0")
    rows = Q.sum(axis=1)
    if (np.abs(rows) > TOL).any():
        i = int(np.argmax(np.abs(rows)))
        raise ValueError(f"сумма строки {State(i).name} = {rows[i]} ≠ 0")


class MarkovAnalyzer:
    def __init__(self, Q):
        check_generator(Q)
        self.Q = Q

    def transition_graph(self):
        """Ориентированный граф H: рёбра — ненулевые интенсивности"""
        H = nx.DiGraph()
        H.add_nodes_from(State)
        n = len(self.Q)
        H.add_edges_from((State(i), State(j)) for i in range(n) for j in range(n)
                         if i != j and self.Q[i, j] > TOL)
        return H

    def recurrent_classes(self):
        """Замкнутые классы сообщающихся состояний (один класс — стационарное π единственно)"""
        H = self.transition_graph()
        C = nx.condensation(H)
        return [set(C.nodes[c]["members"]) for c in C if C.out_degree(c) == 0]

    def is_irreducible(self):
        return nx.is_strongly_connected(self.transition_graph())

    def stationary(self):
        """
        π: πQ = 0, Σ π_i = 1. Решается на единственном замкнутом классе (одно уравнение
        заменено нормировкой); у невозвратных и недостижимых состояний π_i = 0.
        """
        classes = self.recurrent_classes()
        if len(classes) != 1:
            raise ValueError(f"замкнутых классов {len(classes)}: стационарное π не единственно")
        idx = sorted(int(s) for s in classes[0])
        A = self.Q[np.ix_(idx, idx)].T.copy()
        A[-1, :] = 1.0
        b = np.zeros(len(idx))
        b[-1] = 1.0
        pi = np.zeros(len(self.Q))
        pi[idx] = np.linalg.solve(A, b)
        pi[np.abs(pi) < TOL] = 0.0
        return pi

    def transient(self, p0, t):
        """p(t) = p(0) · e^{Qt}"""
        return np.asarray(p0, dtype=float) @ expm(self.Q * t)

    def mean_sojourn(self):
        """Среднее время пребывания в состоянии: 1 / |q_ii|, ч"""
        return {State(i): (1 / -q if q < 0 else math.inf) for i, q in enumerate(np.diag(self.Q))}

    def availability(self):
        """Коэффициент готовности K_г = π_WORK"""
        return float(self.stationary()[State.WORK])

    def mean_recovery_time(self):
        """
        MTTR — среднее время от отказа до возврата в WORK: WORK делается поглощающим,
        из системы (−Q_TT) m = 1 по невозвратным состояниям берётся m[WAIT_CREW].
        """
        idx = [s for s in State if s != State.WORK]
        Q_tt = self.Q[np.ix_(idx, idx)]
        m = np.linalg.solve(-Q_tt, np.ones(len(idx)))
        return float(m[idx.index(State.WAIT_CREW)])

    def convergence_time(self, p0, eps=1e-3, t_max=1e5):
        """Первое t (двоичным поиском), при котором ‖p(t) − π‖₁ < eps"""
        pi = self.stationary()
        lo, hi = 0.0, 1.0
        while np.abs(self.transient(p0, hi) - pi).sum() >= eps:
            lo, hi = hi, hi * 2
            if hi > t_max:
                return math.inf
        for _ in range(40):
            mid = (lo + hi) / 2
            if np.abs(self.transient(p0, mid) - pi).sum() < eps:
                hi = mid
            else:
                lo = mid
        return hi


# --- СМО M/M/c: бригады как c каналов обслуживания ---

def erlang_c(lam, mu, c):
    """Вероятность ждать в очереди M/M/c (формула Эрланга C); ρ = λ/(cμ) < 1"""
    a = lam / mu
    rho = a / c
    if rho >= 1:
        return 1.0
    tail = a ** c / math.factorial(c) / (1 - rho)
    return tail / (sum(a ** k / math.factorial(k) for k in range(c)) + tail)


def mmc_metrics(lam, mu, c):
    """ρ, P(ожидания), W_q, L_q, W, L для M/M/c"""
    rho = lam / (c * mu)
    if rho >= 1:
        return {"rho": rho, "p_wait": 1.0, "Wq": math.inf, "Lq": math.inf,
                "W": math.inf, "L": math.inf}
    pw = erlang_c(lam, mu, c)
    wq = pw / (c * mu - lam)
    return {"rho": rho, "p_wait": pw, "Wq": wq, "Lq": lam * wq,
            "W": wq + 1 / mu, "L": lam * (wq + 1 / mu)}
