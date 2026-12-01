# src/stats.py
"""Статистика по репликациям: среднее, разброс, доверительный интервал, число прогонов"""
import math

import numpy as np
from scipy import stats


def mean_ci(x, level=0.95):
    """(среднее, нижняя, верхняя граница) ДИ по t-распределению Стьюдента"""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    m = x.mean()
    if len(x) < 2:
        return m, m, m
    h = stats.t.ppf((1 + level) / 2, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return m, m - h, m + h


def half_width(x, level=0.95):
    m, lo, _ = mean_ci(x, level)
    return m - lo


def required_replications(x, rel_eps, level=0.95):
    """
    Сколько прогонов нужно, чтобы полуширина ДИ была ≤ rel_eps · среднее:
    n = ⌈(t · s / (ε · x̄))²⌉ по пилотной выборке x.
    """
    x = np.asarray(x, dtype=float)
    t = stats.t.ppf((1 + level) / 2, len(x) - 1)
    return max(2, math.ceil((t * x.std(ddof=1) / (rel_eps * abs(x.mean()))) ** 2))


def summarize(df, level=0.95, exclude=("rep",)):
    """Таблица: показатель → среднее, СКО, нижняя и верхняя граница ДИ"""
    import pandas as pd

    rows = []
    for col in df.columns:
        if col in exclude:
            continue
        m, lo, hi = mean_ci(df[col], level)
        rows.append({"kpi": col, "mean": m, "std": df[col].std(ddof=1), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows).set_index("kpi")
