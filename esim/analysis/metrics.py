# -*- coding: utf-8 -*-
"""指标统计：活跃规模分布、能耗构成。"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def active_stats(history: List[Tuple[float, int]]) -> Dict[str, float]:
    """活跃 worker 数的时间加权统计。

    history: [(t, n_active)]，t 递增（首点为仿真起点）。
    语义：记录点 (t, n) 表示 t 时刻起 n 保持到下一记录点。
    实现：同刻折叠（懒化序列在状态变化时刻有连续多条）+ 区间时长归属
    左端点（dt[i] 乘 ns[i-1]）——修复逐元素错位（np.diff prepend 直乘
    在状态变化大间隔时误差被放大，如懒化序列的 [0,300] 段）。
    """
    # 同刻折叠：同一时刻多条记录时保留最后一条（该时刻状态已定）
    ts: List[float] = []
    ns: List[int] = []
    for t, n in history:
        if ts and abs(ts[-1] - t) < 1e-12:
            ns[-1] = n
        else:
            ts.append(t)
            ns.append(n)
    ts = np.array(ts, dtype=float)
    ns = np.array(ns, dtype=float)
    if len(ts) == 0:
        return {"mean": 0.0, "p50": 0.0, "p90": 0.0, "p99": 0.0}
    total = ts[-1]
    dt = np.diff(np.concatenate(([0.0], ts)))   # 区间时长：[0,ts0], [ts0,ts1], ...
    n_left = np.concatenate((ns[:1], ns[:-1]))  # 区间归属：左端点 n
    mean = float(np.sum(dt * n_left) / total) if total > 0 else 0.0

    def quantile(q: float) -> float:
        order = np.argsort(n_left)
        cum = np.cumsum(dt[order]) / total
        for i, idx in enumerate(order):
            if cum[i] >= q:
                return float(n_left[idx])
        return float(n_left[-1]) if len(n_left) else 0.0

    return {"mean": mean, "p50": quantile(0.50), "p90": quantile(0.90),
            "p99": quantile(0.99)}


def energy_breakdown(ledger) -> Dict[str, float]:
    """能耗构成：exec / idle / wake / total。"""
    b = ledger.breakdown()
    total = b["total"]
    return {
        "exec": b["exec"],
        "idle": b["idle"],
        "wake": b["wake"],
        "total": total,
        "idle_share_pct": 100.0 * b["idle"] / total if total else 0.0,
        "exec_share_pct": 100.0 * b["exec"] / total if total else 0.0,
        "wake_share_pct": 100.0 * b["wake"] / total if total else 0.0,
    }
