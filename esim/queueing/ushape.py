# -*- coding: utf-8 -*-
"""U 型曲线：能耗-活跃 worker 数扫描。

口径说明：
- 负载序列 L_t：pod 级分钟利用率折算的 GPU 等效并发数（均值 8.08、峰值 49.22）
- E(k) = mean_t[k·(α + (1−α)·min(L_t/k, 1))] + α·κ·P(L_t ≥ k)
  第一项：k 个 worker 通电的活跃功耗；
  第二项：排队惩罚——排队负载以"κ=1000 × 排队概率"为代理。
- 违约口径 viol(k) = P(L_t ≥ k)：负载超出供给即违约（k_slo 约束用）
- 基准（α=0.15）：k*=31、E=12.88；k_slo=27（viol≤2%，实测 1.75%）、
  E=13.44；相对全活跃（k=143）节能 52.5%
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

# 排队惩罚系数
QUEUE_PENALTY = 1000.0


def E_k_series(L: np.ndarray, k: int, alpha: float,
               penalty: float = QUEUE_PENALTY) -> float:
    """口径的 E(k)：k 个活跃 worker 的平均归一化功耗。

    L: 负载序列（GPU 等效并发数）；k: 活跃 worker 数；alpha: 空闲功耗占比。
    """
    L = np.asarray(L, dtype=float)
    util = np.minimum(L / k, 1.0)              # 每 worker 利用率（封顶 1）
    active = np.mean(k * (alpha + (1.0 - alpha) * util))
    queue_pen = alpha * penalty * np.mean(L >= k)
    return active + queue_pen


def viol_k(L: np.ndarray, k: int) -> float:
    """违约率口径：P(L_t ≥ k)——负载超出供给的概率。"""
    return float(np.mean(np.asarray(L, dtype=float) >= k))


def scan_ushape(L: np.ndarray, alpha: float, k_max: int = 143,
                k_min: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """扫描 E(k) 曲线。返回 (ks, E 数组)。"""
    ks = np.arange(k_min, k_max + 1)
    E = np.array([E_k_series(L, int(k), alpha) for k in ks])
    return ks, E


def find_k_star(L: np.ndarray, alpha: float, k_max: int = 143,
                k_min: int = 1) -> Tuple[int, float]:
    """能耗谷底 k* 与 E(k*)。"""
    ks, E = scan_ushape(L, alpha, k_max=k_max, k_min=k_min)
    i = int(np.argmin(E))
    return int(ks[i]), float(E[i])


def find_k_slo(L: np.ndarray, alpha: float, viol_limit: float = 0.02,
               k_max: int = 143, k_min: int = 1) -> Tuple[int, float, float]:
    """SLO 约束下的最小可行 worker 数。

    违约率（P(L≥k)）≤ viol_limit 的最小 k；返回 (k_slo, E(k_slo), viol(k_slo))。
    """
    ks = np.arange(k_min, k_max + 1)
    for k in ks:
        v = viol_k(L, int(k))
        if v <= viol_limit:
            return int(k), E_k_series(L, int(k), alpha), v
    raise ValueError(f"k 扫描到 {k_max} 仍无法满足违约率 ≤ {viol_limit}")
