# -*- coding: utf-8 -*-
"""供给-负载比 R 与集群规划分析。

R = N / L_peak，其中 L_peak 为负载等效并发峰值（Little's Law 30min 窗：
L = Σe_in_win / window_s，取峰值窗）。语义：N 个 worker 相对峰值并发负载的
供给余量——r<0.8 过载警告、0.8≤r≤1.2 推荐区间、r>1.2 资源浪费提示。

  稀疏性：集群按峰值并发 ~30 GPU 配置（N=32 → R≈1.07 落在推荐
区间），R 把"规划多少 worker"从拍脑袋变为数据驱动。
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

# 三区边界
R_OVERLOAD = 0.8               # r < 0.8：过载警告
R_WASTE = 1.2                  # r > 1.2：资源浪费提示
LITTLE_WINDOW_S = 1800.0       # Little's Law 30min 窗（等效并发峰值口径）


def compute_peak_concurrency(requests: List[Any],
                             window_s: float = LITTLE_WINDOW_S) -> Dict[str, Any]:
    """等效并发峰值：L_peak = max_win(Σe_win / window_s)（Little's Law）。

    同时报告到达率峰值（请求数/窗）与全期均值并发作辅助口径。
    """
    if not requests:
        return {"L_peak": 0.0, "arrival_peak": 0, "concurrency_mean": 0.0,
                "window_s": window_s, "n_windows": 0}
    ts = np.array([r.t for r in requests])
    es = np.array([r.exec_true for r in requests])
    t_end = float(ts[-1])
    n_win = max(1, int(np.ceil(t_end / window_s)))
    l_peak, a_peak = 0.0, 0
    for i in range(n_win):
        lo, hi = i * window_s, (i + 1) * window_s
        m = (ts >= lo) & (ts < hi)
        l_peak = max(l_peak, float(es[m].sum()) / window_s)
        a_peak = max(a_peak, int(m.sum()))
    return {"L_peak": round(l_peak, 2),
            "arrival_peak": a_peak,
            "concurrency_mean": round(float(es.sum()) / t_end, 2),
            "window_s": window_s, "n_windows": n_win}


def analyze_provisioning_ratio(load_peak: float, n_workers: int) -> Dict[str, Any]:
    """供给-负载比三区判定。

    返回 r、zone（overload/recommended/waste）与建议文本。
    """
    if load_peak <= 0:
        return {"r": None, "zone": "unknown", "advice": "负载峰值为 0，无需供给",
                "load_peak": load_peak, "n_workers": n_workers}
    r = n_workers / load_peak
    if r < R_OVERLOAD:
        zone, advice = "overload", "过载：worker 不足以覆盖峰值并发，违约/排队风险高"
    elif r <= R_WASTE:
        zone, advice = "recommended", "推荐区间：供给与峰值并发匹配，弹性与成本均衡"
    else:
        zone, advice = "waste", "资源浪费：worker 数显著高于峰值并发，空闲能耗占比高"
    return {"r": round(r, 2), "zone": zone, "advice": advice,
            "load_peak": load_peak, "n_workers": n_workers}
