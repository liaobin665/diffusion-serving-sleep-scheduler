# -*- coding: utf-8 -*-
"""请求序列放大：K_load 倍负载（场景矩阵 §二，经 _tmp_v6_probe10 验证）。

放大原理（保持特征-时间联合分布）：
- 原始请求序列（26,793 条、跨度 23 天）循环 K_load 遍；
- 每遍时间轴压缩 1/K_load（相对首条时间），总跨度不变、到达率 ×K_load；
- 同一原始时刻的 K_load 条请求（不同遍）保持原始特征组合与相对间隔，
  且请求顺序、模型序列、执行时间序列均按原分布重现——特征-时间联合
  分布完整保持（与逐遍独立重采样的近似做法不同，本方案无重采样误差）。

用法（场景矩阵）：N = K_load × K_gpu；请求数 = 26,793 × K_load；
min_active 等比例 12.5%×G（K_gpu 整数）；cache_cap 不随 N 变。
"""
from __future__ import annotations

import dataclasses
from typing import List

from ..core.types import Request


def scale_requests(requests: List[Request], k_load: int) -> List[Request]:
    """按分布放大 K_load 倍：循环 K_load 遍 + 每遍时间轴压缩 1/K_load。

    k_load=1 时原样返回（浅拷贝语义不变）。
    """
    if k_load <= 1:
        return list(requests)
    m = len(requests)
    base_t = requests[0].t
    rel = [r.t - base_t for r in requests]
    span = rel[-1]
    out = []
    for k in range(k_load):
        for j in range(m):
            r = requests[j]
            out.append(dataclasses.replace(
                r, idx=len(out), t=float(base_t + (k * span + rel[j]) / k_load)))
    return out
