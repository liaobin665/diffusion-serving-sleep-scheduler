# -*- coding: utf-8 -*-
"""预测噪声工具。"""
from __future__ import annotations

import numpy as np


def add_noise(pred: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """向预测值注入高斯噪声：pred + N(0, σ²)（截断到非负）。

    σ=0 时原样返回（默认路径，保证确定性实验无噪声）。
    """
    if sigma <= 0:
        return np.asarray(pred, dtype=float)
    noisy = np.asarray(pred, dtype=float) + rng.normal(0.0, sigma, size=len(pred))
    return np.maximum(noisy, 0.0)
