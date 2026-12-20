# -*- coding: utf-8 -*-
"""GPU 功耗库查询层。

数据本体（GPU_POWER_LIB）定义于 config/schemas.py——作为配置的一部分，
本层只提供领域查询接口，避免双份维护。
"""
from __future__ import annotations

from typing import Dict, List

from config.schemas import GPU_POWER_LIB


def gpu_spec(name: str) -> Dict[str, object]:
    """返回指定 GPU 的完整规格（tdp_w / idle_w / alpha / source）。"""
    if name not in GPU_POWER_LIB:
        raise KeyError(f"未知 GPU 型号 {name!r}，可用 {list_gpus()}")
    return dict(GPU_POWER_LIB[name])


def alpha_for(name: str) -> float:
    """空闲功耗占比 α（A100 SXM 锚定 0.15，5 卡库 0.100~0.150）。"""
    return float(gpu_spec(name)["alpha"])


def list_gpus() -> List[str]:
    return sorted(GPU_POWER_LIB)
