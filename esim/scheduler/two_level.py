# -*- coding: utf-8 -*-
"""两级机制组合。

组合模式：调度器负责放置（守护 SLO），供给控制器负责休眠/唤醒（削减空闲），
两级通过"打包放置 → 空闲集中 → 触发休眠"协同。
"""
from __future__ import annotations

from typing import Tuple

from .base import Scheduler, SupplyController
from .global_layer import EnergyAwareScheduler
from .supply_layer import ReactiveSupply


def make_two_level(idle_sleep_s: float = 300.0) -> Tuple[Scheduler, SupplyController]:
    """构建两级机制默认组合（energy 调度 + 反应式供给）。"""
    return EnergyAwareScheduler(), ReactiveSupply(idle_sleep_s=idle_sleep_s)
