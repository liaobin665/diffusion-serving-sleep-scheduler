# -*- coding: utf-8 -*-
"""集群供给层：两级机制的第二级。

反应式（主实验默认）：
- 休眠：worker 连续空闲 ≥ θ（默认 300s，配置 supply.idle_sleep_s）→ 休眠（功耗 0）
- 唤醒：调度层 fallback 决策驱动（引擎执行，支付类型化加载延迟 d + α·d 能耗）

EWMA 预供给（可选增强，附录）：基于指数加权移动平均的负载预测器，
按 k_t = ⌈L̂_{t+1}·margin⌉ 提前调整活跃 worker 数；配合延迟休眠 delay_sleep。
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .base import SchedContext, SupplyController, register_supply


@register_supply("threshold")
class ReactiveSupply(SupplyController):
    """反应式供给：空闲超时休眠 + 按需唤醒。"""

    name = "threshold"

    def __init__(self, idle_sleep_s: float = 300.0):
        self.idle_sleep_s = idle_sleep_s
        self._engine = None

    def bind(self, engine) -> None:
        """引擎构造时注入引用（set_theta 热更新经引擎即时生效）。"""
        self._engine = engine

    def set_theta(self, theta: float) -> None:
        """违约预算控制器旋钮一：热更新休眠阈值 θ。"""
        self.idle_sleep_s = float(theta)
        if self._engine is not None:
            self._engine.set_sleep_threshold(theta)

    def pick_sleep_worker(self, now: float) -> Optional[int]:
        # 由调度层 fallback 决策选择（engine 查询 sleep_ids 后执行），本类不持有状态
        return None


@register_supply("ewma")
class EwmaSupply(SupplyController):
    """EWMA 预供给：L̂_{t+1} = β·L_t + (1−β)·L̂_t，k_t = ⌈L̂_{t+1}·margin⌉。

    附录 口径：β=0.3、margin=1.2、延迟休眠 delay_sleep_s=10s。
    tick 间隔 60s（分钟级 pod 遥测粒度）。
    负载度量 L_t：系统内活跃请求数（Σ 各 worker 队列长度）——与附录 的
    "GPU 等效并发负载"（Σutil/100）同义；活跃 worker 数不能作负载（全活跃
    下恒等于 N，供给永不下调）。
    """

    name = "ewma"

    def __init__(self, beta: float = 0.3, margin: float = 1.2,
                 delay_sleep_s: float = 10.0, tick_s: float = 60.0,
                 n_workers: int = 32):
        self.beta = beta
        self.margin = margin
        self.delay_sleep_s = delay_sleep_s
        self.tick_s = tick_s
        self.n_workers = n_workers
        self.estimate: float = 0.0        # L̂_t（初始 0 → 冷启动）
        self.active_target: int = 1

    def on_supply_tick(self, now: float, ctx: SchedContext) -> None:
        n_active = len(ctx.active_ids())
        load = sum(len(w.queue) for w in ctx.engine.workers)   # L_t：系统内请求数
        self.estimate = (self.beta * load
                         + (1.0 - self.beta) * self.estimate)
        self.active_target = max(1, min(self.n_workers,
                                        int(np.ceil(self.estimate * self.margin))))
        # 偏差 → 唤醒/休眠（休眠需目标 worker 已空闲 ≥ delay_sleep_s，
        # 由引擎 IDLE_TIMEOUT 机制配合；本类只负责目标设定与即时唤醒）
        eng = ctx.engine
        for _ in range(max(0, self.active_target - n_active)):
            sid = ctx.any_sleep_id()
            if sid is None:
                break
            eng.wake_worker(sid, now)

    def should_sleep(self, wid: int, idle_since: float, now: float,
                     ctx: SchedContext) -> bool:
        """延迟休眠：空闲 ≥ θ 且 当前活跃数 > 目标 才休眠。"""
        th = ctx.engine.sleep_threshold
        if now - idle_since < th:
            return False
        return len(ctx.active_ids()) > self.active_target
