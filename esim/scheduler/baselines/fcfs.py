# -*- coding: utf-8 -*-
"""FCFS 基线：请求按到达顺序分配到负载最小的 worker。

负载以真实剩余工作量 Q_real 度量（无预测的基线不使用 LUT）；
tie-break 按 worker id 保证确定性。
"""
from __future__ import annotations

from ...core.types import PlacementDecision, Request
from ..base import SchedContext, Scheduler, register_scheduler


@register_scheduler("fcfs")
class FcfsScheduler(Scheduler):
    """FCFS 全活跃：负载最小放置（所有 worker 始终通电，无休眠）。"""

    name = "fcfs"

    def on_request(self, req: Request, ctx: SchedContext) -> PlacementDecision:
        wid = min(ctx.active_ids(), key=lambda w: (ctx.q_real(w), w))
        return PlacementDecision(worker=wid, wake=False, reason="fcfs")


@register_scheduler("fcfs_supply")
class FcfsSupplyScheduler(FcfsScheduler):
    """供给单独消融：FCFS 放置 + 供给层休眠/唤醒（无调度层 SLO 守护）。

    放置语义 = 活跃优先，排队深度感知唤醒：
    1) 活跃 worker 中存在 q_real < T_q 的（含空闲 q=0）→ 选最小的，不唤醒；
    2) 所有活跃 worker 排队深度均 ≥ T_q → 唤醒负载最小的休眠 worker。
    T_q 是未披露的基线唤醒策略参数（B2 处置）：
    - T_q=0：仅空闲 worker 可复用，全忙才唤醒（保守）；
    - T_q=e_lut（"auto"）：排队 ≥1 个请求量即唤醒（天真并行化，唤醒频繁）；
    - T_q=2·e_lut（"auto2"）：排 ≥2 个请求量才唤醒（折中）。
    唤醒加载延迟直接挤占 SLO 预算 → 违约率恶化。
    唤醒频率与活跃水平随 T_q 单调上升。
    """

    name = "fcfs_supply"

    def __init__(self, q_wake: float = 0.0):
        self.q_wake = q_wake

    def on_request(self, req: Request, ctx: SchedContext) -> PlacementDecision:
        active = ctx.active_ids()
        if self.q_wake == 0:
            spare = [w for w in active if ctx.q_real(w) <= 0.0]
        else:
            e_lut = ctx.lut.lookup(req.model_id)
            if self.q_wake == "auto":
                th = e_lut
            elif self.q_wake == "auto2":
                th = 2.0 * e_lut
            else:
                th = float(self.q_wake)
            spare = [w for w in active if ctx.q_real(w) < th]
        if spare:
            wid = min(spare, key=lambda w: (ctx.q_real(w), w))
            return PlacementDecision(worker=wid, wake=False, reason="fcfs")
        if ctx.sleep_ids():
            wid = min(ctx.sleep_ids(), key=lambda w: (ctx.q_real(w), w))
            return PlacementDecision(worker=wid, wake=True, reason="wake")
        wid = min(active, key=lambda w: (ctx.q_real(w), w))
        return PlacementDecision(worker=wid, wake=False, reason="fcfs")
