# -*- coding: utf-8 -*-
"""全局调度层：两级机制的第一级。

步骤（每个请求到达时）：
1. LUT 查询：e_lut = LUT(model_id)（期望执行时间，O(1)）
2. SLO 可行性：对每个活跃 worker，T_comp(w) = t_now + (Q_w + d + e_lut)/cap，
   其中 d = 0（已加载同模型）否则类型化加载延迟中位；
   保留 T_comp ≤ t_now + SLO 的候选
3. 可行集中选完成时间最早者放置（D5 处置：  文字为“打包最满
   max_q”，但主结果/对比 数字（违约 7.22%）对应“完成时间最早”放置——
   以数字为需求口径；稀疏负载下 min_comp 自然集中空闲（亲和 d=0 与
   空 worker 优先），协同叙事不变）
4. Fallback：无可行活跃 → 唤醒一个休眠 worker 重新检查；
   仍不可行 → 放负载（真实 Q）最小 worker，接受违约

模型亲和作为副作用自然涌现（同模型 d=0 使已加载 worker 在完成时间计算中占优）。

预测与真实分离：可行性检查与决策违约统计用确定性中位值 d（不消费 RNG）；
引擎放置时独立抽样真实加载延迟（消费 RNG）——预测误差即违约风险的来源之一。
"""
from __future__ import annotations

from typing import Optional, Tuple

from ..core.types import PlacementDecision, Request
from .base import SchedContext, Scheduler, register_scheduler


@register_scheduler("energy")
class EnergyAwareScheduler(Scheduler):
    """两级机制的全局调度层（LUT 预测 + SLO 守护 + 打包放置 + fallback）。

    mode：
    - conservative：谨慎唤醒——无可行活跃时，唤醒须满足 SLO 复查
      （Q=0 下 d+e_lut ≤ SLO）才支付唤醒成本，否则直接 fallback 接受违约
    - normal：现状（pack 优先，无可行则唤醒，再 fallback）
    - aggressive：调度行为同 normal；激进度体现在控制器 θ 更快减小（多休眠省能）
    """

    name = "energy"
    MODES = ("conservative", "normal", "aggressive")

    def __init__(self, mode: str = "normal", slo_aware: bool = True):
        self.set_mode(mode)
        # V6 消融：slo_aware=False = 关闭 SLO 可行性检查（盲 min_comp 放置，
        # 不触发唤醒扩容）——"无 SLO 弹性"消融档（三机制缺一不可）
        self.slo_aware = slo_aware

    def set_mode(self, mode: str) -> None:
        """热更新放置模式（违约预算控制器输出）。"""
        if mode not in self.MODES:
            raise ValueError(f"未知调度模式 {mode}，可用 {self.MODES}")
        self.mode = mode

    def on_request(self, req: Request, ctx: SchedContext) -> PlacementDecision:
        e_lut = ctx.lut.lookup(req.model_id)
        now = ctx.now

        # 步骤二：活跃 worker 的 SLO 可行性检查
        best: Optional[Tuple[float, int]] = None    # (score, wid)：候选排序键
        for wid in ctx.active_ids():
            q = ctx.q_real(wid)
            # V6 多模型驻留：缓存命中判定（含当前 loaded）
            d = 0.0 if ctx.has_model(wid, req.model_id) else ctx.delay_med(req.wake_kind)
            t_comp = now + (q + d + e_lut) / ctx.cap
            if self.slo_aware and t_comp > now + ctx.slo:
                continue                            # 不可行，跳过
            # 可行集中完成时间最早
            if best is None or t_comp < best[0]:
                best = (t_comp, wid)

        # 步骤三：可行集中选优放置（稀疏负载下自然集中，供给层休眠前提）
        if best is not None:
            return PlacementDecision(worker=best[1], wake=False, reason="pack")

        # 步骤四：fallback —— 唤醒一个休眠 worker，重新检查
        # （唤醒后 Q=0、d 必付；若仍不可行，即 d + e_lut > SLO，接受违约）
        sleep_id = ctx.any_sleep_id()
        if sleep_id is not None:
            if self.mode == "conservative" and ctx.active_ids():
                # 谨慎唤醒：唤醒后须满足 SLO 才支付唤醒成本
                d_med = ctx.delay_med(req.wake_kind)
                if (d_med + e_lut) / ctx.cap <= ctx.slo + 1e-9:
                    return PlacementDecision(worker=sleep_id, wake=True,
                                             d_load=d_med, reason="wake")
                # 否则直接 fallback 最小负载活跃 worker，接受违约
                wid = min(ctx.active_ids(), key=lambda w: (ctx.q_real(w), w))
                return PlacementDecision(worker=wid, wake=False, fallback=True,
                                         reason="fallback")
            return PlacementDecision(worker=sleep_id, wake=True,
                                     d_load=ctx.delay_med(req.wake_kind),
                                     reason="wake")

        # 仍不可行 → 放当前负载（真实 Q）最小 worker，接受违约（无休眠可唤醒）
        wid = min(ctx.active_ids(), key=lambda w: (ctx.q_real(w), w))
        return PlacementDecision(worker=wid, wake=False, fallback=True,
                                 reason="fallback")
