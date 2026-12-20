# -*- coding: utf-8 -*-
"""对比 对比基线。

经典基线 5 个（+fcfs.py 中 FCFS/FCFS+休眠）：
- RR 轮询：请求按到达顺序轮转放置（附录：轮询导致放置分散，切换最多）
- Random：均匀随机放置（附录：完全无视亲和与负载，违约最高）
- Min-Completion：选预测完成最早的 worker（附录：等价于负载最小+亲和）
- Best-Fit 贪心：选放置后总负载最小的 worker（附录：与 Min-Completion 等价）
- FCFS+亲和：优先已加载同模型的 worker（附录：切换降至最低）

文献方法 3 个：
- Festina式：全活跃下 Festina 放置退化为 Min-Completion（复现口径）
- DVFS-Full / DVFS+Sleep：FCFS 放置 + 请求级 SLO 感知降频（freq = max(f_min, e/slo)），
  执行时长拉长至 e/f、动态能耗按 (1−α)·e·f² 计价（附录/D；休眠版本叠加供给层）

Elastic-FCFS 与两级协同EWMA 为"调度器+供给控制器"组合，在 compare.py 实验脚本中装配
（FCFS+EWMA 弹性供给 / energy+EWMA 预供给，附录/B）。
"""
from __future__ import annotations

from ..base import SchedContext, Scheduler, register_scheduler
from ...core.types import PlacementDecision, Request
from ...power.dvfs import freq_for_slo
from .fcfs import FcfsScheduler


@register_scheduler("rr")
class RoundRobinScheduler(Scheduler):
    """RR 轮询：请求按到达顺序循环放置。

    放置分散 → 空闲碎片化、模型亲和无法利用（切换最多）。
    """

    name = "rr"

    def __init__(self) -> None:
        self._counter = 0

    def on_request(self, req: Request, ctx: SchedContext) -> PlacementDecision:
        ids = ctx.active_ids()
        wid = ids[self._counter % len(ids)]
        self._counter += 1
        return PlacementDecision(worker=wid, wake=False, reason="rr")


@register_scheduler("random")
class RandomScheduler(Scheduler):
    """Random：均匀随机放置。

    随机性走引擎注入 RNG（seed=42），同 seed 两次运行可复现。
    """

    name = "random"

    def on_request(self, req: Request, ctx: SchedContext) -> PlacementDecision:
        ids = ctx.active_ids()
        wid = ids[int(ctx.engine.rng.integers(0, len(ids)))]
        return PlacementDecision(worker=wid, wake=False, reason="random")


@register_scheduler("mincomp")
class MinCompletionScheduler(Scheduler):
    """Min-Completion：选预测完成最早的 worker。

    T_comp 预测 = now + (Q + d_pred + e_lut)/cap，其中 Q 为真实剩余工作量
    。
    """

    name = "mincomp"

    def on_request(self, req: Request, ctx: SchedContext) -> PlacementDecision:
        best = min(
            ctx.active_ids(),
            key=lambda w: (ctx.q_real(w)
                           + (0.0 if ctx.loaded(w) == req.model_id
                              else ctx.delay_med(req.wake_kind)), w),
        )
        return PlacementDecision(worker=best, wake=False, reason="mincomp")


@register_scheduler("festina")
class FestinaScheduler(MinCompletionScheduler):
    """Festina式：全活跃下放置退化为 Min-Completion。

    不实现局部调频（扩散负载计算轮廓恒定，DVFS 收益 <1.1%）与供给休眠
    （为与全活跃基线口径一致）。
    """

    name = "festina"


@register_scheduler("bestfit")
class BestFitScheduler(Scheduler):
    """Best-Fit 贪心：选放置后总负载最小的 worker。

    Q_after = Q_real + d_pred（真实负载 + 亲和加载；新请求执行 e 对所有候选
    为常数，不参与比较）。："两种贪心策略在无休眠配置下行为等价"
    ——本实现与 Min-Completion 同键（真实负载最小 + 亲和），数字重合属预期。
    """

    name = "bestfit"

    def on_request(self, req: Request, ctx: SchedContext) -> PlacementDecision:
        best = min(
            ctx.active_ids(),
            key=lambda w: (ctx.q_real(w)
                           + (0.0 if ctx.loaded(w) == req.model_id
                              else ctx.delay_med(req.wake_kind)), w),
        )
        return PlacementDecision(worker=best, wake=False, reason="bestfit")


@register_scheduler("affinity_fcfs")
class AffinityFcfsScheduler(Scheduler):
    """FCFS+亲和：优先已加载同模型的 worker。

    亲和池内负载最小；无亲和候选时回退全局负载最小。切换大幅下降，
    但全活跃下能耗几乎不变——不改变供给策略就无法节能。
    """

    name = "affinity_fcfs"

    def on_request(self, req: Request, ctx: SchedContext) -> PlacementDecision:
        same = [w for w in ctx.active_ids() if ctx.loaded(w) == req.model_id]
        pool = same if same else ctx.active_ids()
        wid = min(pool, key=lambda w: (ctx.q_real(w), w))
        return PlacementDecision(worker=wid, wake=False,
                                 reason="affinity" if same else "fcfs")


@register_scheduler("dvfs")
class DvfsFcfsScheduler(Scheduler):
    """DVFS-Full：FCFS 放置 + 请求级 SLO 感知降频 + 全活跃。

    频率选择（SLO 感知，独立设计）：满足预测完成 ≤ SLO 的最低频率——
    freq = max(f_min, e_lut/(SLO − Q_real − d_pred))；排队/加载已占满预算时
    保持全频（freq=1）。执行时长拉长至 e/f、动态能耗按 (1−α)·e·f² 计价
    （DVFS 模型：P_dyn ∝ f³、E_dyn ∝ f²）；加载延迟 d 为 GPU 外成本
    不随频率缩放。空闲主导场景下 DVFS 只削动态功耗，收益上界受限。
    """

    name = "dvfs"

    def __init__(self, f_min: float = 0.9):
        # f_min 取 0.9： DVFS-Full 节能仅 1.1%（对比），数字反推 ≈0.9（D11 处置）
        self.f_min = f_min

    def on_request(self, req: Request, ctx: SchedContext) -> PlacementDecision:
        wid = min(ctx.active_ids(), key=lambda w: (ctx.q_real(w), w))
        e_lut = ctx.lut.lookup(req.model_id)
        q = ctx.q_real(wid)
        d = (0.0 if ctx.loaded(wid) == req.model_id
             else ctx.delay_med(req.wake_kind))
        budget = ctx.slo - q - d
        freq = freq_for_slo(e_lut, budget, self.f_min) if budget > 0 else 1.0
        return PlacementDecision(worker=wid, wake=False, freq=freq,
                                 reason=f"dvfs_f{freq:.3f}")


@register_scheduler("elastic_fcfs")
class ElasticFcfsScheduler(FcfsScheduler):
    """Elastic-FCFS 放置层：FCFS 全局负载最小（含休眠兜底）。

    与 FCFS+休眠（活跃优先，忙则唤醒）区分：EWMA 预供给已按预测 tick 维持
    活跃集合，放置层仅复用"全局负载最小"（含休眠 worker，q=0 天然优先）；
    仅在供给不足（休眠 worker 负载最小）时触发请求驱动唤醒兑底——保持
    预供给语义不被请求驱动唤醒污染。
    """

    name = "elastic_fcfs"

    def on_request(self, req: Request, ctx: SchedContext) -> PlacementDecision:
        wid = min(ctx.active_ids() + ctx.sleep_ids(),
                  key=lambda w: (ctx.q_real(w), w))
        target_sleep = not ctx.engine.workers[wid].active
        return PlacementDecision(worker=wid, wake=target_sleep,
                                 reason="wake" if target_sleep else "fcfs")


@register_scheduler("dvfs_supply")
class DvfsFcfsSupplyScheduler(DvfsFcfsScheduler):
    """DVFS+Sleep：DVFS 降频 + FCFS 放置（含休眠 worker）+ 供给层休眠。

    放置语义与 FCFS+休眠 相同 = 活跃优先，排队深度感知唤醒（q_wake 参数，
    fcfs.py 说明）；相比 FCFS+休眠，降频再削少量动态功耗，但降频拖慢执行、
    恶化尾部延迟（真实违约上升，附录）。
    """

    name = "dvfs_supply"

    def __init__(self, f_min: float = 0.9, q_wake: float = 0.0):
        super().__init__(f_min=f_min)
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
        elif ctx.sleep_ids():
            wid = min(ctx.sleep_ids(), key=lambda w: (ctx.q_real(w), w))
        else:
            wid = min(active, key=lambda w: (ctx.q_real(w), w))
        target_sleep = not ctx.engine.workers[wid].active
        e_lut = ctx.lut.lookup(req.model_id)
        q = ctx.q_real(wid)
        d = (0.0 if ctx.loaded(wid) == req.model_id
             else ctx.delay_med(req.wake_kind))
        budget = ctx.slo - q - d
        freq = freq_for_slo(e_lut, budget, self.f_min) if budget > 0 else 1.0
        return PlacementDecision(worker=wid, wake=target_sleep, freq=freq,
                                 reason="wake" if target_sleep else "dvfs")
