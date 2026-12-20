# -*- coding: utf-8 -*-
"""扩散服务系统基线。

MixFusion（PPoPP 2026）、TetriServe（ASPLOS 2026）、GF-DiT（arXiv 2026）
三类系统的核心机制均为**细粒度并行缩短请求执行时间**（补丁级/步级/
轨迹级并行），在 SLEEP-DM 模拟框架中的等价实现：

- 全活跃（supply=None）：三系统均无供给层休眠（能耗不在其优化目标）
- 放置：Min-Completion（全活跃下最优放置，与 Festina 复现口径一致；
  其隐含的负载最小+亲和语义等价于 SLO 感知的完成时间最小化）
- 并行加速：由引擎 exec_scale 参数统一施加（<1 缩短执行时间线，
  执行能耗按计算量守恒记账）——加速倍率按各报告性能保守映射，
  由实验脚本传入；调度器与执行时间解耦，三者的放置语义一致
"""
from __future__ import annotations

from ..base import register_scheduler
from .compare import MinCompletionScheduler


@register_scheduler("mixfusion")
class MixfusionScheduler(MinCompletionScheduler):
    """MixFusion式（PPoPP 2026）：补丁级并行 + 缓存管理 + SLO感知调度。

    混合分辨率请求的补丁级批处理缩短有效执行时间（exec_scale<1）。
    """

    name = "mixfusion"


@register_scheduler("tetriserve")
class TetriserveScheduler(MinCompletionScheduler):
    """TetriServe式（ASPLOS 2026）：步级序列并行 + 轮次调度。

    请求按截止时间动态调整并行度（exec_scale<1 缩短有效执行时间）。
    """

    name = "tetriserve"


@register_scheduler("gf_dit")
class GfDitScheduler(MinCompletionScheduler):
    """GF-DiT式（arXiv 2026）：GPU并行度作为一等可调度资源 + 弹性并行。

    轨迹任务分解与无组集合通信实现微秒级在线重组（exec_scale<1）。
    """

    name = "gf_dit"
