# -*- coding: utf-8 -*-
"""PS（处理器共享）排队工具。

 M/G/1-PS 语义（式）：worker 记 Q_w（剩余工作量）与 n_active，
请求以 cap/n_active 速率共享容量；调度器预测完成时间
T_comp(w) = t_now + (Q_w + e_lut) / cap_w。
本模块只提供纯函数工具；事件驱动的 PS 推进语义在 simulator/worker.py。
"""
from __future__ import annotations


def ps_completion_delta(q_w: float, e: float, cap: float = 1.0) -> float:
    """PS 下请求放入 worker w 后的预期完成时间增量（秒）。

     ：T_comp(w) = t_now + (Q_w + d_model + e_lut)/cap_w。
    这里返回 (Q_w + e)/cap（不含加载延迟 d，由调用方另行加）。
    """
    if cap <= 0:
        raise ValueError(f"cap 必须为正，got {cap}")
    return (q_w + e) / cap


def ps_share(cap: float, n_active: int) -> float:
    """PS 共享服务速率：cap / n_active（n_active 个请求并发时）。"""
    if n_active <= 0:
        return 0.0
    return cap / n_active
