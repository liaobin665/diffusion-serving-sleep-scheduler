# -*- coding: utf-8 -*-
"""功耗模型层：线性功耗模型 P(u)、唤醒延迟计价、wake_kind 派生。

口径：
- P(u) = α + (1−α)·u：线性功耗模型，u 为 GPU 利用率（0~1）
- E_load = d × α：加载期间以空闲功耗耗电
- 唤醒延迟按模型类型取生产实测中位：LoRA 4.4s / 流水线 8.5s / 基座 22.7s
- 请求流中 wake_kind 映射（经 数据探查2 验证）：num_lora>0 → lora，否则 → base；
  "pipeline" 是第三类加载事件（模型流水线更新），请求流中无直接映射对象
"""
from __future__ import annotations

from typing import Dict

from config.schemas import WAKE_MEDIAN_BASE, WAKE_MEDIAN_LORA, WAKE_MEDIAN_PIPE

# 类型化唤醒延迟表
WAKE_MEDIAN_S: Dict[str, float] = {
    "lora": WAKE_MEDIAN_LORA,        # 4.4
    "pipeline": WAKE_MEDIAN_PIPE,    # 8.5
    "base": WAKE_MEDIAN_BASE,        # 22.7
}


def wake_kind_for_request(num_lora: float) -> str:
    """请求 → 唤醒/加载类型键。

    数据探查结论：请求流中 num_lora>0 的请求（4,494 条）携带 LoRA，
    走 LoRA 更新（4.4s）；其余（22,299 条）需加载完整基座模型（22.7s）。
    """
    return "lora" if num_lora > 0 else "base"


def wake_delay_s(kind: str, wake_mode: str, wake_median_s: float = 8.5) -> float:
    """按唤醒模式返回加载延迟（秒）。

    - typed：按 kind 查 WAKE_MEDIAN_S
    - fixed：统一固定值 wake_median_s（附录 唤醒成本敏感性）
    """
    if wake_mode == "fixed":
        return float(wake_median_s)
    if kind not in WAKE_MEDIAN_S:
        raise KeyError(f"未知唤醒类型 {kind!r}，可用 {sorted(WAKE_MEDIAN_S)}")
    return WAKE_MEDIAN_S[kind]


def P(u: float, alpha: float) -> float:
    """线性功耗模型：P(u) = α + (1−α)·u。

    u 为利用率（0~1）；u=0 时 P=α（空闲功率），u=1 时 P=1（满功率）。
    """
    return alpha + (1.0 - alpha) * u
