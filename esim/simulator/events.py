# -*- coding: utf-8 -*-
"""模拟事件定义（计划决策 1：heapq 全局事件队列）。

事件类型：请求到达 / 请求完成 / 空闲超时（休眠检查）/ 供给 tick（EWMA 可选增强）。
时间精度 float 秒；堆序按 (t, seq) —— tie-break 按入队序号保证确定性。
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class EventType(Enum):
    REQ_ARRIVAL = 1      # 请求到达 → 调度层放置
    REQ_COMPLETE = 2     # worker 上一个请求完成（PS 排程，真实时间线）
    IDLE_TIMEOUT = 3     # worker 连续空闲 ≥ θ → 供给层休眠检查
    SUPPLY_TICK = 4      # 供给层周期 tick（EWMA 预供给，附录 用）


@dataclass(frozen=True)
class SimEvent:
    t: float
    seq: int
    kind: EventType
    worker: int = -1
    req_idx: int = -1

    def __lt__(self, other: "SimEvent") -> bool:
        # heapq 需要全序；t 相同按 seq（engine 已保证 seq 全局递增）
        return (self.t, self.seq) < (other.t, other.seq)
