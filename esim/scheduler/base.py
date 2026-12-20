# -*- coding: utf-8 -*-
"""调度器与供给控制器抽象基类（计划决策 4：可插拔策略 + 装饰器注册表）。

- Scheduler.on_request(req, ctx) -> PlacementDecision：请求到达时的放置决策
- SupplyController：供给层接口（反应式/EWMA 两种实现；主实验默认反应式）
- SchedContext：引擎提供给调度器的只读视图（查询 + 参数），不暴露内部可变状态
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from ..core.types import PlacementDecision, Request


@dataclass(frozen=True)
class SchedContext:
    """调度器可见的只读上下文（引擎每事件构建）。

    delay_med_s: 三类加载延迟中位（秒），调度预测用
    """

    now: float
    slo: float
    cap: float
    lut: Any                       # Lut（O(1) 查询期望执行时间）
    delay_med_s: Dict[str, float]
    engine: Any                    # SimEngine（只读查询经下列方法）

    # ---- 引擎视图 ----
    def active_ids(self) -> List[int]:
        return [w.wid for w in self.engine.workers if w.active]

    def sleep_ids(self) -> List[int]:
        return [w.wid for w in self.engine.workers if not w.active]

    def any_sleep_id(self) -> Optional[int]:
        for w in self.engine.workers:
            if not w.active:
                return w.wid
        return None

    def q_pred(self, wid: int) -> float:
        return self.engine.workers[wid].q_pred(self.now)

    def q_real(self, wid: int) -> float:
        return self.engine.workers[wid].q_real(self.now)

    def loaded(self, wid: int) -> Optional[str]:
        return self.engine.workers[wid].loaded

    def has_model(self, wid: int, model_id: str) -> bool:
        """模型是否在 worker 驻留缓存中（V6 多模型驻留）。"""
        return self.engine.workers[wid].has_model(model_id)

    def delay_med(self, wake_kind: str) -> float:
        return self.delay_med_s.get(wake_kind, self.delay_med_s["base"])


class Scheduler:
    """放置策略抽象基类。"""

    name: str = "base"

    def on_request(self, req: Request, ctx: SchedContext) -> PlacementDecision:
        raise NotImplementedError


class SupplyController:
    """集群供给层接口：把空闲转化为休眠、响应唤醒请求。

    主实验（主结果/消融）：反应式——引擎 IDLE_TIMEOUT 事件触发休眠；
    唤醒由调度层 fallback 决策驱动（引擎执行）。EWMA 增强在 M5/附录 实现。
    """

    name: str = "reactive"

    def on_worker_idle(self, wid: int, now: float) -> None:
        """worker 刚空闲（引擎完成事件后调用；可覆盖以取消休眠等）。"""

    def on_worker_busy(self, wid: int, now: float) -> None:
        """worker 恢复忙碌（引擎放置请求后调用）。"""

    def pick_sleep_worker(self, now: float) -> Optional[int]:
        """选择并确认唤醒的休眠 worker（返回 wid；None = 无休眠 worker）。"""
        return None

    def on_supply_tick(self, now: float, ctx: SchedContext) -> None:
        """周期 tick（EWMA 预供给用；反应式无需实现）。"""


# ---------------- 注册表 ----------------
SCHEDULERS: Dict[str, type] = {}
SUPPLIES: Dict[str, type] = {}


def register_scheduler(name: str):
    def deco(cls):
        SCHEDULERS[name] = cls
        cls.name = name
        return cls
    return deco


def register_supply(name: str):
    def deco(cls):
        SUPPLIES[name] = cls
        cls.name = name
        return cls
    return deco
