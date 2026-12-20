# -*- coding: utf-8 -*-
"""领域模型：请求、worker 状态、放置决策、模拟结果、能耗账本。

设计原则：
- 纯数据载体（dataclass），不承载逻辑——逻辑在 simulator/ 与 scheduler/
- Ledger 为能耗三类独立记账 + 守恒断言
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Request:
    """一个推理请求。

    t: 到达时刻（秒，相对请求流起点，按 gmt_create 排序）
    exec_true: 真实执行时间（秒）
    exec_pred: LUT/模型预测执行时间（秒，M3 填充；调度前必须非 None）
    wake_kind: 唤醒/加载类型键（"lora" | "pipeline" | "base"）
    """

    idx: int
    t: float
    model_id: str
    request_type: str
    exec_true: float
    exec_pred: Optional[float] = None
    wake_kind: str = "base"
    group_id: str = ""
    features: Dict[str, float] = field(default_factory=dict)


@dataclass
class WorkerState:
    """单个 worker 的可变状态。

    state: "active"（通电，含空闲）| "sleep"（休眠，功耗 0）
    W: 剩余工作量（秒；PS 下多请求共享 cap，总工作量线性减少）
    loaded: 当前加载的模型
    freq: 频率倍率（DVFS 基线用，默认 1.0）
    idle_since: 进入连续空闲的时刻（None = 非空闲）
    last_t: 上次负载推进时刻
    """

    state: str = "active"
    W: float = 0.0
    loaded: Optional[str] = None
    freq: float = 1.0
    idle_since: Optional[float] = None
    last_t: float = 0.0

    def is_idle(self) -> bool:
        return self.W <= 1e-9 and self.state == "active"


@dataclass(frozen=True)
class PlacementDecision:
    """调度器返回的放置决策。

    d_load：加载延迟预测值（秒；0 = 已加载同模型）。调度层预测用类型化中位值
    ；引擎放置时独立抽样真实加载延迟支付——
    预测值与真实值分离（预测误差即违约风险的来源之一）。
    """

    worker: int                      # 目标 worker
    wake: bool = False               # 是否需要唤醒（目标处于休眠）
    d_load: float = 0.0              # 加载延迟预测值
    fallback: bool = False           # 是否走保底（接受违约）
    reason: str = ""                 # 决策理由
    freq: float = 1.0                # DVFS 请求级频率倍率（附录 基线；主机制恒 1.0）


@dataclass
class CompletionRecord:
    """每请求的完成记录。"""

    t_arrive: float
    t_comp_dec: float                # 决策口径完成时刻（基于 LUT 预测）
    t_comp_true: float               # 真实口径完成时刻（基于真实执行时间）
    exec_true: float
    worker: int


@dataclass
class SimResult:
    """一次模拟运行的结果汇总。"""

    energy: float = 0.0              # 总能耗（归一化）
    n_req: int = 0
    viol_dec: int = 0
    viol_true: int = 0
    n_wake: int = 0
    n_switch: int = 0
    n_cache_hit: int = 0            # 零加载命中次数（K=1 统计已加载命中）
    wake_cost: float = 0.0           # E_wake（α·Σd）
    total_exec: float = 0.0          # Σe（真实执行时间）
    total_d_load: float = 0.0        # Σd（加载延迟总秒数）
    comps: List[CompletionRecord] = field(default_factory=list)
    active_history: List[Tuple[float, int]] = field(default_factory=list)
    ledger: Optional["EnergyLedger"] = None

    @property
    def viol_dec_pct(self) -> float:
        return 100.0 * self.viol_dec / self.n_req if self.n_req else 0.0

    @property
    def viol_true_pct(self) -> float:
        return 100.0 * self.viol_true / self.n_req if self.n_req else 0.0

    @property
    def cache_hit_pct(self) -> float:
        """零加载命中率（%）：请求到达时模型已在 worker 显存（无需加载）。

        K=1 时为单模型基线值（恰好已加载）；K=3 增量即多模型驻留贡献。
        """
        return 100.0 * self.n_cache_hit / self.n_req if self.n_req else 0.0


@dataclass
class EnergyLedger:
    """能耗账本：E_exec / E_idle / E_wake 三类独立记账。

    E_exec = (1−α)·Σe（请求执行）
    E_idle = α·Σ_w idle_time_w（通电非执行时间）
    E_wake = α·Σd（加载/唤醒期，按空闲功率计价）
    守恒断言：|E_total − (E_exec + E_idle + E_wake)| < 1e-9
    """

    alpha: float
    e_exec: float = 0.0
    e_idle: float = 0.0
    e_wake: float = 0.0

    @property
    def total(self) -> float:
        return self.e_exec + self.e_idle + self.e_wake

    def add_exec(self, e_true: float) -> None:
        """请求执行能耗增量：E_exec += (1−α)·e。"""
        self.e_exec += (1.0 - self.alpha) * e_true

    def add_idle(self, dt: float, n_active: int) -> None:
        """空闲能耗增量：E_idle += α·dt·n_active（通电即计）。"""
        self.e_idle += self.alpha * dt * n_active

    def add_wake(self, d: float) -> None:
        """唤醒/加载能耗增量：E_wake += α·d。"""
        self.e_wake += self.alpha * d

    def assert_conserved(self, e_total: float) -> None:
        """守恒断言：总能耗必须等于三分量之和。"""
        diff = abs(e_total - self.total)
        if diff > 1e-9:
            raise AssertionError(
                f"能耗不守恒: e_total={e_total:.6f} != Ee+Ei+Ew={self.total:.6f} (diff={diff:.2e})")

    def breakdown(self) -> Dict[str, float]:
        return {"exec": self.e_exec, "idle": self.e_idle, "wake": self.e_wake,
                "total": self.total}
