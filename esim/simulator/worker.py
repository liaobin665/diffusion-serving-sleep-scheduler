# -*- coding: utf-8 -*-
"""Worker 状态机：M/G/1-PS 排队语义 + 通电/休眠状态（计划决策 2）。

PS 语义：所有活动请求共享 worker 容量 cap，每个请求以 cap/n_active 速率推进；
新请求加入后完成事件按剩余工作量重排。仿真用**真实**执行时间线（rem_real），
调度器经 q_pred() 查询**预测**时间线（rem_pred，LUT 口径）——双账本平行衰减，
互不干扰。

加载延迟 d 作为请求工作量的一部分进入双账本。

性能设计：PS 下总剩余工作量恒以速率 cap 线性消耗（与并发数无关），
因此 q_real()/q_pred() 为 O(1) 总账查询（不逐 job 推进）；完整逐 job 同步
（_sync，O(n)）仅在放置与完成事件时发生——26,793 请求全轨迹可秒级完成。
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import OrderedDict
from typing import List, Optional

from ..core.types import Request


@dataclass
class Job:
    """队列中的一个请求（PS 共享服务）。"""

    req: Request
    rem_real: float              # 真实剩余工作量（d_real + e_true×exec_scale/freq 起算）
    rem_pred: float              # 预测剩余工作量（d_pred + e_lut×exec_scale/freq 起算）
    t_comp_dec: float            # 放置时刻的预测完成时刻
    e_true: float                # 真实执行时间（记账用，原值）
    freq: float = 1.0            # DVFS 请求级频率倍率（降频拉长执行：工作量 ÷ freq）
    exec_scale: float = 1.0      # 并行加速倍率（<1 缩短执行时间线；能耗按 e_true 记账）


class Worker:
    """单个 GPU worker 的可变状态与 PS 队列逻辑。"""

    def __init__(self, wid: int, cap: float = 1.0, cache_cap: int = 1):
        self.wid = wid
        self.cap = cap            # 服务容量（归一化 1.0；DVFS 基线乘以 freq）
        self.state: str = "active"   # "active"（通电）| "sleep"（休眠，功耗 0）
        self.loaded: Optional[str] = None   # 当前加载模型（休眠置 None）
        self.freq: float = 1.0    # DVFS 频率倍率（仅 DVFS 基线用）
        self.queue: List[Job] = []
        self.idle_since: Optional[float] = None   # 连续空闲起始时刻
        self.last_t: float = 0.0  # 上次完整同步时刻
        self._q_real: float = 0.0  # 总剩余账（真实，O(1) 查询）
        self._q_pred: float = 0.0  # 总剩余账（预测，O(1) 查询）
        # 多模型驻留缓存（V6）：LRU 容量 cache_cap，休眠不清空（唤醒后
        # 免重加载）；cache_cap=1 时与单模型语义等价（回归兼容）
        self.cache_cap = max(1, int(cache_cap))
        self._cache: OrderedDict[str, None] = OrderedDict()
        self.n_cache_hit = 0      # 缓存命中计数（统计用）
        # 状态区间懒结算（V6 放大优化）：busy/idle/sleep 秒只在状态变化或
        # 仿真收尾时按 [settle_t, now] 一次结清（O(1)），替代引擎逐事件
        # O(N_w) 遍历——时间账本语义不变，N 倍放大后可承受
        self._settle_t: float = 0.0
        self._acc_busy = 0.0
        self._acc_idle = 0.0
        self._acc_sleep = 0.0

    def settle(self, now: float) -> None:
        """结算 [settle_t, now] 区间到当前状态（busy/idle/sleep，O(1)）。

        调用时机：状态转变前（sleep/wake/队列空非空翻转）与仿真收尾。
        """
        dt = now - self._settle_t
        if dt <= 0:
            self._settle_t = now
            return
        self._settle_t = now
        if self.state == "sleep":
            self._acc_sleep += dt
        elif not self.queue:
            self._acc_idle += dt
        else:
            self._acc_busy += dt

    def has_model(self, model_id: str) -> bool:
        """模型是否在驻留缓存中（含当前 loaded；休眠期间缓存保留）。"""
        return model_id in self._cache

    def touch_model(self, model_id: str) -> None:
        """加载/使用模型：置为最近使用，容量满则淘汰最久未用（LRU）。"""
        if model_id in self._cache:
            self._cache.move_to_end(model_id)
        else:
            self._cache[model_id] = None
            while len(self._cache) > self.cache_cap:
                self._cache.popitem(last=False)

    # ---------- 状态查询 ----------
    @property
    def active(self) -> bool:
        return self.state == "active"

    @property
    def n_active(self) -> int:
        return len(self.queue)

    def idle(self) -> bool:
        """队列空 = 空闲（通电或休眠均视为无工作）。"""
        return len(self.queue) == 0

    # ---------- 负载推进（PS） ----------
    def _sync(self, now: float) -> None:
        """完整逐 job 同步到 now（O(n)，仅放置/完成事件时调用）。

        PS 下同步区间内并发数不变，每个 job 以 cap/n 速率推进。
        """
        if self.state == "sleep" or not self.queue or now <= self.last_t:
            self.last_t = now
            return
        dt = now - self.last_t
        rate = self.cap / len(self.queue)
        for j in self.queue:
            j.rem_real = max(0.0, j.rem_real - dt * rate)
            j.rem_pred = max(0.0, j.rem_pred - dt * rate)
        self._q_real = sum(j.rem_real for j in self.queue)
        self._q_pred = sum(j.rem_pred for j in self.queue)
        self.last_t = now

    def q_real(self, now: float) -> float:
        """真实剩余总工作量（O(1)：总账按 cap 线性消耗，与并发数无关）。"""
        if not self.queue or self.state == "sleep":
            return 0.0
        return max(0.0, self._q_real - (now - self.last_t) * self.cap)

    def q_pred(self, now: float) -> float:
        """预测剩余总工作量。"""
        if not self.queue or self.state == "sleep":
            return 0.0
        return max(0.0, self._q_pred - (now - self.last_t) * self.cap)

    def next_completion(self, now: float) -> Optional[float]:
        """下一次请求完成事件时刻（真实时间线；无队列返回 None）。"""
        if not self.queue or self.state == "sleep":
            return None
        self._sync(now)
        mn = min(j.rem_real for j in self.queue)
        return now + mn * len(self.queue) / self.cap

    # ---------- 队列操作 ----------
    def add(self, req: Request, d_real: float, d_pred: float,
            e_true: float, e_lut: float, t_comp_dec: float, now: float,
            freq: float = 1.0, exec_scale: float = 1.0) -> None:
        """放入请求：工作量 = 加载延迟 + 执行时间×缩放/频率（双账本）。

        freq 为 DVFS 请求级频率：降频拉长执行时长（工作量÷freq），
        主机制恒 1.0 不受影响。exec_scale 为并行加速倍率（扩散服务基线，
        <1 缩短执行时间线；能耗按 e_true 原值记账——并行不改变总计算量）。
        加载延迟 d 为 GPU 外成本，不随频率/缩放变化。
        """
        self._sync(now)
        self.queue.append(Job(req, d_real + e_true * exec_scale / freq,
                              d_pred + e_lut * exec_scale / freq,
                              t_comp_dec, e_true, freq, exec_scale))
        self._q_real += d_real + e_true * exec_scale / freq
        self._q_pred += d_pred + e_lut * exec_scale / freq
        self.idle_since = None
        self.last_t = now

    def complete_due(self, now: float) -> List[Job]:
        """取出到 now 为止已完成的请求（PS 完成事件触发时调用）。"""
        self._sync(now)
        done = [j for j in self.queue if j.rem_real <= 1e-9]
        if done:
            self.queue = [j for j in self.queue if j.rem_real > 1e-9]
            self._q_real = sum(j.rem_real for j in self.queue)
            self._q_pred = sum(j.rem_pred for j in self.queue)
        return done

    # ---------- 供给状态 ----------
    def sleep(self) -> None:
        """休眠：功耗 0；断电 → 已加载模型失效 + 驻留缓存清空。"""
        self.state = "sleep"
        self.loaded = None
        self._cache.clear()
        self.idle_since = None

    def wake(self, now: float) -> None:
        self.state = "active"
        self.last_t = now
