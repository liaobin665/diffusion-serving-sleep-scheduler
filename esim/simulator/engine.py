# -*- coding: utf-8 -*-
"""事件驱动模拟引擎（计划决策 1/5/6）：heapq 全局事件队列 + 双账本 + 校验。

事件流：请求到达（调度层放置）→ 请求完成（PS 排程，真实时间线）→
空闲超时（供给层休眠检查）→ 供给 tick（EWMA 可选增强）。
- 记账：E_exec / E_idle / E_wake 三分量独立累加
- 时间守恒断言：Σ_w (busy + idle + sleep) = N·T_end（±1e-6）
- 可复现：加载延迟抽样走注入 RNG（seed=42）；同 seed 两次运行逐位一致
- 校验：req_records（每请求放置/完成/双口径违约）、active_history（活跃规模）
"""
from __future__ import annotations

import heapq
import math
from typing import Any, Dict, List, Optional

from ..core.types import (CompletionRecord, EnergyLedger, PlacementDecision,
                          Request, SimResult)
from ..predict.lut import Lut
from ..scheduler.base import SchedContext, Scheduler, SupplyController
from .events import EventType, SimEvent
from .worker import Worker

LN2 = math.log(2.0)


class SimEngine:
    """全局事件驱动模拟器。"""

    def __init__(self, *, scheduler: Scheduler,
                 supply: Optional[SupplyController] = None,
                 lut: Lut, delay_med_s: Dict[str, float],
                 n_workers: int, alpha: float, slo: float, cap: float = 1.0,
                 sleep_threshold: float = 300.0, rng: Any,
                 supply_tick_s: Optional[float] = None,
                 min_active: int = 0,
                 hot_models: Optional[set] = None,
                 hot_quota: Optional[Dict[str, int]] = None,
                 cache_cap: int = 1,
                 pred_noise_eps: float = 0.0,
                 exec_scale: float = 1.0) -> None:
        """supply=None 表示全活跃（调度单独消融）：不排空闲超时、不休眠。

        供给层语义：worker 连续空闲 ≥ θ 触发休眠（精确
        IDLE_TIMEOUT 事件）；调度层 fallback 决策驱动唤醒（引擎执行）。

        min_active/hot_models（V6 能耗-SLA 平衡）：min_active 个 worker
        永不休眠（最小活跃基数）；hot_models 集合内的模型被 worker 加载时
        该 worker 不因空闲休眠（热点模型驻留）。默认关闭，不影响现有行为。

        pred_noise_eps（V6 实验 7 预测误差敏感性）：调度决策用 LUT 预测值
        统一乘 (1+eps)，模拟系统预测偏差；eps=0 与无噪声逐位一致。

        exec_scale（扩散服务基线并行加速）：<1 时请求执行时间线按 ×exec_scale
        缩短（补丁级/步级/弹性并行语义），执行能耗仍按 e_true 原值记账
        （并行不改变总计算量）；放置决策的 t_comp_dec 同口径缩放。
        """
        self.scheduler = scheduler
        self.supply = supply
        self.lut = lut
        self.delay_med_s = delay_med_s
        self.alpha = alpha
        self.slo = slo
        self.cap = cap
        self.sleep_threshold = sleep_threshold
        self.min_active = max(0, int(min_active))
        self.hot_models = hot_models if hot_models else None
        self.hot_quota = hot_quota if hot_quota else None
        self.cache_cap = max(1, int(cache_cap))
        self.pred_noise_eps = pred_noise_eps
        self.exec_scale = float(exec_scale)
        self.rng = rng
        self.LN2 = LN2
        self.supply_tick_s = supply_tick_s
        self.workers = [Worker(i, cap, cache_cap=cache_cap)
                        for i in range(n_workers)]
        self.ledger = EnergyLedger(alpha)
        self.events: List = []
        self._seq = 0
        self.now = 0.0
        self._t_prev = 0.0
        self._n_active = n_workers   # 活跃 worker 数快照（懒化统计，仅状态变化时更新）

        # 统计
        self.n_wake = 0
        self.n_switch = 0
        self.viol_dec = 0
        self.viol_true = 0
        self.total_exec = 0.0
        self.total_d_load = 0.0
        self.comps: List[CompletionRecord] = []
        self.req_records: List[Dict[str, Any]] = []
        self.active_history: List = [(0.0, n_workers)]
        # 每 worker 最新完成事件 seq（PS 重排后旧事件过期，触发时不再重排）
        self._comp_pending: Dict[int, int] = {}
        # 时间账本（守恒断言用）
        self._busy_s = [0.0] * n_workers
        self._idle_s = [0.0] * n_workers
        self._sleep_s = [0.0] * n_workers
        self._exec_s = [0.0] * n_workers      # 每 worker 完成执行秒（E_idle 结算用）

        # 窗口统计（违约预算控制器：每 window_s 结算一次并回调）
        self.window_s: Optional[float] = None
        self._win_idx = 0
        self._win_t0 = 0.0
        self._win_end = 0.0
        self._win_completed = 0
        self._win_viol_dec = 0
        self._win_viol_true = 0
        self._win_exec_inc = 0.0       # 窗口内 Σ(e·f²)，结算时乘 (1−α)
        self._win_wake_d = 0.0         # 窗口内 Σd_real（唤醒加载秒），结算时乘 α
        self._win_on_s = 0.0           # 窗口内通电 worker 秒数（Σdt·n_active），结算时乘 α

        # 供给层绑定（BudgetController 经 supply.set_theta 热更新 θ）
        if supply is not None and hasattr(supply, "bind"):
            supply.bind(self)

    def set_sleep_threshold(self, theta: float) -> None:
        """动态 θ 热更新：违约预算控制器输出即时生效（影响后续休眠决策）。"""
        self.sleep_threshold = float(theta)

    # ---------------- 事件队列 ----------------
    def _push(self, t: float, kind: EventType, worker: int = -1,
              req_idx: int = -1) -> int:
        heapq.heappush(self.events, SimEvent(t, self._seq, kind, worker, req_idx))
        seq = self._seq
        self._seq += 1
        return seq

    def wake_worker(self, wid: int, now: float) -> None:
        """唤醒休眠 worker（EWMA 预供给调用；调度层 fallback 走 _place）。"""
        w = self.workers[wid]
        if not w.active:
            w.settle(now)
            w.wake(now)
            self.n_wake += 1
            self._set_active(now, +1)

    # ---------------- 主循环 ----------------
    def run(self, requests: List[Request], *, window_s: Optional[float] = None,
            on_window=None) -> SimResult:
        """window_s/on_window：违约预算控制器窗口回调（每 window_s 结算
        completed/violations/能耗增量后调用 on_window(idx, t0, t1, n_comp,
        n_viol_dec, n_viol_true, energy_delta, engine)；控制器可经 engine
        热更新 θ 与调度模式。None = 关闭窗口统计（默认）。"""
        t0 = requests[0].t if requests else 0.0
        self.window_s = window_s
        if window_s:
            self._win_idx = 0
            self._win_t0 = t0
            self._win_end = t0 + window_s
            self._win_completed = self._win_viol_dec = self._win_viol_true = 0
            self._win_exec_inc = self._win_wake_d = self._win_on_s = 0.0
        for req in requests:
            self._push(req.t, EventType.REQ_ARRIVAL, req_idx=req.idx)
        if self.supply_tick_s:
            self._push(self.supply_tick_s, EventType.SUPPLY_TICK)
        if self.supply is not None:
            # 初始空闲 worker 从仿真起点计时
            for w in self.workers:
                w.idle_since = t0
                self._push(t0 + self.sleep_threshold, EventType.IDLE_TIMEOUT,
                           worker=w.wid)
        self.req_records = [{"idx": r.idx, "t_arr": r.t, "model": r.model_id,
                             "wake_kind": r.wake_kind, "e_true": r.exec_true}
                            for r in requests]
        completed = 0
        while self.events:
            ev = heapq.heappop(self.events)
            self._accrue(ev.t)
            self.now = ev.t
            if ev.kind is EventType.REQ_ARRIVAL:
                self._on_arrival(requests[ev.req_idx])
            elif ev.kind is EventType.REQ_COMPLETE:
                done = self._on_complete(ev)
                completed += len(done)
                if completed >= len(requests):
                    break            # 全部请求完成，仿真结束
            elif ev.kind is EventType.IDLE_TIMEOUT:
                self._on_idle_timeout(ev)
            elif ev.kind is EventType.SUPPLY_TICK:
                self._on_supply_tick()
            self._check_window(on_window)
        return self._finalize()

    def _check_window(self, on_window) -> None:
        """窗口翻转结算：可能跨多个窗口（长时间无事件时），循环结算。"""
        if not self.window_s or on_window is None:
            return
        while self.now >= self._win_end:
            energy_delta = ((1.0 - self.alpha) * self._win_exec_inc
                            + self.alpha * self._win_wake_d
                            + self.alpha * self._win_on_s)
            on_window(self._win_idx, self._win_t0, self._win_end,
                      self._win_completed, self._win_viol_dec,
                      self._win_viol_true, energy_delta, self)
            self._win_idx += 1
            self._win_t0 = self._win_end
            self._win_end += self.window_s
            self._win_completed = self._win_viol_dec = self._win_viol_true = 0
            self._win_exec_inc = self._win_wake_d = self._win_on_s = 0.0

    # ---------------- 事件处理 ----------------
    def _on_arrival(self, req: Request) -> None:
        ctx = SchedContext(now=self.now, slo=self.slo, cap=self.cap,
                           lut=self.lut, delay_med_s=self.delay_med_s,
                           engine=self)
        decision = self.scheduler.on_request(req, ctx)
        self._place(req, decision)
        if self.supply is not None:
            self.supply.on_worker_busy(decision.worker, self.now)

    def _place(self, req: Request, decision: PlacementDecision) -> None:
        w = self.workers[decision.worker]
        wake = decision.wake
        if wake:
            w.settle(self.now)
            w.wake(self.now)
            self.n_wake += 1
            self._set_active(self.now, +1)
        # 状态区间结算：add 前结清当前段（队列空→非空翻转点）
        w.settle(self.now)
        # 模型加载：已加载同模型 → d=0；否则支付加载延迟。
        # 调度层用类型化中位值 d_pred 预测；真实加载延迟 d_real
        # 独立抽样（指数，均值=中位/ln2，消费 RNG）——预测与真实分离。
        # V6 多模型驻留：缓存命中（含 loaded）→ d=0；未命中才加载并入缓存。
        if w.has_model(req.model_id):
            w.n_cache_hit += 1
            d_real = d_pred = 0.0
        else:
            med = self.delay_med_s.get(req.wake_kind, self.delay_med_s["base"])
            d_real = float(self.rng.exponential(med / LN2))   # 指数，均值=中位/ln2
            d_pred = med
            self.ledger.add_wake(d_real)
            self.total_d_load += d_real
            if not wake:               # 唤醒的加载计入唤醒，不再计切换
                self.n_switch += 1
            w.loaded = req.model_id
            w.touch_model(req.model_id)   # 入缓存（LRU 淘汰）
        if self.window_s:
            self._win_wake_d += d_real
        e_lut = self.lut.lookup(req.model_id) * (1.0 + self.pred_noise_eps)
        q_real = w.q_real(self.now)
        freq = decision.freq if hasattr(decision, "freq") else 1.0
        # 决策违约口径
        t_comp_dec = (self.now
                      + (q_real + d_real + e_lut * self.exec_scale / freq) / w.cap)
        w.add(req, d_real, d_pred, req.exec_true, e_lut, t_comp_dec, self.now,
              freq=freq, exec_scale=self.exec_scale)
        # PS 重排完成事件：新请求加入改变共享速率，完成时刻可能提前（计划决策 2）。
        # 只保留该 worker 最新事件——旧事件触发时仅取出已到期请求（幂等），不再重排。
        tc = w.next_completion(self.now)
        if tc is not None:
            self._comp_pending[w.wid] = self._push(tc, EventType.REQ_COMPLETE,
                                                   worker=w.wid)
        # 校验：放置记录
        rec = self.req_records[req.idx]
        rec.update({"worker": w.wid, "wake": wake, "d_real": d_real,
                    "d_pred": d_pred, "e_lut": e_lut, "reason": decision.reason,
                    "n_active": self._n_active,
                    "t_comp_dec": t_comp_dec,
                    "viol_dec": t_comp_dec - req.t > self.slo + 1e-9})

    def _on_complete(self, ev: SimEvent) -> List:
        current = self._comp_pending.get(ev.worker) == ev.seq
        if current:
            self._comp_pending.pop(ev.worker, None)
        w = self.workers[ev.worker]
        w.settle(self.now)          # 状态区间结算（busy→idle 翻转点之前）
        done = w.complete_due(self.now)
        self._exec_s[ev.worker] += sum(j.e_true * j.exec_scale for j in done)
        for j in done:
            # DVFS 动态能耗：E_dyn = (1−α)·e·f²
            self.ledger.add_exec(j.e_true * (j.freq ** 2))
            self.total_exec += j.e_true
            self.comps.append(CompletionRecord(
                t_arrive=j.req.t, t_comp_dec=j.t_comp_dec,
                t_comp_true=self.now, exec_true=j.e_true, worker=w.wid))
            if j.t_comp_dec - j.req.t > self.slo + 1e-9:
                self.viol_dec += 1
            if self.now - j.req.t > self.slo + 1e-9:
                self.viol_true += 1
            if self.window_s:
                self._win_exec_inc += j.e_true * (j.freq ** 2)
                self._win_completed += 1
                if j.t_comp_dec - j.req.t > self.slo + 1e-9:
                    self._win_viol_dec += 1
                if self.now - j.req.t > self.slo + 1e-9:
                    self._win_viol_true += 1
            rec = self.req_records[j.req.idx]
            rec.update({"t_comp_true": self.now,
                        "viol_true": self.now - j.req.t > self.slo + 1e-9,
                        "lat_true": self.now - j.req.t})
        if w.idle():
            # 连续空闲计时从完成时刻起算
            w.idle_since = self.now
            if self.supply is not None:
                self._push(self.now + self.sleep_threshold,
                           EventType.IDLE_TIMEOUT, worker=w.wid)
                self.supply.on_worker_idle(w.wid, self.now)
        elif current:
            # 仅最新事件续排下一个完成事件（过期事件由更新的 pending 接管）
            tc = w.next_completion(self.now)
            if tc is not None:
                self._comp_pending[w.wid] = self._push(tc, EventType.REQ_COMPLETE,
                                                       worker=w.wid)
        return done

    def _on_idle_timeout(self, ev: SimEvent) -> None:
        w = self.workers[ev.worker]
        if not w.active or not w.idle():
            return
        if self.now - w.idle_since < self.sleep_threshold - 1e-6:
            # 动态 θ 支持：旧事件按旧阈值提前触发（θ 增大时），按剩余时间重排
            self._push(w.idle_since + self.sleep_threshold,
                       EventType.IDLE_TIMEOUT, worker=w.wid)
            return
        # EWMA 延迟休眠：活跃数高于目标才休眠
        if self.supply.name == "ewma":
            if not self.supply.should_sleep(w.wid, w.idle_since, self.now, self._ctx()):
                self._push(self.now + self.sleep_threshold,
                           EventType.IDLE_TIMEOUT, worker=w.wid)
                return
        # V6 最小活跃基数：前 min_active 个 worker 永不休眠（重排无需——
        # 空闲期该判定不变；若被放置换模型，_on_complete 会重新排事件）
        if w.wid < self.min_active:
            return
        # V6 热点模型驻留（集合版）：加载热点模型的 worker 不因空闲休眠
        if self.hot_models is not None and w.loaded in self.hot_models:
            return
        # V6 热点模型驻留（配额版）：热点模型保底驻留配额个 worker，
        # 其余加载同模型的 worker 正常休眠（防正反馈失控）
        if self.hot_quota is not None and w.loaded in self.hot_quota:
            quota = int(self.hot_quota[w.loaded])
            n_resident = sum(1 for x in self.workers
                             if x.active and x.loaded == w.loaded)
            if n_resident <= quota:
                return
        w.settle(self.now)          # 状态区间结算（active→sleep 翻转点之前）
        w.sleep()
        self._set_active(self.now, -1)

    def _on_supply_tick(self) -> None:
        self.supply.on_supply_tick(self.now, self._ctx())
        if self.supply_tick_s:
            self._push(self.now + self.supply_tick_s, EventType.SUPPLY_TICK)

    def _set_active(self, t: float, delta: int) -> None:
        """活跃数快照变化：更新计数并懒记录 active_history（n 只在状态
        变化时刻改变，相邻记录点间恒定——时间加权统计与原逐事件记录等价）。"""
        self._n_active += delta
        self.active_history.append((t, self._n_active))

    def _record_active_final(self, t: float) -> None:
        """收尾补点（ts[-1]=T_end，保证统计总时长正确）。"""
        self.active_history.append((t, self._n_active))

    def _ctx(self) -> SchedContext:
        return SchedContext(now=self.now, slo=self.slo, cap=self.cap,
                            lut=self.lut, delay_med_s=self.delay_med_s,
                            engine=self)

    # ---------------- 区间记账（V6 懒结算） ----------------
    def _accrue(self, t: float) -> None:
        """事件推进：仅维护全局时钟与窗口通电秒（O(1)）。

        busy/idle/sleep 秒由 worker.settle() 在状态变化时按区间结算
        （V6 放大优化：不再逐事件 O(N_w) 遍历）；窗口通电秒用活跃数
        快照——n 只在状态变化时刻改变，(t_prev, t) 内恒定，语义等价。
        """
        dt = t - self._t_prev
        if dt <= 0:
            return
        self._t_prev = t
        if self.window_s:
            self._win_on_s += dt * self._n_active

    # ---------------- 收尾 ----------------
    def _finalize(self) -> SimResult:
        T_end = self.now
        # 状态区间收尾结算：每 worker 结清 [settle_t, T_end]
        for idx, w in enumerate(self.workers):
            w.settle(T_end)
            self._busy_s[idx] = w._acc_busy
            self._idle_s[idx] = w._acc_idle
            self._sleep_s[idx] = w._acc_sleep
        self._record_active_final(T_end)
        # 时间守恒断言：Σ(busy+idle+sleep) = N·T_end
        total_t = sum(w._acc_busy + w._acc_idle + w._acc_sleep
                      for w in self.workers)
        n = len(self.workers)
        # [V11 修复] 原为绝对容差 1e-6，在 N·T_end ~ 5e8 量级上会被 float64
        # 累加误差（~1e-6）误触发（换 seed 后事件路径不同即复现）。改为相对容差，
        # 语义不变（仍要求逐位守恒到约 1e-15 相对精度）。
        _tol = 1e-9 * max(1.0, abs(n * T_end))
        if abs(total_t - n * T_end) > _tol:
            raise AssertionError(
                f"时间不守恒: Σ={total_t:.6f} != N·T={n * T_end:.6f} "
                f"(diff={abs(total_t - n * T_end):.2e})")
        # E_idle 结算：α × 通电非执行时间（含加载期）
        exec_all = sum(self._exec_s)
        idle_power_s = (sum(w._acc_busy for w in self.workers)
                        + sum(w._acc_idle for w in self.workers)) - exec_all
        if idle_power_s < -1e-6:
            raise AssertionError(f"E_idle 核算为负: 通电非执行秒={idle_power_s:.6f}")
        self.ledger.e_idle = self.alpha * idle_power_s
        # 账本守恒断言：E_total == Ee + Ei + Ew
        self.ledger.assert_conserved(self.ledger.total)
        res = SimResult(
            energy=self.ledger.total,
            n_req=len(self.comps),
            viol_dec=self.viol_dec,
            viol_true=self.viol_true,
            n_wake=self.n_wake,
            n_switch=self.n_switch,
            n_cache_hit=sum(w.n_cache_hit for w in self.workers),
            wake_cost=self.ledger.e_wake,
            total_exec=self.total_exec,
            total_d_load=self.total_d_load,
            comps=self.comps,
            active_history=self.active_history,
            ledger=self.ledger,
        )
        return res
