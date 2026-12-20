# -*- coding: utf-8 -*-
"""引擎测试：引擎确定性、账本守恒、预测/真实加载分离、唤醒单次加载、
PS 语义、手算小轨迹。

验收门（计划  M4）：守恒断言过、同 seed 两次运行逐位一致、20 请求小轨迹手算核对。
口径：  算法
+ 决策违约统计用真实抽样加载 d_real；调度决策本身用中位 d_pred
+  精确空闲超时休眠；引擎独立抽样真实加载延迟。
"""
from __future__ import annotations

import numpy as np
import pytest

from esim.core.types import Request
from esim.predict.lut import Lut
from esim.scheduler.baselines.fcfs import FcfsScheduler, FcfsSupplyScheduler
from esim.scheduler.global_layer import EnergyAwareScheduler
from esim.scheduler.supply_layer import ReactiveSupply
from esim.simulator.engine import SimEngine
from esim.simulator.worker import Worker

ALPHA = 0.15
SLO = 69.0
CAP = 1.0
THETA = 300.0
MED = {"lora": 4.4, "pipeline": 8.5, "base": 22.7}


def make_lut() -> Lut:
    from esim.predict.lut import LutEntry

    entries = {m: LutEntry(model_id=m, n=10, mean_s=e, std_s=1.0,
                           p90_s=e * 1.2, p95_s=e * 1.3)
               for m, e in [("m0", 10.0), ("m1", 20.0), ("m2", 30.0)]}
    return Lut(entries, fallback_s=25.0)


def mk_req(idx: int, t: float, model: str, e_true: float) -> Request:
    return Request(idx=idx, t=float(t), model_id=model,
                   request_type="txt2img", exec_true=float(e_true),
                   exec_pred=None, wake_kind="base")


def run_engine(scheduler, supply, reqs, seed=42, n_workers=2):
    rng = np.random.default_rng(seed)
    eng = SimEngine(scheduler=scheduler, supply=supply, lut=make_lut(),
                    delay_med_s=MED, n_workers=n_workers, alpha=ALPHA,
                    slo=SLO, cap=CAP, sleep_threshold=THETA, rng=rng)
    res = eng.run(reqs)
    return eng, res


# ---------- 手算小轨迹（单 worker 串行，同模型仅首请求加载） ----------
def test_20_request_hand_computed_trace():
    """单 worker 串行（请求间隔 >> 单请求耗时）：完成 = 到达 + d + e，逐请求手算核对。"""
    es = [5.0, 10.0, 7.0, 3.0, 12.0, 8.0, 6.0, 9.0, 4.0, 11.0,
          5.0, 13.0, 7.0, 2.0, 10.0, 8.0, 6.0, 12.0, 9.0, 5.0]
    ts = [i * 150.0 for i in range(20)]        # 间隔 150s >> 单请求耗时（d0+e ≤ 92s）
    reqs = [mk_req(i, ts[i], "m0", es[i]) for i in range(20)]
    eng, res = run_engine(FcfsScheduler(), None, reqs, n_workers=1)

    # 手算：同模型串行（每次到达时前一请求必已完成）→ 完成 = 到达 + d + e；
    # 仅首个请求支付加载 d（RNG 第一个指数抽样，seed=42 可独立复算）
    rng = np.random.default_rng(42)
    d0 = float(rng.exponential(MED["base"] / np.log(2.0)))
    expect = [ts[0] + d0 + es[0]]
    for i in range(1, 20):
        expect.append(ts[i] + es[i])
    got = [r["t_comp_true"] for r in eng.req_records]
    assert got == pytest.approx(expect, abs=1e-9)
    # viol_dec：仅 req0 违约（D10 口径=真实抽样 d：t_comp_dec = d0≈78.7 + e_lut 10 ≈ 88.7 > 69）
    # viol_true 仅 req0（seed=42 首个抽样 d0≈78.7s > 69−5，真实完成违约）
    assert res.viol_dec == 1
    assert res.viol_true == 1
    # 完成事件按 FIFO 顺序（单 worker 串行）
    assert [c.t_arrive for c in res.comps] == [r.t for r in reqs]


# ---------- 同 seed 确定性 ----------
def test_same_seed_bitwise_deterministic():
    """同 seed 两次运行：req_records 关键字段逐位一致（M4 验收门）。"""
    reqs = [mk_req(i, float(i * 3), f"m{i % 3}", 5.0 + (i % 5)) for i in range(60)]
    eng1, _ = run_engine(EnergyAwareScheduler(),
                         ReactiveSupply(idle_sleep_s=THETA), reqs)
    eng2, _ = run_engine(EnergyAwareScheduler(),
                         ReactiveSupply(idle_sleep_s=THETA), reqs)
    keys = ("worker", "wake", "d_real", "d_pred", "t_comp_dec",
            "t_comp_true", "viol_dec", "viol_true")
    for r1, r2 in zip(eng1.req_records, eng2.req_records):
        for k in keys:
            assert r1[k] == r2[k], f"字段 {k} 不一致: {r1[k]} vs {r2[k]}"


# ---------- 账本守恒 ----------
def test_ledger_conserved_and_idle_nonnegative():
    """守恒断言 + E_idle 非负（引擎内建断言已触发，这里显式复核）。"""
    reqs = [mk_req(i, float(i * 3), f"m{i % 3}", 5.0 + (i % 5)) for i in range(60)]
    eng, res = run_engine(EnergyAwareScheduler(),
                          ReactiveSupply(idle_sleep_s=THETA), reqs)
    bd = res.ledger.breakdown()
    assert bd["total"] == pytest.approx(bd["exec"] + bd["idle"] + bd["wake"], abs=1e-9)
    assert bd["idle"] >= 0.0 and bd["wake"] >= 0.0
    # 时间守恒：Σ(busy+idle+sleep) = N·T_end（引擎 _finalize 已断言，复核）
    n = len(eng.workers)
    total_t = sum(eng._busy_s) + sum(eng._idle_s) + sum(eng._sleep_s)
    assert total_t == pytest.approx(n * eng.now, abs=1e-6)


# ---------- 决策违约按真实抽样加载统计 ----------
def test_decision_violation_uses_real_load_stat():
    """决策违约统计 = 真实排队 + 真实抽样加载 d_real + LUT exec；调度决策本身仍用中位 d_pred，
    二者分离。"""
    # 单 worker、双请求：req1 在 req0 完成后到达（q=0），m0→m1 切换
    # d_med(base)=22.7（调度决策用）、e_lut(m1)=20 → t_comp_dec 与 d_real 精确一致
    reqs = [mk_req(0, 0.0, "m0", 5.0),
            mk_req(1, 1000.0, "m1", 5.0)]   # 1000s 后 req0 必已完成（d0 << 1000）
    eng, res = run_engine(FcfsScheduler(), None, reqs, n_workers=1)
    r1 = eng.req_records[1]
    assert r1["d_pred"] == pytest.approx(MED["base"], abs=1e-12)
    # 决策完成时刻 = 到达 + (q=0 + 真实抽样 d_real + e_lut)，中位仅用于调度决策
    assert r1["t_comp_dec"] - 1000.0 == pytest.approx(r1["d_real"] + 20.0, abs=1e-9)
    # viol_dec 按真实抽样口径，与 (d_real + 20 > SLO) 阈值一致
    assert r1["viol_dec"] == (r1["t_comp_dec"] - 1000.0 > SLO + 1e-9)
    assert r1["d_real"] > 0.0               # 真实加载照常抽样支付


# ---------- FCFS 唤醒单次加载 ----------
def test_fcfs_wake_single_load():
    """唤醒路径：单次真实加载抽样。"""
    # 单 worker：t=0 请求 → 完成 → 空闲 ≥θ 休眠 → t=1000 唤醒（d0 << 1000 几乎必然）
    reqs = [mk_req(0, 0.0, "m0", 5.0), mk_req(1, 1000.0, "m1", 50.0)]
    eng, res = run_engine(FcfsSupplyScheduler(),
                          ReactiveSupply(idle_sleep_s=THETA), reqs, n_workers=1)
    r1 = eng.req_records[1]
    assert r1["wake"] is True and r1["reason"] == "wake"
    # 完成时刻 = 到达 + d_real + e_true（q=0、单次加载）
    assert r1["t_comp_true"] == pytest.approx(1000.0 + r1["d_real"] + 50.0, abs=1e-6)
    assert res.n_wake == 1
    assert res.n_switch == 1                # req0 初始加载计 1 次切换；唤醒加载不计
    bd = res.ledger.breakdown()
    # E_wake = α × Σd
    r0 = eng.req_records[0]
    assert bd["wake"] == pytest.approx(ALPHA * (r0["d_real"] + r1["d_real"]),
                                        abs=1e-9)


# ---------- PS 并发共享语义 ----------
def test_ps_concurrent_share_capacity():
    """两个并发请求共享容量：首完成 = min(rem)×n/cap（PS 同速推进）。"""
    w = Worker(0, cap=1.0)
    r0 = mk_req(0, 0.0, "m0", 4.0)
    r1 = mk_req(1, 0.0, "m1", 8.0)
    w.add(r0, 0.0, 0.0, 4.0, 10.0, 14.0, 0.0)
    w.add(r1, 0.0, 0.0, 8.0, 20.0, 28.0, 0.0)
    # 总工作量 12s、并发 2 → 各以 0.5 速率推进：rem=4 的请求 8s 完成
    assert w.next_completion(0.0) == pytest.approx(8.0)
    done = w.complete_due(8.0)
    assert len(done) == 1 and done[0].req.idx == 0
    assert w.q_real(8.0) == pytest.approx(4.0)   # rem=8 的还剩 4
    assert w.next_completion(8.0) == pytest.approx(12.0)  # 独占容量后 4s 收尾


# ---------- 可行集中完成时间最早 ----------
def test_feasible_min_comp_picks_earliest():
    """确定性场景：可行候选中选完成时间最早（T_comp 最小）者。"""
    from types import SimpleNamespace

    from esim.scheduler.base import SchedContext
    from esim.simulator.worker import Job

    w0, w1 = Worker(0), Worker(1)
    w0.loaded = w1.loaded = "m0"          # 同模型 → 检查 d=0，无随机
    r0 = mk_req(0, 0.0, "m0", 5.0)
    r1 = mk_req(1, 0.0, "m0", 5.0)
    w0.queue = [Job(r0, 30.0, 30.0, 0.0, 5.0)]   # w0 排队重（q=30）
    w1.queue = [Job(r1, 5.0, 5.0, 0.0, 5.0)]     # w1 排队轻（q=5）
    w0._q_real = w0._q_pred = 30.0
    w1._q_real = w1._q_pred = 5.0
    w0.last_t = w1.last_t = 0.0
    fake = SimpleNamespace(workers=[w0, w1],
                           rng=np.random.default_rng(0), LN2=np.log(2.0))
    ctx = SchedContext(now=0.0, slo=SLO, cap=CAP, lut=make_lut(),
                       delay_med_s=MED, engine=fake)
    req = mk_req(2, 0.0, "m0", 5.0)
    d = EnergyAwareScheduler().on_request(req, ctx)
    # 两候选均可行（40s/15s < 69s SLO）→ 选完成最早者 w1（t_comp = 5+e_lut < 30+e_lut）
    assert d.worker == 1 and d.wake is False and d.reason == "pack"


# ---------- 供给层：精确空闲超时休眠 ----------
def test_idle_timeout_sleep_after_theta():
    """worker 连续空闲 ≥ θ 后休眠（精确超时）；全部休眠时按需唤醒。"""
    reqs = [mk_req(0, 0.0, "m0", 5.0), mk_req(1, 1000.0, "m1", 5.0)]
    eng, res = run_engine(FcfsSupplyScheduler(),
                          ReactiveSupply(idle_sleep_s=THETA), reqs, n_workers=2)
    r0 = eng.req_records[0]
    # req0 完成后（t=d0+5）空闲计时起算 → t=d0+305 休眠（seed42：d0≈78.7 → 383.7 < 1000）
    assert r0["t_comp_true"] + THETA < 1000.0
    # w1 从仿真起点空转到 t=300 休眠（从未被使用）
    assert eng.workers[1].state == "sleep"
    # t=1000 两 worker 均休眠 → FcfsSupplyScheduler 唤醒 w0（any_sleep_id 最小 id）
    r1 = eng.req_records[1]
    assert r1["wake"] is True and r1["reason"] == "wake"
    assert eng.workers[0].active
    # 唤醒加载不计切换；req0 初始加载计 1 次
    assert res.n_switch == 1 and res.n_wake == 1
