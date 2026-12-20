# -*- coding: utf-8 -*-
"""M5 验收测试：对比 基线正确性（RR 轮转/MinComp 亲和/DVFS 频率/EWMA 负载驱动）。

验收门（计划  M5）：11 基线全部实现且可跑、同 seed 确定性、能耗守恒、
各基线行为与附录 文字一致。
"""
from __future__ import annotations

import numpy as np
import pytest

from esim.core.types import Request
from esim.predict.lut import Lut, LutEntry
from esim.scheduler.baselines.compare import (AffinityFcfsScheduler,
                                              BestFitScheduler,
                                              DvfsFcfsScheduler,
                                              DvfsFcfsSupplyScheduler,
                                              MinCompletionScheduler,
                                              RandomScheduler,
                                              RoundRobinScheduler)
from esim.scheduler.baselines.fcfs import FcfsScheduler, FcfsSupplyScheduler
from esim.scheduler.global_layer import EnergyAwareScheduler
from esim.scheduler.supply_layer import EwmaSupply, ReactiveSupply
from esim.simulator.engine import SimEngine
from esim.simulator.worker import Worker

ALPHA = 0.15
SLO = 69.0
CAP = 1.0
THETA = 300.0
MED = {"lora": 4.4, "pipeline": 8.5, "base": 22.7}


def make_lut() -> Lut:
    entries = {m: LutEntry(model_id=m, n=10, mean_s=e, std_s=1.0,
                           p90_s=e * 1.2, p95_s=e * 1.3)
               for m, e in [("m0", 10.0), ("m1", 20.0), ("m2", 30.0)]}
    return Lut(entries, fallback_s=25.0)


def mk_req(idx: int, t: float, model: str, e_true: float) -> Request:
    return Request(idx=idx, t=float(t), model_id=model,
                   request_type="txt2img", exec_true=float(e_true),
                   exec_pred=None, wake_kind="base")


def run_engine(scheduler, supply, reqs, seed=42, n_workers=4, tick=None,
               sleep_th=THETA):
    rng = np.random.default_rng(seed)
    eng = SimEngine(scheduler=scheduler, supply=supply, lut=make_lut(),
                    delay_med_s=MED, n_workers=n_workers, alpha=ALPHA,
                    slo=SLO, cap=CAP, sleep_threshold=sleep_th,
                    supply_tick_s=tick, rng=rng)
    res = eng.run(reqs)
    return eng, res


def std_reqs(n=60, step=3.0):
    return [mk_req(i, float(i * step), f"m{i % 3}", 5.0 + (i % 5))
            for i in range(n)]


# ---------- 确定性 ----------
@pytest.mark.parametrize("sched_cls", [
    RoundRobinScheduler, RandomScheduler, MinCompletionScheduler,
    BestFitScheduler, AffinityFcfsScheduler, DvfsFcfsScheduler,
    FcfsSupplyScheduler,
])
def test_baselines_deterministic(sched_cls):
    """同 seed 两次运行逐位一致（所有 M5 基线）。"""
    reqs = std_reqs()
    keys = ("worker", "d_real", "d_pred", "t_comp_dec", "t_comp_true")
    for _ in range(2):
        eng1, _ = run_engine(sched_cls(), ReactiveSupply(THETA), reqs)
        eng2, _ = run_engine(sched_cls(), ReactiveSupply(THETA), reqs)
        for r1, r2 in zip(eng1.req_records, eng2.req_records):
            for k in keys:
                assert r1[k] == r2[k], f"{sched_cls.name} {k}: {r1[k]} vs {r2[k]}"
    # 能耗守恒（引擎内建断言 + 显式复核）
    bd = eng1.req_records and run_engine(sched_cls(), ReactiveSupply(THETA),
                                         reqs)[1].ledger.breakdown()
    assert bd["total"] == pytest.approx(bd["exec"] + bd["idle"] + bd["wake"])


# ---------- RR 轮转 ----------
def test_rr_round_robin_order():
    """RR：请求按到达顺序循环放置（附录 轮询）。"""
    eng, _ = run_engine(RoundRobinScheduler(), None, std_reqs(n=8, step=10.0),
                        n_workers=4)
    workers = [r["worker"] for r in eng.req_records]
    assert workers == [0, 1, 2, 3, 0, 1, 2, 3]


# ---------- Random 确定性 ----------
def test_random_uses_engine_rng():
    """Random：走引擎 RNG（seed 确定），且放置不集中于单一 worker。"""
    eng, _ = run_engine(RandomScheduler(), None, std_reqs(n=100), n_workers=4)
    workers = [r["worker"] for r in eng.req_records]
    assert len(set(workers)) == 4          # 分散到全部 worker


# ---------- Min-Completion：真实负载最小 + 亲和 ----------
def test_mincomp_prefers_affinity_and_lightest():
    """Min-Completion：已加载同模型的轻负载 worker 优先。"""
    from types import SimpleNamespace

    from esim.scheduler.base import SchedContext
    from esim.simulator.worker import Job

    w0, w1 = Worker(0), Worker(1)
    w0.loaded = "m1"                        # w0 已加载 m1（亲和）
    w1.loaded = "m0"                        # w1 未加载 m1
    r0 = mk_req(0, 0.0, "m1", 5.0)
    r1 = mk_req(1, 0.0, "m0", 5.0)
    w0.queue = [Job(r0, 30.0, 30.0, 0.0, 5.0)]   # w0 排队重但已加载 m1
    w1.queue = [Job(r1, 5.0, 5.0, 0.0, 5.0)]     # w1 排队轻但需加载（d=22.7）
    w0._q_real = w0._q_pred = 30.0
    w1._q_real = w1._q_pred = 5.0
    w0.last_t = w1.last_t = 0.0
    fake = SimpleNamespace(workers=[w0, w1],
                           rng=np.random.default_rng(0), LN2=np.log(2.0))
    ctx = SchedContext(now=0.0, slo=SLO, cap=CAP, lut=make_lut(),
                       delay_med_s=MED, engine=fake)
    req = mk_req(2, 0.0, "m1", 5.0)
    d = MinCompletionScheduler().on_request(req, ctx)
    # w0: q+d = 30+0 = 30（亲和）；w1: q+d = 5+22.7 = 27.7 → w1 更小
    assert d.worker == 1
    d2 = BestFitScheduler().on_request(req, ctx)
    assert d2.worker == 1
    # 但亲和优先：若 w0 排队轻（q=5），亲和获胜
    w0._q_real = w0._q_pred = 5.0
    assert MinCompletionScheduler().on_request(req, ctx).worker == 0


# ---------- DVFS：频率生效 ----------
def test_dvfs_freq_scales_execution_and_energy():
    """DVFS：降频拉长执行（完成 = d + e/f）、动态能耗按 f² 计价。"""
    # 单 worker 串行，e=20、slo=69、q=0、d=0（同模型）→ budget=69 → f=20/69≈0.290 → f_min 0.9
    reqs = [mk_req(0, 0.0, "m0", 20.0), mk_req(1, 1000.0, "m0", 20.0)]
    eng, res = run_engine(DvfsFcfsScheduler(), None, reqs, n_workers=1)
    r0, r1 = eng.req_records
    assert r0["reason"].startswith("dvfs_f0.9")    # f_min 截断
    # 完成时刻 = d_real + e/f = d_real + 20/0.9 ≈ d_real + 22.222
    assert r0["t_comp_true"] == pytest.approx(r0["d_real"] + 20.0 / 0.9, abs=1e-6)
    assert r1["t_comp_true"] == pytest.approx(1000.0 + r1["d_real"] + 20.0 / 0.9,
                                              abs=1e-6)
    # 动态能耗 = (1−α)·e·f²（f=0.9 → ×0.81）；E_wake = α·Σd
    bd = res.ledger.breakdown()
    e_dyn = (1 - ALPHA) * (20.0 * 0.81 + 20.0 * 0.81)
    assert bd["exec"] == pytest.approx(e_dyn, abs=1e-9)
    assert bd["wake"] == pytest.approx(ALPHA * (r0["d_real"] + r1["d_real"]),
                                       abs=1e-9)


def test_dvfs_full_speed_when_no_slo_slack():
    """DVFS：排队挤占 SLO 预算时频率回升至全频（SLO 感知单调性）。"""
    reqs = [mk_req(i, float(i), "m2", 60.0) for i in range(4)]   # m2: e_lut=30
    eng, _ = run_engine(DvfsFcfsScheduler(), None, reqs, n_workers=1)
    freqs = [float(r["reason"].split("_f")[1]) for r in eng.req_records]
    # 排队增长 → 预算收紧 → 频率单调不减；首请求有裕量降频、队尾全频
    assert all(freqs[i] <= freqs[i + 1] for i in range(len(freqs) - 1))
    assert freqs[0] < 1.0 and freqs[-1] == 1.0


# ---------- EWMA 供给：负载驱动 ----------
def test_ewma_supply_tracks_load():
    """EWMA 预供给：负载低时活跃数下调（附录：k = ⌈L̂·margin⌉）。"""
    # 请求流 0~600s、θ=10s：空闲 10s 即休眠；EWMA 目标小 → 活跃数下调
    reqs = [mk_req(i, float(i * 5), f"m{i % 2}", 4.0) for i in range(120)]
    eng, res = run_engine(FcfsSupplyScheduler(),
                          EwmaSupply(beta=0.3, margin=1.2, tick_s=60.0,
                                     n_workers=4), reqs, n_workers=4,
                          tick=60.0, sleep_th=10.0)
    act = [a for t, a in res.active_history]
    assert max(act) == 4                    # 初始全活跃
    assert min(act) < 4                     # 供给下调发生过
    assert res.n_wake >= 1                  # 按需唤醒发生过


# ---------- FCFS+亲和：切换显著低于 FCFS ----------
def test_affinity_reduces_switches():
    """FCFS+亲和：同模型聚集 → 切换次数显著低于 FCFS。"""
    reqs = std_reqs(n=200, step=3.0)
    _, res_fcfs = run_engine(FcfsScheduler(), None, reqs)
    _, res_aff = run_engine(AffinityFcfsScheduler(), None, reqs)
    assert res_aff.n_switch < res_fcfs.n_switch


# ---------- Festina = Min-Completion ----------
def test_festina_equals_mincomp():
    """Festina式（全活跃复现口径）= Min-Completion。"""
    reqs = std_reqs()
    from esim.scheduler.baselines.compare import FestinaScheduler
    _, res_mc = run_engine(MinCompletionScheduler(), None, reqs)
    _, res_fe = run_engine(FestinaScheduler(), None, reqs)
    assert res_mc.energy == res_fe.energy
    assert res_mc.n_switch == res_fe.n_switch
