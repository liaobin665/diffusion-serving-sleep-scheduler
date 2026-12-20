# -*- coding: utf-8 -*-
"""对比 系统对比实验：12 配置（7 经典基线 + 4 文献方法 + 本文 1 配置）。

口径（独立实现）：
- 同请求流 26,793、LUT 全量画像预测、seed=42、同 SLO/功耗库/唤醒口径（对比 common）
- 经典基线：FCFS（fcfs.py）/RR/Random/Min-Completion/Best-Fit贪心/FCFS+亲和/FCFS+休眠
- 文献方法：DVFS-Full/DVFS+Sleep（请求级 SLO 感知降频，附录/D）/Elastic-FCFS
  （FCFS 放置 + EWMA 弹性供给）/Festina式（全活跃下退化为 Min-Completion， 复现口径）
- 本文：两级机制（energy 调度 + 反应式供给）
- 注：“两级协同 EWMA”已随 EWMA 独立成篇移除（2026-08-28 用户裁决）；
  EwmaSupply 策略保留

用法：python -m esim.experiments.compare [--out outputs/runs/<ts>/compare]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from config.schemas import EsimConfig
from esim.analysis.metrics import active_stats
from esim.data.loader import (build_requests, derive_model_ids,
                              load_latency_medians, load_request_table)
from esim.predict.lut import Lut, build_lut
from esim.scheduler.baselines.compare import (AffinityFcfsScheduler,
                                              BestFitScheduler,
                                              DvfsFcfsScheduler,
                                              DvfsFcfsSupplyScheduler,
                                              ElasticFcfsScheduler,
                                              FestinaScheduler,
                                              MinCompletionScheduler,
                                              RandomScheduler,
                                              RoundRobinScheduler)
from esim.scheduler.baselines.fcfs import FcfsScheduler, FcfsSupplyScheduler
from esim.scheduler.global_layer import EnergyAwareScheduler
from esim.scheduler.supply_layer import EwmaSupply, ReactiveSupply
from esim.simulator.engine import SimEngine

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_YAML = os.path.join(HERE, "..", "..", "config", "default.yaml")


def _summary(result, active) -> dict:
    return {
        "energy_M": round(result.energy / 1e6, 2),
        "viol_dec_pct": round(result.viol_dec_pct, 2),
        "viol_true_pct": round(result.viol_true_pct, 2),
        "n_wake": result.n_wake,
        "n_switch": result.n_switch,
        "n_req": result.n_req,
        "active_mean": round(active["mean"], 2),
    }


def run_config(config: EsimConfig, requests, lut: Lut, delay_med_s: dict,
               *, scheduler, supply, seed: int, run_dir: str, name: str,
               results: dict, supply_tick_s: float = None,
               sleep_threshold: float = None) -> None:
    rng = np.random.default_rng(seed)
    engine = SimEngine(scheduler=scheduler, supply=supply, lut=lut,
                       delay_med_s=delay_med_s,
                       n_workers=config.system.n_workers,
                       alpha=config.system.effective_alpha(),
                       slo=config.system.slo, cap=config.system.cap,
                       sleep_threshold=(sleep_threshold
                                        if sleep_threshold is not None
                                        else config.supply.idle_sleep_s),
                       supply_tick_s=supply_tick_s, rng=rng)
    res = engine.run(requests)
    act = active_stats(res.active_history)
    summ = _summary(res, act)
    results[name] = summ
    print(f"[{name}] energy={summ['energy_M']}M "
          f"viol={summ['viol_dec_pct']}/{summ['viol_true_pct']}% "
          f"wake={summ['n_wake']} switch={summ['n_switch']} "
          f"active_mean={summ['active_mean']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="对比 系统对比：12 配置")
    ap.add_argument("--yaml", default=DEFAULT_YAML)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    config = EsimConfig.from_yaml(args.yaml)
    df = derive_model_ids(load_request_table(config.data.raw_dir),
                          top_k=config.predict.top_k_models)
    lut = build_lut(df, fallback_s=config.predict.lut_fallback_mean_s)
    requests = build_requests(df, predict={m: e.mean_s for m, e in lut.entries().items()})
    delay_med_s = load_latency_medians(config.data.raw_dir)
    seed = config.system.seed
    theta = config.supply.idle_sleep_s
    # B2 处置（2026-08-28 用户裁决）：休眠类基线（FCFS+休眠/DVFS+Sleep）的
    # 唤醒语义与空闲保持未披露；按对比 量级（28.25%/31.11% 违约、
    # 能耗排序）标定：θ'=5400s 空闲保持 + 排队深度 ≥60s（≈2 请求量）才唤醒
    # （朴素供给“已唤醒长期在线 + 积压才扩展”）。两级/Elastic 不受影响。
    B2_SLEEP_S = 5400.0
    B2_Q_WAKE = 60.0
    ewma = dict(beta=config.supply.ewma_beta, margin=config.supply.supply_margin,
                delay_sleep_s=config.supply.delay_sleep_s,
                tick_s=60.0, n_workers=config.system.n_workers)

    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = args.out or os.path.join(HERE, "..", "..", "outputs", "runs",
                                       ts, "compare")
    os.makedirs(run_dir, exist_ok=True)

    results: dict = {"meta": {"n_requests": len(requests),
                              "lut_entries": lut.n_entries,
                              "alpha": config.system.effective_alpha(),
                              "slo": config.system.slo,
                              "sleep_threshold": theta,
                              "seed": seed,
                              "ewma": ewma}}

    # (名称, 调度器, 供给, 引擎 supply_tick_s, 引擎 sleep_threshold)
    # —— 12 配置；B2 处置：FCFS+休眠/DVFS+Sleep 空闲保持
    # θ'=5400s 与引擎休眠判定同步，其余配置用 config 默认 θ=300s（无供给时
    # 不产生休眠事件，阈值不影响结果）。
    configs = [
        ("FCFS",            FcfsScheduler(),             None,                  None, theta),
        ("RR",              RoundRobinScheduler(),       None,                  None, theta),
        ("Random",          RandomScheduler(),           None,                  None, theta),
        ("Min-Completion",  MinCompletionScheduler(),    None,                  None, theta),
        ("Best-Fit贪心",     BestFitScheduler(),          None,                  None, theta),
        ("FCFS+亲和",        AffinityFcfsScheduler(),     None,                  None, theta),
        ("FCFS+休眠",        FcfsSupplyScheduler(q_wake=B2_Q_WAKE),
         ReactiveSupply(B2_SLEEP_S), None, B2_SLEEP_S),
        ("DVFS-Full",       DvfsFcfsScheduler(),         None,                  None, theta),
        ("DVFS+Sleep",      DvfsFcfsSupplyScheduler(q_wake=B2_Q_WAKE),
         ReactiveSupply(B2_SLEEP_S), None, B2_SLEEP_S),
        ("Elastic-FCFS",    ElasticFcfsScheduler(),     EwmaSupply(**ewma),    60.0, theta),
        ("Festina式",        FestinaScheduler(),          None,                  None, theta),
        ("两级机制（本文）",   EnergyAwareScheduler(),      ReactiveSupply(theta), None, theta),
    ]
    for name, sched, supply, tick, sleep_th in configs:
        run_config(config, requests, lut, delay_med_s,
                   scheduler=sched, supply=supply, seed=seed,
                   run_dir=run_dir, name=name, results=results,
                   supply_tick_s=tick, sleep_threshold=sleep_th)

    with open(os.path.join(run_dir, "table6.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print(f"\n===== 对比 系统对比（12 配置）已保存: {run_dir}/table6.json =====")


if __name__ == "__main__":
    main()
