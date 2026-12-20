# -*- coding: utf-8 -*-
"""消融 消融实验：两级机制贡献分解。

四配置同请求流（26,793），3 seeds均值±std：
- fcfs 全活跃        ：基线（FCFS 放置，无供给）
- 供给单独（supply_only）：FCFS+休眠（FcfsSupplyScheduler + 反应式供给，无调度层 SLO 守护）
- 调度单独（sched_only） ：EnergyAware 调度 + 全活跃（无供给，不省电但守 SLO）
- 两级联合（two_level）  ：EnergyAware 调度 + 反应式供给（主实验口径）

协同增益 = 联合节能 − 供给单独节能 − 调度单独节能。

用法：python -m esim.experiments.ablation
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
from esim.analysis.metrics import active_stats, energy_breakdown
from esim.data.loader import (build_requests, derive_model_ids,
                              load_latency_medians, load_request_table)
from esim.predict.lut import Lut, build_lut
from esim.scheduler.baselines.fcfs import FcfsScheduler, FcfsSupplyScheduler
from esim.scheduler.global_layer import EnergyAwareScheduler
from esim.scheduler.supply_layer import ReactiveSupply
from esim.simulator.engine import SimEngine
from esim.simulator.recorder import save_run

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_YAML = os.path.join(HERE, "..", "..", "config", "default.yaml")

#  ："主结果与消融报 3 seeds（42/7/2026）均值±std"；seed 只扰动加载延迟抽样
SEEDS = (42, 7, 2026)


def _summary(result, active, req_records) -> dict:
    # 请求时刻活跃数均值
    n_act = [r.get("n_active", 0) for r in req_records if r.get("n_active") is not None]
    return {
        "energy_M": round(result.energy / 1e6, 2),
        "viol_dec_pct": round(result.viol_dec_pct, 2),
        "viol_true_pct": round(result.viol_true_pct, 2),
        "n_switch": result.n_switch,
        "n_wake": result.n_wake,
        "n_req": result.n_req,
        "total_d_load_s": round(result.total_d_load, 1),
        "total_exec_s": round(result.total_exec, 1),
        "active_mean": round(active["mean"], 2),
        "active_p50": int(active["p50"]),
        "active_p90": int(active["p90"]),
        "active_p99": int(active["p99"]),
        "active_mean_at_req": round(float(np.mean(n_act)), 2) if n_act else None,
    }


def _agg(per_seed: dict) -> dict:
    """多 seed 汇总：核心指标均值±std。"""
    keys = ("energy_M", "viol_dec_pct", "viol_true_pct",
            "n_switch", "n_wake", "active_mean")
    out = {}
    for k in keys:
        vals = [s["summary"][k] for s in per_seed.values()]
        out[k] = {"mean": round(float(np.mean(vals)), 2),
                  "std": round(float(np.std(vals)), 2)}
    return out


def run_one(config: EsimConfig, requests, lut: Lut, delay_med_s: dict,
            *, scheduler, supply, seed: int, run_dir: str, name: str,
            results: dict, sleep_threshold: float = None) -> None:
    rng = np.random.default_rng(seed)
    engine = SimEngine(scheduler=scheduler, supply=supply, lut=lut,
                       delay_med_s=delay_med_s,
                       n_workers=config.system.n_workers,
                       alpha=config.system.effective_alpha(),
                       slo=config.system.slo, cap=config.system.cap,
                       sleep_threshold=(sleep_threshold
                                        if sleep_threshold is not None
                                        else config.supply.idle_sleep_s), rng=rng)
    res = engine.run(requests)
    act = active_stats(res.active_history)
    bd = energy_breakdown(res.ledger)
    summ = _summary(res, act, engine.req_records)
    results.setdefault("seeds", {}).setdefault(name, {})[str(seed)] = {
        "summary": summ, "breakdown": {k: round(v, 4) for k, v in bd.items()}}
    if seed == SEEDS[0]:
        results[name] = results["seeds"][name][str(seed)]
    save_run(run_dir, name=f"{name}_s{seed}", config_dict=config.to_dict(),
             req_records=engine.req_records, active_history=res.active_history,
             ledger_breakdown={k: round(v, 4) for k, v in bd.items()},
             summary=summ, worker_time=[])
    print(f"[{name}] energy={summ['energy_M']}M "
          f"viol={summ['viol_dec_pct']}/{summ['viol_true_pct']}% "
          f"switch={summ['n_switch']} wake={summ['n_wake']} "
          f"active={summ['active_mean']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="消融 消融：两级机制贡献分解")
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

    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = args.out or os.path.join(HERE, "..", "..", "outputs", "runs", ts, "ablation")
    os.makedirs(run_dir, exist_ok=True)
    results: dict = {"meta": {"n_requests": len(requests), "seed": seed,
                              "alpha": config.system.effective_alpha(),
                              "slo": config.system.slo,
                              "sleep_threshold": config.supply.idle_sleep_s}}

    # B2 处置（2026-08-28 用户裁决）：供给单独（FCFS+休眠）的唤醒语义与
    # 空闲保持未披露，按消融 量级（28.12% 违约）标定——与对比
    # FCFS+休眠 同参数（θ'=5400s + 排队 ≥60s 才唤醒），见 compare.py 注释。
    B2_SLEEP_S = 5400.0
    B2_Q_WAKE = 60.0
    theta = config.supply.idle_sleep_s

    for seed in SEEDS:
        run_one(config, requests, lut, delay_med_s, scheduler=FcfsScheduler(),
                supply=None, seed=seed, run_dir=run_dir, name="fcfs", results=results)
        run_one(config, requests, lut, delay_med_s,
                scheduler=FcfsSupplyScheduler(q_wake=B2_Q_WAKE),
                supply=ReactiveSupply(idle_sleep_s=B2_SLEEP_S),
                seed=seed, run_dir=run_dir, name="supply_only", results=results,
                sleep_threshold=B2_SLEEP_S)
        #   文字算法：LUT→SLO 检查→Q_w 最大打包→fallback（中位预测，精确休眠）
        run_one(config, requests, lut, delay_med_s,
                scheduler=EnergyAwareScheduler(), supply=None,
                seed=seed, run_dir=run_dir, name="sched_only", results=results)
        run_one(config, requests, lut, delay_med_s,
                scheduler=EnergyAwareScheduler(),
                supply=ReactiveSupply(idle_sleep_s=theta),
                seed=seed, run_dir=run_dir, name="two_level", results=results,
                sleep_threshold=theta)

    base = results["fcfs"]["summary"]["energy_M"]
    saves = {"fcfs": 0.0}
    for k in ("supply_only", "sched_only", "two_level"):
        saves[k] = round(100 * (1 - results[k]["summary"]["energy_M"] / base), 1)
    table5 = {
        "fcfs": results["fcfs"]["summary"],
        "supply_only": results["supply_only"]["summary"],
        "sched_only": results["sched_only"]["summary"],
        "two_level": results["two_level"]["summary"],
        "save_pct": {"fcfs": 0.0, "supply_only": saves["supply_only"],
                     "sched_only": saves["sched_only"], "two_level": saves["two_level"]},
        "synergy_gain_pp": round(saves["two_level"] - saves["supply_only"]
                                 - saves["sched_only"], 1),
    }
    # 多 seed 汇总
    agg = {k: _agg(results["seeds"][k]) for k in ("fcfs", "supply_only",
                                                  "sched_only", "two_level")}
    table5["agg"] = agg
    results["table5"] = table5
    with open(os.path.join(run_dir, "table5.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)

    print("\n===== 消融 消融（新系统，3 seeds 均值±std）=====")
    for k in ("fcfs", "supply_only", "sched_only", "two_level"):
        s = results[k]["summary"]
        e = agg[k]["energy_M"]
        print(f"[{k:12s}] {e['mean']:6.2f}±{e['std']:.2f}M ({saves[k]:+6.1f}%) "
              f"viol {s['viol_dec_pct']:6.2f}/{s['viol_true_pct']:6.2f}% "
              f"switch {s['n_switch']:6d} wake {s['n_wake']:5d} (seed=42)")
    print(f"协同增益: {table5['synergy_gain_pp']:+.1f}pp "
          f"(联合 {saves['two_level']} - 供给 {saves['supply_only']} - 调度 {saves['sched_only']})")
    print(f"结果已保存: {run_dir}")


if __name__ == "__main__":
    main()
