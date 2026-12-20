# -*- coding: utf-8 -*-
"""主实验：两级机制 vs FCFS 全活跃。

口径（独立实现）：
- 同请求流 26,793（exec>0，gmt_create 顺序）、LUT 全量画像预测、
  3 seeds均值±std——seed 只扰动加载延迟抽样
- FCFS 全活跃：负载最小放置、无休眠（切换加载照常支付 d 与 α·d）
- 两级机制：energy 调度+ 反应式供给
- 能耗单位 M（归一化，P_max=1）；账本口径：E_exec=(1−α)Σe、E_idle=α×通电
  非执行、E_wake=α·Σd

用法：python -m esim.experiments.main_experiment [--out outputs/runs/<ts>]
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
from esim.scheduler.baselines.fcfs import FcfsScheduler
from esim.scheduler.global_layer import EnergyAwareScheduler
from esim.scheduler.supply_layer import ReactiveSupply
from esim.simulator.engine import SimEngine
from esim.simulator.recorder import save_run

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_YAML = os.path.join(HERE, "..", "..", "config", "default.yaml")

#  ："主结果与消融报 3 seeds（42/7/2026）均值±std"；seed 只扰动加载延迟抽样
SEEDS = (42, 7, 2026)


def _summary(result, active) -> dict:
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


def _worker_time(engine) -> list:
    return [{"worker": w.wid, "busy_s": round(engine._busy_s[w.wid], 1),
             "idle_s": round(engine._idle_s[w.wid], 1),
             "sleep_s": round(engine._sleep_s[w.wid], 1),
             "n_loads": sum(1 for r in engine.req_records
                            if r.get("worker") == w.wid and r.get("d_real", 0) > 0)}
            for w in engine.workers]


def run_one(config: EsimConfig, requests, lut: Lut, delay_med_s: dict,
            *, scheduler, supply, seed: int, run_dir: str, name: str,
            results: dict) -> None:
    rng = np.random.default_rng(seed)
    engine = SimEngine(scheduler=scheduler, supply=supply, lut=lut,
                       delay_med_s=delay_med_s,
                       n_workers=config.system.n_workers,
                       alpha=config.system.effective_alpha(),
                       slo=config.system.slo, cap=config.system.cap,
                       sleep_threshold=config.supply.idle_sleep_s, rng=rng)
    res = engine.run(requests)
    act = active_stats(res.active_history)
    bd = energy_breakdown(res.ledger)
    summ = _summary(res, act)
    results.setdefault("seeds", {}).setdefault(name, {})[str(seed)] = {
        "summary": summ, "breakdown": {k: round(v, 4) for k, v in bd.items()}}
    if seed == SEEDS[0]:
        results[name] = results["seeds"][name][str(seed)]
    save_run(run_dir, name=f"{name}_s{seed}", config_dict=config.to_dict(),
             req_records=engine.req_records, active_history=res.active_history,
             ledger_breakdown={k: round(v, 4) for k, v in bd.items()},
             summary=summ, worker_time=_worker_time(engine))
    print(f"[{name}] energy={summ['energy_M']}M viol={summ['viol_dec_pct']}/{summ['viol_true_pct']}% "
          f"switch={summ['n_switch']} wake={summ['n_wake']} "
          f"active_mean={summ['active_mean']} (p50/p90/p99="
          f"{summ['active_p50']}/{summ['active_p90']}/{summ['active_p99']})")


def main() -> None:
    ap = argparse.ArgumentParser(description="主实验：两级机制 vs FCFS 全活跃")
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
    run_dir = args.out or os.path.join(HERE, "..", "..", "outputs", "runs", ts, "main")
    os.makedirs(run_dir, exist_ok=True)

    results: dict = {"meta": {"n_requests": len(requests),
                              "lut_entries": lut.n_entries,
                              "delay_med_s": {k: round(v, 2) for k, v in delay_med_s.items()},
                              "alpha": config.system.effective_alpha(),
                              "slo": config.system.slo,
                              "sleep_threshold": config.supply.idle_sleep_s,
                              "seed": seed}}

    for seed in SEEDS:
        # FCFS 全活跃（无供给）
        run_one(config, requests, lut, delay_med_s,
                scheduler=FcfsScheduler(), supply=None, seed=seed,
                run_dir=run_dir, name="fcfs", results=results)
        # 两级机制
        run_one(config, requests, lut, delay_med_s,
                scheduler=EnergyAwareScheduler(),
                supply=ReactiveSupply(idle_sleep_s=config.supply.idle_sleep_s),
                seed=seed, run_dir=run_dir, name="two_level", results=results)

    f, t = results["fcfs"]["summary"], results["two_level"]["summary"]
    table4 = {
        "fcfs": f, "two_level": t,
        "energy_saving_pct": round(100 * (1 - t["energy_M"] / f["energy_M"]), 1),
        "viol_dec_delta_pp": round(t["viol_dec_pct"] - f["viol_dec_pct"], 2),
        "viol_true_delta_pp": round(t["viol_true_pct"] - f["viol_true_pct"], 2),
        "switch_reduction_pct": round(100 * (1 - t["n_switch"] / f["n_switch"]), 1),
    }
    # 多 seed 汇总
    agg = {"fcfs": _agg(results["seeds"]["fcfs"]),
           "two_level": _agg(results["seeds"]["two_level"])}
    fm, tm = agg["fcfs"]["energy_M"]["mean"], agg["two_level"]["energy_M"]["mean"]
    table4["agg"] = agg
    table4["energy_saving_pct_mean"] = round(100 * (1 - tm / fm), 1)
    results["table4"] = table4
    with open(os.path.join(run_dir, "table4.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print("\n===== 主结果 主结果=====")
    fm_e, fm_s = agg["fcfs"]["energy_M"].values()
    tm_e, tm_s = agg["two_level"]["energy_M"].values()
    print(f"归一化能耗: FCFS {fm_e}±{fm_s}M -> 两级 {tm_e}±{tm_s}M "
          f"(节能 {table4['energy_saving_pct_mean']}%)")
    print(f"SLO违约(决策/真实): {f['viol_dec_pct']}/{f['viol_true_pct']}% -> "
          f"{t['viol_dec_pct']}/{t['viol_true_pct']}% (seed=42)")
    print(f"模型切换: {f['n_switch']} -> {t['n_switch']} "
          f"({table4['switch_reduction_pct']}%) | 唤醒: {t['n_wake']} (seed=42)")
    print(f"结果已保存: {run_dir}")


if __name__ == "__main__":
    main()
