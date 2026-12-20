# -*- coding: utf-8 -*-
"""敏感性 七维敏感性分析。

基准：两级机制（energy 调度 + 反应式供给 θ=300s）= 1.51M / 8.23% / 7.22%。
七维（每维独立扰动，其余保持基准）：
1. gpu_alpha：α ∈ {0.100, 0.121, 0.129, 0.150, 0.200}
2. wake_cost：唤醒中位 ∈ {4.4s, 类型化, 22.7s}（全类型替换，附录）
3. pred_noise：LUT 预测相对高斯噪声 σ ∈ {0, 0.1, 0.3}（附录：噪声促保守放置）
4. load：负载强度 × {0.5, 1, 2}
5. sleep_th：休眠阈值 {60, 300, 900}s（能耗/违约权衡旋钮）
6. slo：{40, 60, 69, 80}s
7. N：集群规模 {16, 32, 64}（弹性供给自适应）

噪声口径：e_noisy = e_lut · (1 + σ·ε)，ε~N(0,1) 独立 RNG（seed=42），
截断下限 0.5s；噪声只进调度决策预测（e_lut/决策口径），真实执行不变。

用法：python -m esim.experiments.sensitivity [--out outputs/runs/<ts>/sensitivity] [--dims load,slo]
（--dims 逗号分隔维度过滤，默认全部）
"""
from __future__ import annotations

import argparse
import dataclasses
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
from esim.scheduler.global_layer import EnergyAwareScheduler
from esim.scheduler.supply_layer import ReactiveSupply
from esim.simulator.engine import SimEngine

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_YAML = os.path.join(HERE, "..", "..", "config", "default.yaml")

# 七维扰动参数（名称 → 取值列表；None 表示保持基准）
DIMS = {
    "gpu_alpha": [0.100, 0.121, 0.129, 0.150, 0.200],
    "wake_cost": [4.4, "typed", 22.7],
    "pred_noise": [0.0, 0.1, 0.3],
    "load": [0.5, 1.0, 2.0],
    "sleep_th": [60.0, 300.0, 900.0],
    "slo": [40.0, 60.0, 69.0, 80.0],
    "N": [16, 32, 64],
}
BASE = {"gpu_alpha": 0.150, "wake_cost": "typed", "pred_noise": 0.0,
        "load": 1.0, "sleep_th": 300.0, "slo": 69.0, "N": 32}


def build_lut_noisy(lut: Lut, sigma: float, seed: int = 42) -> Lut:
    """噪声 LUT：e_noisy = e_mean·(1 + σ·ε)，ε~N(0,1)（σ 为相对噪声）。

    只替换查询值 mean_s（调度决策/决策违约口径用）；真实执行不受影响。
    """
    rng = np.random.default_rng(seed)
    noisy = {}
    for m, e in lut.entries().items():
        eps = float(rng.normal(0.0, 1.0))
        noisy[m] = dataclasses.replace(e, mean_s=max(0.5, e.mean_s * (1.0 + sigma * eps)))
    return Lut(noisy, fallback_s=lut.fallback_s)


def scale_load(requests, v: float):
    """负载强度缩放（固定窗口 T_max）：

    - 0.5×：请求数减半（每 2 条取 1 条，保持时序与突发形状），窗口不变
    - 2.0×：请求数翻倍（原流 t/2 压缩 + t/2+T/2 平移副本），窗口不变
    返回前重编号 idx（引擎 req_records 按下标索引，必须连续）
    """
    reqs = sorted(requests, key=lambda r: r.t)
    if v == 0.5:
        out = reqs[::2]
    elif v == 2.0:
        T = reqs[-1].t
        half = [dataclasses.replace(r, t=r.t / 2.0) for r in reqs]
        dup = [dataclasses.replace(r, t=r.t / 2.0 + T / 2.0) for r in reqs]
        out = sorted(half + dup, key=lambda r: r.t)
    else:
        out = reqs
    return [dataclasses.replace(r, idx=i) for i, r in enumerate(out)]


def run_one(requests, lut: Lut, delay_med_s: dict, *, alpha: float,
            slo: float, theta: float, n_workers: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    engine = SimEngine(scheduler=EnergyAwareScheduler(),
                       supply=ReactiveSupply(idle_sleep_s=theta),
                       lut=lut, delay_med_s=delay_med_s,
                       n_workers=n_workers, alpha=alpha, slo=slo,
                       sleep_threshold=theta, rng=rng)
    res = engine.run(requests)
    act = active_stats(res.active_history)
    return {
        "energy_M": round(res.energy / 1e6, 2),
        "viol_dec_pct": round(res.viol_dec_pct, 2),
        "viol_true_pct": round(res.viol_true_pct, 2),
        "n_wake": res.n_wake,
        "n_switch": res.n_switch,
        "active_mean": round(act["mean"], 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="敏感性 七维敏感性")
    ap.add_argument("--yaml", default=DEFAULT_YAML)
    ap.add_argument("--out", default="")
    ap.add_argument("--dims", default="", help="逗号分隔维度过滤，默认全部")
    args = ap.parse_args()

    config = EsimConfig.from_yaml(args.yaml)
    df = derive_model_ids(load_request_table(config.data.raw_dir),
                          top_k=config.predict.top_k_models)
    lut = build_lut(df, fallback_s=config.predict.lut_fallback_mean_s)
    base_requests = build_requests(
        df, predict={m: e.mean_s for m, e in lut.entries().items()})
    delay_typed = load_latency_medians(config.data.raw_dir)
    seed = config.system.seed

    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = args.out or os.path.join(HERE, "..", "..", "outputs", "runs",
                                       ts, "sensitivity")
    os.makedirs(run_dir, exist_ok=True)

    results: dict = {"meta": {"n_requests": len(base_requests),
                              "lut_entries": lut.n_entries,
                              "base": BASE,
                              "seed": seed,
                              "noise_seed": 42}}
    results["dims"] = {}

    for dim, values in DIMS.items():
        if args.dims and dim not in args.dims.split(","):
            continue
        results["dims"][dim] = {"values": {}}
        for v in values:
            # ---- 组装本维配置（其余保持基准） ----
            alpha = BASE["gpu_alpha"] if dim != "gpu_alpha" else v
            slo = BASE["slo"] if dim != "slo" else float(v)
            theta = BASE["sleep_th"] if dim != "sleep_th" else float(v)
            n_workers = BASE["N"] if dim != "N" else int(v)
            if dim == "wake_cost" and v != "typed":
                delay_med = {k: float(v) for k in delay_typed}
            else:
                delay_med = delay_typed
            # 请求流（负载缩放 / 噪声预测）
            if dim == "load":
                requests = scale_load(base_requests, v)
            else:
                requests = base_requests
            if dim == "pred_noise":
                lut_run = build_lut_noisy(lut, v)
                requests = base_requests
            else:
                lut_run = lut

            summ = run_one(requests, lut_run, delay_med, alpha=alpha, slo=slo,
                           theta=theta, n_workers=n_workers, seed=seed)
            results["dims"][dim]["values"][str(v)] = summ
            print(f"[{dim}={v}] energy={summ['energy_M']}M "
                  f"viol={summ['viol_dec_pct']}/{summ['viol_true_pct']}% "
                  f"wake={summ['n_wake']} switch={summ['n_switch']}")

    with open(os.path.join(run_dir, "table7.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print(f"\n===== 敏感性 七维敏感性已保存: {run_dir}/table7.json =====")


if __name__ == "__main__":
    main()
