# -*- coding: utf-8 -*-
"""附录 供给模拟：EWMA 预供给评估。

数据：pod 级遥测 143 pod × 1,369 分钟 → 分钟级 GPU 等效负载 L_t
（load_pod_duty：Σutil/100，均值 8.08、峰值 49.22）。

供给模型：每分钟活跃 worker 数 k_t 由预测模式决定：
- Perfect：k_t = ⌈L_{t+1}·margin⌉（先知下一分钟负载）
- Naïve：  k_t = ⌈L_t·margin⌉（当前负载即未来负载）
- EWMA：   L̂_{t+1} = β·L_t + (1−β)·L̂_t；k_t = ⌈L̂_{t+1}·margin⌉
上调立即生效；下调按 delay_sleep 延迟（持续低于目标 D 分钟才执行）。

能耗口径：E = Σ_t [k_t·α + min(L_t,k_t)·(1−α)]·60 + n_wake·d_wake·α
- 全活跃基准：k=143 恒通电（节能 = 1 − E/E_all）
- 唤醒能耗：每次新增活跃 worker 支付一次唤醒加载中位 d_wake（类型化 = 三类等权均值）

违约估算：P_viol = P_wait·e^{−μ(SLO−E[W_q])} + (1−P_wait)·e^{−μ·SLO}，
分钟级 λ_t = L_t/28.7、μ = 1/28.7、SLO = 69s，逐分钟取平均。

敏感性（全部相对基准：α=0.15, β=0.3, margin=1.2, wake=类型化, delay=10s）：
margin {1.0,1.2,1.5} / α {0.10,0.15,0.20} / wake {4.4,类型化,22.7} / β {0.1,0.3,0.5} /
delay_sleep {无,10s,30s} / 三模式 {Perfect,Naïve,EWMA}

用法：python -m esim.experiments.supply_sim [--out outputs/runs/<ts>/supply]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from config.schemas import EsimConfig
from esim.data.loader import load_pod_duty
from esim.queueing.mmk import violation_prob

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_YAML = os.path.join(HERE, "..", "..", "config", "default.yaml")

MU = 1.0 / 28.7          # 单 worker 服务率（附录：μ = 1/28.7）
SLO = 69.0               # SLO（p95 执行时间，主实验同口径）
N_POD = 143              # pod 数（全活跃基准规模）
WAKE_TYPED = (4.4 + 8.5 + 22.7) / 3.0   # 类型化唤醒中位（三类等权均值）
BASE = {"alpha": 0.15, "beta": 0.3, "margin": 1.2, "wake": "typed",
        "delay_sleep_s": 10.0, "mode": "ewma"}


def predict_targets(load: np.ndarray, mode: str, beta: float,
                    margin: float) -> np.ndarray:
    """预测负载 → 活跃目标 k_t（分钟级，长度 T）。"""
    T = len(load)
    k = np.empty(T, dtype=int)
    if mode == "perfect":
        # 先知下一分钟：L_{t+1}；最后一分钟无未来，用当前
        for t in range(T):
            L_future = load[t + 1] if t + 1 < T else load[t]
            k[t] = max(1, int(math.ceil(L_future * margin)))
    elif mode == "naive":
        for t in range(T):
            k[t] = max(1, int(math.ceil(load[t] * margin)))
    else:  # ewma
        est = float(load[0])          # L̂_1 = L_0（冷启动）
        for t in range(T):
            k[t] = max(1, int(math.ceil(est * margin)))
            est = beta * float(load[t]) + (1.0 - beta) * est
    return k


def apply_delay_sleep(k_target: np.ndarray, delay_sleep_s: float) -> np.ndarray:
    """延迟休眠：上调立即生效；下调需目标持续低于当前 D 分钟才执行。"""
    D = max(0, int(round(delay_sleep_s / 60.0)))
    if D <= 0:
        return k_target
    T = len(k_target)
    k_eff = np.empty(T, dtype=int)
    k_eff[0] = k_target[0]
    down_since = -1      # 下调候选起始分钟
    for t in range(1, T):
        if k_target[t] < k_eff[t - 1]:
            if down_since < 0:
                down_since = t
            if t - down_since >= D and k_target[t] <= k_target[down_since]:
                k_eff[t] = k_target[t]
                down_since = -1
            else:
                k_eff[t] = k_eff[t - 1]
        else:
            k_eff[t] = k_target[t]
            down_since = -1
    return k_eff


def simulate(load: np.ndarray, *, alpha: float, beta: float, margin: float,
             wake_s: float, delay_sleep_s: float, mode: str) -> dict:
    """运行一次供给模拟，返回节能/唤醒/违约估算。"""
    k_target = predict_targets(load, mode, beta, margin)
    k_eff = apply_delay_sleep(k_target, delay_sleep_s)

    # 能耗：分钟粒度（60s）
    e_active = np.sum(k_eff * alpha + np.minimum(load, k_eff) * (1.0 - alpha)) * 60.0
    n_wake = int(np.sum(np.maximum(0, np.diff(k_eff))))
    e_wake = n_wake * wake_s * alpha
    e_total = e_active + e_wake
    e_all = np.sum(N_POD * alpha + np.minimum(load, N_POD) * (1.0 - alpha)) * 60.0

    # 违约估算（Erlang-C，分钟级 λ_t = L_t/28.7）
    lmbda = load / 28.7
    viols = [violation_prob(l, MU, int(k), SLO) for l, k in zip(lmbda, k_eff)]
    viol_est = 100.0 * float(np.mean(viols))

    return {"save_pct": round(100.0 * (1.0 - e_total / e_all), 1),
            "n_wake": n_wake,
            "viol_est_pct": round(viol_est, 1),
            "mean_active": round(float(np.mean(k_eff)), 2),
            "e_active": round(float(e_active), 1),
            "e_wake": round(float(e_wake), 1),
            "e_all": round(float(e_all), 1),
            "wake_share_pct": round(100.0 * e_wake / e_total, 2)}


def main() -> None:
    ap = argparse.ArgumentParser(description="附录 EWMA 预供给模拟")
    ap.add_argument("--yaml", default=DEFAULT_YAML)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    config = EsimConfig.from_yaml(args.yaml)
    load = load_pod_duty(config.data.raw_dir).to_numpy()

    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = args.out or os.path.join(HERE, "..", "..", "outputs", "runs",
                                       ts, "supply")
    os.makedirs(run_dir, exist_ok=True)

    results: dict = {"meta": {"pod_n": N_POD, "minutes": int(len(load)),
                              "load_mean": round(float(load.mean()), 2),
                              "load_peak": round(float(load.max()), 2),
                              "base": BASE,
                              "mu": MU, "slo": SLO,
                              "wake_typed_s": round(WAKE_TYPED, 2),
                              "energy_formula": "Σ[k·α + min(L,k)·(1−α)]·60 + n_wake·d·α",
                              "note_delay": "分钟级 k_target 下调最小持续 60s：10s/30s 延迟取整 D=0，与无延迟等价",
                              "note_wake": "E_wake 按正文  公式（秒单位）计价：占比约 0.1%；附录 表格反推其唤醒能耗被放大 ~60 倍（量纲混用），见核验报告"}}

    def run(tag: str, **kw) -> dict:
        kw.setdefault("beta", BASE["beta"])
        kw.setdefault("margin", BASE["margin"])
        if kw.get("wake_s") is None:
            kw["wake_s"] = WAKE_TYPED
        kw.setdefault("delay_sleep_s", BASE["delay_sleep_s"])
        kw.setdefault("mode", BASE["mode"])
        kw.setdefault("alpha", BASE["alpha"])
        r = simulate(load, **kw)
        results[tag] = r
        print(f"[{tag}] save={r['save_pct']}% wake={r['n_wake']} "
              f"viol_est={r['viol_est_pct']}%")
        return r

    # ---- 五维敏感性 + 三模式 ----
    results["margin"] = {}
    for m in (1.0, 1.2, 1.5):
        results["margin"][str(m)] = run(f"margin_{m}", margin=m)
    results["alpha"] = {}
    for a in (0.10, 0.15, 0.20):
        results["alpha"][str(a)] = run(f"alpha_{a}", alpha=a)
    results["wake"] = {}
    for w_name, w_s in (("4.4s", 4.4), ("typed", None), ("22.7s", 22.7)):
        results["wake"][w_name] = run(f"wake_{w_name}", wake_s=w_s)
    results["beta"] = {}
    for b in (0.1, 0.3, 0.5):
        results["beta"][str(b)] = run(f"beta_{b}", beta=b)
    results["delay_sleep"] = {}
    for d_name, d_s in (("none", 0.0), ("10s", 10.0), ("30s", 30.0)):
        results["delay_sleep"][d_name] = run(f"delay_{d_name}", delay_sleep_s=d_s)
    results["modes"] = {}
    for mode in ("Perfect", "Naive", "EWMA"):
        results["modes"][mode] = run(f"mode_{mode}", mode=mode.lower())

    with open(os.path.join(run_dir, "appendix_b.json"), "w",
              encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print(f"\n===== 附录 供给模拟已保存: {run_dir}/appendix_b.json =====")


if __name__ == "__main__":
    main()
