# -*- coding: utf-8 -*-
"""Generate the seven English-labelled figures from raw traces and derived data."""
import collections
import csv
import datetime as dt
import io
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figure_style import (C_ACCENT, C_BASE, C_DARK, C_DEC, C_EXEC, C_IDLE, C_LINE,
                        C_MAIN, C_TRUE, FSIZE, GPU_COLORS, RAW, panel, save)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data", "derived")

TDP_W = 400.0
ALPHA = 0.15
BIN = 600.0


def rd(fn):
    with io.open(os.path.join(RAW, fn), encoding="utf-8", errors="replace") as f:
        return list(csv.DictReader(f))


def lj(fn):
    return json.load(io.open(os.path.join(DATA, fn), encoding="utf-8"))


# ============================================================ Fig. 1
def fig1():
    rows = rd("lora_request_trace.csv")
    recs = []
    for r in rows:
        try:
            e = float(r["exec_time_seconds"])
            t = dt.datetime.strptime(r["gmt_create"], "%Y-%m-%d %H:%M:%S")
        except (TypeError, ValueError):
            continue
        if e > 0:
            recs.append((t, e))
    t0 = min(t for t, _ in recs)
    # (a) day x hour request-count heatmap
    H = np.zeros((24, 24))
    for t, _ in recs:
        d = (t - t0).days
        if 0 <= d < 24:
            H[t.hour, d] += 1
    # (b) daily request count and execution energy
    day_n = collections.Counter()
    day_e = collections.Counter()
    for t, e in recs:
        d = (t - t0).days
        day_n[d] += 1
        day_e[d] += e
    days = sorted(day_n)
    # (c)(d) pod side
    snap = collections.defaultdict(list)
    snaps = collections.defaultdict(dict)          # ip -> {t: u}
    for r in rd("pod_gpu_duty_cycle_anon.csv"):
        try:
            t = float(r["timestamp_anon"])
            uv = float(r["value"]) / 100.0
        except (TypeError, ValueError):
            continue
        snap[t].append(uv)
        snaps[r["container_ip"]][t] = uv
    ks = sorted(snap)
    tstart = ks[0]
    # utilization matrix (pod x 5-min window), pods sorted by mean utilization
    wbin = 300.0
    nw = int((ks[-1] - tstart) // wbin) + 1
    ips = sorted(snaps, key=lambda ip: -np.mean(list(snaps[ip].values())))
    mat = np.full((len(ips), nw), np.nan)
    for row, ip in enumerate(ips):
        for t, uv in snaps[ip].items():
            w = int((t - tstart) // wbin)
            if 0 <= w < nw:
                mat[row, w] = uv
    pa = np.array([sum(snap[k]) * TDP_W for k in ks]) / 1000.0
    pb = np.array([sum(ALPHA + (1 - ALPHA) * u for u in snap[k]) * TDP_W
                   for k in ks]) / 1000.0
    hours = np.array([(k - tstart) / 3600.0 for k in ks])

    fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.4))
    ax = axs[0][0]
    im = ax.imshow(H, aspect="auto", origin="lower", cmap="YlGnBu",
                   interpolation="nearest")
    ax.set_xlabel("Day index (since 2024-11-15)")
    ax.set_ylabel("Hour (UTC)")
    ax.set_title("Request arrivals over 23 days")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("Requests/h", fontsize=FSIZE["tick"])
    cb.ax.tick_params(labelsize=FSIZE["tick"] - 1)
    panel(ax, "a")

    ax = axs[0][1]
    ax.bar([d for d in days], [day_n[d] for d in days], color=C_MAIN, width=0.7,
           label="Requests")
    ax.set_xlabel("Day index")
    ax.set_ylabel("Requests", color=C_MAIN)
    ax2 = ax.twinx()
    ax2.plot([d for d in days], [day_e[d] * TDP_W / 3.6e6 for d in days],
             color=C_EXEC, marker="o", ms=2.5, lw=1.2, label="Execution energy")
    ax2.set_ylabel("Execution energy (kWh)", color=C_EXEC)
    ax2.grid(False)
    ax.set_title("Daily requests and execution energy")
    panel(ax, "b")

    ax = axs[1][0]
    im = ax.imshow(mat, aspect="auto", origin="lower", cmap="YlGnBu",
                   vmin=0, vmax=1, interpolation="nearest",
                   extent=[0, nw * wbin / 3600.0, 0, len(ips)])
    ax.set_xlabel("Time (hours from window start)")
    ax.set_ylabel("GPU pods sorted by mean utilization")
    ax.set_title("Pod utilization (5-min bins)")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("Utilization", fontsize=FSIZE["tick"])
    cb.ax.tick_params(labelsize=FSIZE["tick"] - 1)
    panel(ax, "c")

    ax = axs[1][1]
    ax.plot(hours, pb, color=C_MAIN, lw=1.0, label="Cluster $P_B$")
    ax.plot(hours, pa, color=C_BASE, lw=1.0, ls="--", label="Compute $P_A$")
    ax.axhline(np.nanmin(pb), color=C_ACCENT, lw=0.8, ls=":")
    ax.annotate("Standby floor %.1f kW" % np.nanmin(pb), xy=(0.5, np.nanmin(pb)),
                xycoords=("axes fraction", "data"), xytext=(0.5, 0.10),
                textcoords=("axes fraction", "axes fraction"),
                fontsize=FSIZE["ann"] - 1, color=C_ACCENT, ha="center",
                arrowprops=dict(arrowstyle="->", color=C_ACCENT, lw=0.7))
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Power (kW)")
    ax.set_title("Single-day cluster power\n(two definitions)")
    ax.legend(loc="upper right", ncol=1, fontsize=FSIZE["legend"] - 0.8, framealpha=0.92)
    panel(ax, "d")
    fig.tight_layout()
    save(fig, "load_power.png")


# ============================================================ Fig. 2
def fig2():
    recs = []
    for r in rd("lora_request_trace.csv"):
        try:
            e = float(r["exec_time_seconds"])
        except (TypeError, ValueError):
            continue
        if e > 0:
            recs.append(r)
    ex = np.array([float(r["exec_time_seconds"]) for r in recs])
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.4))

    ax = axs[0][0]
    s = np.sort(ex)[::-1]
    cum = np.cumsum(s) / s.sum()
    x = np.arange(1, len(s) + 1) / len(s)
    ax.plot(x * 100, cum * 100, color=C_MAIN, lw=1.6)
    ax.plot([0, 100], [0, 100], color=C_LINE, lw=0.8, ls="--", label="Uniform distribution")
    ax.axvline(20, color=C_ACCENT, lw=0.9, ls=":")
    ax.annotate("Top 20%% of requests\naccount for 42.1%% of energy" % (),
                xy=(20, cum[int(0.2 * len(s))] * 100),
                xytext=(34, 30), fontsize=FSIZE["ann"], color=C_ACCENT,
                arrowprops=dict(arrowstyle="->", color=C_ACCENT, lw=0.7))
    ax.set_xlabel("Cumulative request share (%)")
    ax.set_ylabel("Cumulative energy share (%)")
    ax.set_title("Energy concentration (Lorenz curve)")
    ax.legend(loc="lower right")
    panel(ax, "a")

    ax = axs[0][1]
    tot = ex.sum()
    groups = [("Light\n(≤33 s)", ex[ex <= 33]),
              ("Heavy\n(33-53 s)", ex[(ex > 33) & (ex <= 53)]),
              ("Very slow\n(>53 s)", ex[ex > 53])]
    lbl = [g[0] for g in groups]
    cnt = [100.0 * len(g[1]) / len(ex) for g in groups]
    eng = [100.0 * g[1].sum() / tot for g in groups]
    xx = np.arange(3)
    ax.bar(xx - 0.2, cnt, 0.4, color=C_BASE, label="Count share")
    ax.bar(xx + 0.2, eng, 0.4, color=C_EXEC, label="Energy share")
    for i, (c, e) in enumerate(zip(cnt, eng)):
        ax.text(i - 0.2, c + 1, "%.1f" % c, ha="center", fontsize=FSIZE["ann"] - 1.5)
        ax.text(i + 0.2, e + 1, "%.1f" % e, ha="center", fontsize=FSIZE["ann"] - 1.5)
    ax.set_xticks(xx)
    ax.set_xticklabels(lbl)
    ax.set_ylabel("Share (%)")
    ax.set_title("Classes: count vs. energy")
    ax.legend()
    panel(ax, "b")

    ax = axs[1][0]
    me = collections.Counter()
    mn = collections.Counter()
    for r in recs:
        m = r["checkpoint_model_version_id"]
        me[m] += float(r["exec_time_seconds"])
        mn[m] += 1
    top = mn.most_common(5)
    lab = [m for m, _ in top] + ["Other\n(%d)" % (len(mn) - 5)]
    val = [100.0 * me[m] / tot for m, _ in top] + [100.0 * sum(me[m] for m in mn) / tot
                                                  - sum(100.0 * me[m] / tot for m, _ in top)]
    ax.bar(range(len(val)), val, color=[C_MAIN] * 5 + [C_BASE])
    ax.set_xticks(range(len(val)))
    ax.set_xticklabels(lab, rotation=0, fontsize=FSIZE["tick"] - 1)
    ax.set_ylabel("Energy share (%)")
    ax.set_title("Energy by model (top 5 models)")
    panel(ax, "c")

    ax = axs[1][1]
    st = collections.Counter(float(r["num_inference_steps"]) for r in recs)
    xs = sorted(st)
    ax.bar(xs, [st[s] for s in xs], color=C_MAIN, width=3)
    ax.annotate("Exactly 30 steps: 90.7%", xy=(30, st[30.0]), xytext=(60, max(st.values()) * 0.55),
                fontsize=FSIZE["ann"], color=C_ACCENT,
                arrowprops=dict(arrowstyle="->", color=C_ACCENT, lw=0.7))
    ax.set_xlabel("Denoising steps")
    ax.set_ylabel("Requests")
    ax.set_title("Denoising-step distribution")
    panel(ax, "d")
    fig.tight_layout()
    save(fig, "request_energy.png")


# ============================================================ Fig. 3
def fig3():
    u, mem, ram = [], [], []
    for r in rd("pod_gpu_duty_cycle_anon.csv"):
        try:
            u.append(float(r["value"]))
        except (TypeError, ValueError):
            pass
    for r in rd("pod_gpu_memory_used_bytes_anon.csv"):
        try:
            mem.append(float(r["value"]) / 2 ** 30)
        except (TypeError, ValueError):
            pass
    for r in rd("pod_memory_util_anon.csv"):
        try:
            ram.append(float(r["value"]))
        except (TypeError, ValueError):
            pass
    u = np.array(u)
    mem = np.array(mem)
    ram = np.array(ram)
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.4))

    ax = axs[0][0]
    ax.hist(u, bins=np.linspace(0, 100, 51), color=C_IDLE, edgecolor="white", lw=0.3)
    ax.set_yscale("log")
    ax.set_xlabel("GPU compute utilization (%)")
    ax.set_ylabel("Samples (log scale)")
    ax.set_title("Utilization distribution\n(mean %.2f%%)" % u.mean())
    ax.annotate("Completely idle\n%.1f%% of samples" % (100.0 * (u <= 0).mean()),
                xy=(0.5, (u <= 0).sum()), xytext=(22, (u <= 0).sum() * 0.25),
                fontsize=FSIZE["ann"], color=C_ACCENT,
                arrowprops=dict(arrowstyle="->", color=C_ACCENT, lw=0.7))
    panel(ax, "a")

    ax = axs[0][1]
    zero = (u <= 0).mean()
    meanp_a100 = ALPHA + (1 - ALPHA) * (u / 100.0).mean()
    d1 = ALPHA * zero / meanp_a100 * 100
    d2 = ALPHA / meanp_a100 * 100
    cards = ["A100 SXM", "A100 PCIe", "H100 SXM", "H100 PCIe", "L40S"]
    alphas = [0.150, 0.150, 0.121, 0.129, 0.100]
    d1s = []
    for a in alphas:
        mp = a + (1 - a) * (u / 100.0).mean()
        d1s.append(a * zero / mp * 100)
    ax.bar(range(5), d1s, color=[GPU_COLORS[c] for c in cards], width=0.6)
    ax.axhline(47.8, color=C_ACCENT, lw=0.9, ls=":")
    ax.set_xticks(range(5))
    ax.set_xticklabels(["A100\nSXM", "A100\nPCIe", "H100\nSXM", "H100\nPCIe", "L40S"],
                       fontsize=FSIZE["tick"] - 1)
    ax.set_ylabel("$D_1$ (%)")
    ax.set_ylim(0, 60)
    for i, v in enumerate(d1s):
        ax.text(i, v + 1.2, "%.1f" % v, ha="center", fontsize=FSIZE["ann"] - 1.5)
    ax.set_title("Standby energy share in\nfully idle intervals (5 GPUs)")
    panel(ax, "b")

    ax = axs[1][0]
    idx = np.random.default_rng(0).choice(len(mem), size=min(40000, len(mem)), replace=False)
    ax.scatter(mem[idx], ram[:len(mem)][idx] * 100, s=0.4, alpha=0.12, color=C_MAIN,
               rasterized=True)
    ax.set_xlabel("GPU memory usage (GiB)")
    ax.set_ylabel("Container memory utilization (%)")
    ax.set_title("GPU vs. container memory\nresidency")
    ax.set_ylim(0, 100)
    panel(ax, "c")

    ax = axs[1][1]
    ax.hist(ram * 100, bins=np.linspace(0, 100, 51), color=C_MAIN, alpha=0.85,
            edgecolor="white", lw=0.3)
    ax.axvline(80, color=C_ACCENT, lw=1.0, ls="--")
    ax.annotate(">80%: 13.8% of the time", xy=(80, 1), xycoords=("data", "axes fraction"),
                xytext=(0.62, 0.72), textcoords="axes fraction",
                fontsize=FSIZE["ann"], color=C_ACCENT,
                arrowprops=dict(arrowstyle="->", color=C_ACCENT, lw=0.7))
    ax.set_xlabel("Container memory utilization (%)")
    ax.set_ylabel("Samples")
    ax.set_title("Container memory utilization\n(median %.1f%%)" % (np.median(ram) * 100))
    panel(ax, "d")
    fig.tight_layout()
    save(fig, "system_energy.png")


# ============================================================ Fig. 4
def fig4():
    ex = []
    for r in rd("lora_request_trace.csv"):
        try:
            e = float(r["exec_time_seconds"])
        except (TypeError, ValueError):
            continue
        if e > 0:
            ex.append(e)
    ex = np.array(ex)
    fig, ax = plt.subplots(figsize=(4.9, 3.3))
    for q, c, lb in ((0.95, C_MAIN, "SLO = p95 execution time (69 s)"),
                     (0.90, C_TRUE, "SLO = p90 execution time (53 s)")):
        slo = np.percentile(ex, q * 100)
        slack = (slo - ex) / slo
        xs = np.sort(slack)
        ys = np.arange(1, len(xs) + 1) / len(xs) * 100
        ax.plot(xs * 100, ys, color=c, lw=1.6, label=lb)
    ax.axvline(50, color=C_ACCENT, lw=0.9, ls=":")
    ax.axhline(76.8, color=C_ACCENT, lw=0.7, ls=":")
    ax.annotate("Requests with slack ≥50%: 76.8%", xy=(50, 76.8), xytext=(8, 58),
                fontsize=FSIZE["ann"], color=C_ACCENT,
                arrowprops=dict(arrowstyle="->", color=C_ACCENT, lw=0.7))
    ax.set_xlabel("Execution slack (%)")
    ax.set_ylabel("Cumulative share (%)")
    ax.set_xlim(-30, 100)
    ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, "slo_slack.png")


# ============================================================ Fig. 5
def fig5():
    qps = []
    for r in rd("qps.csv"):
        try:
            qps.append((float(r["timestamp_anon"]), float(r["value"]),
                        r.get("container_ip", ""), r.get("request_type", "")))
        except (TypeError, ValueError):
            pass
    qrt = []
    for r in rd("queue_rt_raw_anon.csv"):
        try:
            qrt.append((float(r["timestamp_anon"]), float(r["value"]) / 1000.0,
                        r["container_ip"]))
        except (TypeError, ValueError):
            pass
    t0 = min(t for t, _, _, _ in qps)

    fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.4))

    ax = axs[0][0]
    tb = collections.defaultdict(lambda: [0.0, 0.0])
    for t, v, ip, rt in qps:
        if not ip:
            continue
        i = int((t - t0) // BIN)
        tb[i][0 if rt.startswith("Generative") else 1] += v
    ks = sorted(tb)
    ax.plot([k * BIN / 3600.0 for k in ks], [tb[k][0] for k in ks],
            color=C_MAIN, lw=1.1, label="Generative requests")
    ax.plot([k * BIN / 3600.0 for k in ks], [tb[k][1] for k in ks],
            color=C_DEC, lw=1.1, label="API requests")
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("QPS (cluster total)")
    ax.set_title("Arrival process\n(10-min bins, by request type)")
    ax.legend(loc="upper right")
    panel(ax, "a")

    ax = axs[0][1]
    v = np.array([x[1] * 1000 for x in qrt])
    ax.hist(v, bins=np.logspace(np.log10(60), np.log10(max(v)), 60),
            color=C_MAIN, alpha=0.9, edgecolor="white", lw=0.2)
    ax.set_xscale("log")
    for q, c, lb in ((0.5, C_EXEC, "p50 = 203 ms"), (0.95, C_DEC, "p95 = 451 ms"),
                     (1.0, C_ACCENT, "max = 4.33 s")):
        x = np.percentile(v, q * 100)
        ax.axvline(x, color=c, lw=1.0, ls="--")
        ax.text(x, ax.get_ylim()[1] * 0.92, lb, color=c, fontsize=FSIZE["ann"] - 1.5,
                rotation=90, va="top", ha="right")
    ax.set_xlabel("Measured queueing wait (ms)")
    ax.set_ylabel("Samples")
    ax.set_title("Measured queueing-wait distribution\n(none exceeds SLO)")
    panel(ax, "b")

    ax = axs[1][0]
    buckets = [214.0, 220.0, 220.6, 228.4, 237.4]
    ax.bar(range(1, 6), buckets, color=C_MAIN, width=0.6)
    ax.set_ylim(200, 245)
    for i, b in enumerate(buckets):
        ax.text(i + 1, b + 1.5, "%.1f" % b, ha="center", fontsize=FSIZE["ann"] - 1.5)
    ax.set_xlabel("Arrival-volume quintile (low → high)")
    ax.set_ylabel("Median measured wait (ms)")
    ax.set_title("Wait is nearly insensitive to\narrival volume ($r=0.095$)")
    panel(ax, "c")

    ax = axs[1][1]
    pred = [1.103, 2.341, 3.611, 4.779, 6.482]
    obs = [0.216, 0.218, 0.222, 0.228, 0.236]
    x = np.arange(5)
    ax.bar(x - 0.2, pred, 0.4, color=C_BASE, label="Analytical model")
    ax.bar(x + 0.2, obs, 0.4, color=C_MAIN, label="Production telemetry")
    for i in range(5):
        ax.text(i, pred[i] + 0.15, "%.1f×" % (pred[i] / obs[i]), ha="center",
                fontsize=FSIZE["ann"] - 1.5, color=C_ACCENT)
    ax.set_xticks(x)
    ax.set_xticklabels(["Low", " ", " ", " ", "High"], fontsize=FSIZE["tick"])
    ax.set_ylabel("Wait (s)")
    ax.set_title("Analytical model overestimates\nby 5.1-27.4×")
    ax.legend(loc="upper left", fontsize=FSIZE["legend"] - 0.5, handlelength=1.0,
              handletextpad=0.4, borderpad=0.2, borderaxespad=0.4)
    panel(ax, "d")
    fig.tight_layout()
    save(fig, "anchor_validation.png")


# ============================================================ Fig. 8
def fig8():
    d = lj("scenarios.json")
    s = d["scenes"]
    names = ["Low (0.76%)", "Mid (3.04%)", "High (7.66%)"]
    U = [x["U_pct"] for x in s]
    D1 = [x["D1_base_pct"] for x in s]
    sv = [x["save_pct"] for x in s]
    rc = [x["reach_ratio_pct"] for x in s]
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.1))

    ax = axs[0]
    x = np.arange(3)
    ax.bar(x - 0.22, D1, 0.22, color=C_IDLE, label="Baseline reducible share")
    ax.bar(x, sv, 0.22, color=C_MAIN, label="Saving vs. fully active")
    ax.bar(x + 0.22, rc, 0.22, color=C_ACCENT, label="Bound attainment ratio")
    for i in range(3):
        for off, v in ((-0.22, D1[i]), (0, sv[i]), (0.22, rc[i])):
            ax.text(i + off, v + 1.5, "%.1f" % v, ha="center", fontsize=FSIZE["ann"] - 2)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=FSIZE["tick"] - 0.5)
    ax.set_ylabel("Share (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Saving vs. fully active and\nbound attainment ratio")
    ax.legend(loc="upper right", ncol=1, fontsize=FSIZE["legend"] - 0.8, framealpha=0.92,
              handlelength=1.4, handletextpad=0.5, labelspacing=0.15, borderpad=0.2,
              borderaxespad=0.4)
    panel(ax, "a")

    ax = axs[1]
    ax.plot(U, rc, color=C_MAIN, marker="o", lw=1.6, ms=4)
    for xx, yy, nm in zip(U, rc, names):
        ax.annotate(nm.split("(")[0].strip(), (xx, yy), textcoords="offset points",
                    xytext=(6, 4), fontsize=FSIZE["ann"] - 1.5)
    ax.axvline(7.03, color=C_ACCENT, lw=1.0, ls="--")
    ax.text(6.7, 104, "Production: 7.03%", color=C_ACCENT, fontsize=FSIZE["ann"] - 1.5,
            ha="right", va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
    ax.set_xlabel("Compute duty cycle $U_{\\mathrm{SM}}$ (%)")
    ax.set_ylabel("Bound attainment ratio (%)")
    ax.set_ylim(40, 112)
    ax.set_title("Bound attainment ratio decreases\nmonotonically with compute duty cycle")
    panel(ax, "b")
    fig.tight_layout()
    save(fig, "scenes_reach.png")


# ============================================================ Fig. 9
def fig9():
    slo_x = [69, 80, 90, 100, 110, 120, 150]
    slo_e = [[1427, 1362, 1362, 1362, 1362, 1362, 1362],
             [3583, 3327, 3325, 3323, 3322, 3322, 3322],
             [7884, 7264, 7246, 7241, 7240, 7239, 7239]]
    slo_v = [[6.12, 3.50, 2.18, 1.41, 0.91, 0.54, 0.15],
             [6.22, 4.05, 2.76, 2.11, 1.44, 0.89, 0.24],
             [6.11, 4.92, 3.48, 2.47, 1.66, 1.09, 0.28]]
    kx = [1, 2, 3, 5]
    kv = [[1.55, 1.06, 0.91, 0.82], [4.00, 2.18, 1.44, 0.97], [6.37, 2.45, 1.66, 1.36]]
    ma_x = ["0", "12.5%", "25%", "37.5%", "50%"]
    ma_e = [[436, 1362, 2423, 3483, 4544], [1751, 2390, 3322, 4381, 5442],
            [4451, 4850, 5455, 6265, 7240]]
    ma_v = [[13.92, 0.91, 0.87, 0.87, 0.87], [21.62, 13.75, 1.44, 0.81, 0.80],
            [19.67, 21.89, 17.06, 8.31, 1.66]]
    abl = ["Full", "w/o capacity floor", "w/o cache", "w/o SLO check"]
    abl_v = [[0.91, 13.92, 1.55, 0.91], [1.44, 21.62, 4.00, 1.44], [1.66, 19.67, 6.37, 1.71]]

    fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.4))
    cols = [C_EXEC, C_MAIN, C_DEC]
    labs = ["Low load", "Mid load", "High load"]

    ax = axs[0][0]
    for i in range(3):
        ax.plot(slo_x, slo_v[i], color=cols[i], marker="o", ms=3, lw=1.3, label=labs[i])
    ax.axhline(5, color=C_ACCENT, lw=1.0, ls="--")
    ax.axvline(80, color=C_LINE, lw=0.9, ls=":")
    ax.text(81, 6.3, "Minimum compliant SLO = 80 s", fontsize=FSIZE["ann"] - 1.5, color=C_DARK)
    ax.set_xlabel("SLO (s)")
    ax.set_ylabel("True violation rate (%)")
    ax.set_title("SLO sensitivity")
    ax.legend(loc="upper right")
    panel(ax, "a")

    ax = axs[0][1]
    for i in range(3):
        ax.plot(kx, kv[i], color=cols[i], marker="s", ms=3, lw=1.3, label=labs[i])
    ax.axhline(5, color=C_ACCENT, lw=1.0, ls="--")
    ax.axvline(3, color=C_LINE, lw=0.9, ls=":")
    ax.text(3.05, 5.6, "$K=3$", fontsize=FSIZE["ann"] - 1, color=C_DARK)
    ax.set_xlabel("Cache capacity $K$")
    ax.set_ylabel("True violation rate (%)")
    ax.set_title("Cache capacity sensitivity")
    ax.legend(loc="upper right")
    panel(ax, "b")

    ax = axs[1][0]
    xx = np.arange(5)
    w = 0.26
    for i in range(3):
        ax.bar(xx + (i - 1) * w, ma_v[i], w, color=cols[i], label=labs[i])
    ax.axhline(5, color=C_ACCENT, lw=1.0, ls="--")
    ax.set_xticks(xx); ax.set_xticklabels(ma_x, fontsize=FSIZE["tick"] - 1)
    ax.set_xlabel("Capacity floor $m_a$")
    ax.set_ylabel("True violation rate (%)")
    ax.set_title("Capacity floor calibration")
    ax.legend(loc="upper right", fontsize=FSIZE["legend"] - 0.5)
    panel(ax, "c")

    ax = axs[1][1]
    xx = np.arange(4)
    for i in range(3):
        ax.bar(xx + (i - 1) * w, abl_v[i], w, color=cols[i], label=labs[i])
    ax.axhline(5, color=C_ACCENT, lw=1.0, ls="--")
    ax.set_xticks(xx); ax.set_xticklabels(abl, fontsize=FSIZE["tick"] - 2.0)
    ax.set_ylabel("True violation rate (%)")
    ax.set_title("Mechanism ablation")
    ax.legend(loc="upper left", fontsize=FSIZE["legend"] - 0.5)
    panel(ax, "d")
    fig.tight_layout()
    save(fig, "sensitivity.png")


if __name__ == "__main__":
    print("Generating figures...")
    fig1(); fig2(); fig3(); fig4(); fig5(); fig8(); fig9()
    print("Done.")
