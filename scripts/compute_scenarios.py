# -*- coding: utf-8 -*-
"""Compute cluster load, baseline reducible standby share, and bound attainment."""
import csv
import io
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "derived", "scenarios.json")

ALPHA = 0.15
N_WORKERS = 256
KWH_TO_SECONDS = 111.1
SCENES = [("Low", 5, 1362.0, 8836.0),
          ("Mid", 20, 3322.0, 9887.0),
          ("High", 50, 7240.0, 11998.0)]


def main():
    tot_e, n_req = 0.0, 0
    with io.open(os.path.join(RAW, "lora_request_trace.csv"),
                 encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            try:
                e = float(r["exec_time_seconds"])
            except (TypeError, ValueError):
                continue
            if e > 0:
                tot_e += e
                n_req += 1

    rows = []
    for name, k_load, kwh_scheduled, kwh_active in SCENES:
        e_base = kwh_active * 1e6 / KWH_TO_SECONDS
        e_sum = tot_e * k_load
        nt = (e_base - (1 - ALPHA) * e_sum) / ALPHA
        t_window = nt / N_WORKERS
        util = e_sum / nt
        d1_base = ALPHA * (nt - e_sum) / e_base
        saving = 1.0 - kwh_scheduled / kwh_active
        ratio = saving / d1_base
        rows.append({
            "scene": name,
            "k_load": k_load,
            "n_req": n_req * k_load,
            "U_pct": round(100 * util, 3),
            "T_days": round(t_window / 86400.0, 3),
            "nominal_pct": round(1.2 * k_load, 1),
            "D1_base_pct": round(100 * d1_base, 2),
            "save_pct": round(100 * saving, 2),
            "reach_ratio_pct": round(100 * ratio, 1),
        })
        print("%s: load x%d  U=%.3f%%  T=%.2f d  D1=%.2f%%  saving=%.2f%%  ratio=%.1f%%"
              % (name, k_load, 100 * util, t_window / 86400.0,
                 100 * d1_base, 100 * saving, 100 * ratio))

    res = {
        "scenes": rows,
        "prod_util_pct": 7.03,
        "definition": "nominal load = k_load x 1.2%; cluster compute duty U = sum(exec) / (T * N), N=256",
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with io.open(OUT, "w", encoding="utf-8", newline="") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
