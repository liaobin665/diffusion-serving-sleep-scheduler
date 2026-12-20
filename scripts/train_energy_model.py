# -*- coding: utf-8 -*-
"""Train random-forest execution-time predictors on the request trace."""
import csv
import io
import json
import os
from collections import Counter

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (f1_score, mean_absolute_error,
                             median_absolute_error, r2_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "derived")
SEED = 42
TOP_K = 20

NUM_COLS = ["prompt_length", "num_inference_steps", "num_images_per_prompt", "num_lora"]
CAT_COLS = ["predict_type", "model_id"]


def load():
    rows = []
    with io.open(os.path.join(RAW, "lora_request_trace.csv"),
                 encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh):
            try:
                ex = float(r["exec_time_seconds"])
            except (TypeError, ValueError):
                continue
            if ex <= 0 or not r.get("checkpoint_model_version_id"):
                continue
            rows.append((r, ex))
    return rows


def train(rows, tag):
    mids = Counter(r["checkpoint_model_version_id"] for r, _ in rows)
    top = {m for m, _ in mids.most_common(TOP_K)}

    def num(r, c):
        try:
            return float(r.get(c, 0) or 0)
        except (TypeError, ValueError):
            return 0.0

    X = np.array([[num(r, "prompt_length"), num(r, "num_inference_steps"),
                   num(r, "num_images_per_prompt"), num(r, "num_lora"),
                   (r.get("predict_type") or "NA"),
                   (r["checkpoint_model_version_id"] if r["checkpoint_model_version_id"] in top else "OTHER")]
                  for r, _ in rows], dtype=object)
    y = np.array([e for _, e in rows])

    ct = ColumnTransformer([("num", StandardScaler(), list(range(len(NUM_COLS)))),
                            ("cat", OneHotEncoder(handle_unknown="ignore"),
                             [len(NUM_COLS), len(NUM_COLS) + 1])])
    Xt = ct.fit_transform(X)
    Xtr, Xte, ytr, yte = train_test_split(Xt, y, test_size=0.2, random_state=SEED)
    rf = RandomForestRegressor(n_estimators=100, max_depth=15,
                               random_state=SEED, n_jobs=-1)
    rf.fit(Xtr, ytr)
    pred = rf.predict(Xte)
    err = pred - yte

    imp = rf.feature_importances_
    n_num = len(NUM_COLS)
    enc = ct.named_transformers_["cat"]
    cat_sizes = [len(c) for c in enc.categories_]
    groups = {}
    for i, c in enumerate(NUM_COLS):
        groups[c] = float(imp[i])
    off = n_num
    for j, c in enumerate(CAT_COLS):
        groups[c] = float(sum(imp[off:off + cat_sizes[j]]))
        off += cat_sizes[j]
    imp_list = sorted(groups.items(), key=lambda t: -t[1])

    out = {
        "tag": tag, "n_samples": int(len(y)), "n_test": int(len(yte)), "seed": SEED,
        "r2": round(float(r2_score(yte, pred)), 4),
        "mae_s": round(float(mean_absolute_error(yte, pred)), 2),
        "med_ae_s": round(float(median_absolute_error(yte, pred)), 2),
        "p90_ae_s": round(float(np.percentile(np.abs(err), 90)), 2),
        "rel_mae_pct": round(float(mean_absolute_error(yte, pred) / np.mean(yte) * 100), 1),
        "f1_slow_gt33": round(float(f1_score((yte > 33).astype(int), (pred > 33).astype(int))), 3),
        "feature_importance": {k: round(v, 4) for k, v in imp_list},
    }
    if tag.startswith("A"):
        n = len(yte)
        idx = np.linspace(0, n - 1, min(3000, n)).astype(int)
        with io.open(os.path.join(OUT, "rf_predictions.json"),
                     "w", encoding="utf-8", newline="") as f:
            json.dump({"y_true": [round(float(v), 2) for v in yte[idx]],
                       "y_pred": [round(float(v), 2) for v in pred[idx]]}, f)
    print("[%s] n=%d test=%d R2=%.4f MAE=%.2fs (%.1f%%) MedAE=%.2fs p90AE=%.2fs F1(>33s)=%.3f"
          % (tag, out["n_samples"], out["n_test"], out["r2"], out["mae_s"],
             out["rel_mae_pct"], out["med_ae_s"], out["p90_ae_s"], out["f1_slow_gt33"]))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = load()
    succeed = [(r, e) for r, e in rows if (r.get("predict_status") or "") == "SUCCEED"]
    print("samples: %d (exec>0), %d SUCCEED" % (len(rows), len(succeed)))
    a = train(rows, "A: exec>0")
    b = train(succeed, "B: exec>0 and SUCCEED")
    res = {"exec_gt0": a, "exec_gt0_succeed": b}
    with io.open(os.path.join(OUT, "rf_metrics.json"), "w",
                 encoding="utf-8", newline="") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
