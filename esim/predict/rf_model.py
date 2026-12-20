# -*- coding: utf-8 -*-
"""随机森林执行时间预测。

口径：
- 特征：prompt_length / num_inference_steps / num_images_per_prompt / num_lora
  （数值，StandardScaler）+ request_type / model_id（类别，OneHotEncoder）
- 数据：exec>0 全量 26,793；80/20 划分、seed=42；RF 100 树、max_depth=15
- 表2：R²=0.601、MAE=7.5s、MedAE=4.9s、p90=16.0s、F1(>33s)=0.810、
  重要性 model_id 0.646 / prompt 0.198 / images 0.091 / steps 0.040 /
  lora 0.026 / request_type 0.000
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM_FEATURES = ["prompt_filled", "steps_filled", "num_images_filled",
                "num_lora_filled"]
CAT_FEATURES = ["request_type_clean", "model_id_clean"]
SLOW_THRESHOLD_S = 33.0          # 慢请求阈值
RF_N_ESTIMATORS = 100
RF_MAX_DEPTH = 15


def prepare_X(df: pd.DataFrame) -> ColumnTransformer:
    """构建 ColumnTransformer 并返回（fit 后可用）。"""
    ct = ColumnTransformer([
        ("num", StandardScaler(), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
    ])
    return ct


def train_and_evaluate(df: pd.DataFrame, test_size: float = 0.2,
                       seed: int = 42, n_estimators: int = RF_N_ESTIMATORS,
                       max_depth: int = RF_MAX_DEPTH) -> dict:
    """训练 RF 并返回评估结果（全指标 + 分组重要性 + 模型对象）。"""
    y = df["exec_time_seconds"].values
    ct = prepare_X(df)
    X = ct.fit_transform(df[NUM_FEATURES + CAT_FEATURES])
    idx = np.arange(len(df))
    Xtr, Xte, ytr, yte, idx_tr, idx_te = train_test_split(
        X, y, idx, test_size=test_size, random_state=seed)
    rf = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth,
                               random_state=seed, n_jobs=-1)
    rf.fit(Xtr, ytr)
    pred = rf.predict(Xte)

    err = np.abs(pred - yte)
    slow_true = yte > SLOW_THRESHOLD_S
    slow_pred = pred > SLOW_THRESHOLD_S
    return {
        "model": rf,
        "ct": ct,
        "n_train": int(Xtr.shape[0]),
        "n_test": int(Xte.shape[0]),
        "idx_te": idx_te,               # 测试集在 df 中的行号（LUT 画像同口径用）
        "y_test": yte,
        "pred_test": pred,
        "metrics": {
            "r2": float(r2_score(yte, pred)),
            "mae_s": float(mean_absolute_error(yte, pred)),
            "medae_s": float(np.median(err)),
            "p90_ae_s": float(np.percentile(err, 90)),
            "f1_slow": float(f1_score(slow_true, slow_pred)),
        },
        "importance": aggregate_importance(rf, ct),
    }


def aggregate_importance(rf: RandomForestRegressor,
                         ct: ColumnTransformer) -> Dict[str, float]:
    """特征重要性按原始列聚合。

    独热列名形如 "cat__model_id_clean_M0003"（类别可能含下划线），
    故按前缀匹配回原始列名。
    """
    cols = NUM_FEATURES + CAT_FEATURES

    def _col_of(name: str) -> str:
        seg = name.split("__")[1]
        for c in cols:
            if seg == c or seg.startswith(c + "_"):
                return c
        return seg

    group: Dict[str, float] = {}
    for n, i in zip(ct.get_feature_names_out(), rf.feature_importances_):
        key = _col_of(n)
        group[key] = group.get(key, 0.0) + float(i)
    return dict(sorted(group.items(), key=lambda t: -t[1]))
