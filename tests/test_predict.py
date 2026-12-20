# -*- coding: utf-8 -*-
"""预测层测试：RF 预测、LUT 构建/查询、噪声注入。"""
import numpy as np
import pytest

from esim.data.loader import derive_model_ids, load_request_table
from esim.predict.lut import Lut, build_lut
from esim.predict.noise import add_noise
from esim.predict.rf_model import (
    CAT_FEATURES,
    NUM_FEATURES,
    aggregate_importance,
    train_and_evaluate,
)


@pytest.fixture(scope="module")
def df():
    return derive_model_ids(load_request_table("data/raw"), top_k=20)


@pytest.fixture(scope="module")
def result(df):
    return train_and_evaluate(df)


def test_rf_test_split_matches_trace(result):
    """表2：测试集 5,359 样本（80/20）。"""
    assert result["n_test"] == 5359
    assert result["n_train"] == 21434


def test_rf_accuracy_matches_trace(result):
    """：R²=0.601、MAE=7.5s、MedAE=4.9s、F1(>33s)=0.810。"""
    m = result["metrics"]
    assert 0.55 <= m["r2"] <= 0.65
    assert 7.0 <= m["mae_s"] <= 8.0
    assert m["medae_s"] == pytest.approx(4.9, abs=0.6)
    assert m["f1_slow"] == pytest.approx(0.810, abs=0.03)


def test_rf_model_id_dominant(result):
    """：model_id 重要性主导（0.646）。"""
    imp = result["importance"]
    model_imp = imp.get("model_id_clean", 0.0)
    assert model_imp > 0.5                      # 主导
    assert model_imp == pytest.approx(0.65, abs=0.06)
    # 排序：model_id 第一
    assert max(imp, key=imp.get) == "model_id_clean"


def test_rf_importance_ordering(result):
    """表2 相对序：model_id > prompt > images > steps > lora。"""
    imp = result["importance"]
    assert imp["model_id_clean"] > imp["prompt_filled"]
    assert imp["prompt_filled"] > imp["num_images_filled"]
    assert imp["num_images_filled"] > imp["steps_filled"]
    assert imp["steps_filled"] > imp["num_lora_filled"]


# ---------- LUT ----------
def test_lut_21_entries(df):
    """ ：21 个模型类别（top20+OTHER）。"""
    lut = build_lut(df)
    assert lut.n_entries == 21


def test_lut_max_bias_matches_trace(df, result):
    """ ：LUT 最大偏置 5.6s（旧实现实测 5.64s，M0005）。

    口径（对齐旧实现 _p4_l2_model.py）：LUT 画像仅基于 RF 测试集
    （80/20、seed=42，5,359 条）按 model_id 聚合；err_bias = mean_pred − mean_actual，
    max|bias| = 5.64s。称 "p95 与均值之差"（实测 48.4s），
    与数字 5.6s 矛盾——记为口径差异。
    """
    df_te = df.iloc[result["idx_te"]]
    lut = build_lut(df_te, pred=result["pred_test"])
    assert lut.max_bias_s == pytest.approx(5.6, abs=1.0)
    assert lut.max_p95_gap_s > 40.0          # 文字口径与数字矛盾（文档化）


def test_lut_lookup_and_fallback(df):
    lut = build_lut(df, fallback_s=28.7)
    mid = next(iter(lut.entries()))
    assert lut.lookup(mid) > 0
    assert lut.lookup("UNKNOWN_MODEL") == pytest.approx(28.7)


def test_lut_lookup_o1(df):
    """O(1)：查询不随条目数增长（dict 语义）。"""
    lut = build_lut(df)
    assert lut.lookup("M0001") == lut.entries()["M0001"].mean_s


# ---------- 噪声 ----------
def test_noise_zero_sigma_identity():
    pred = np.array([10.0, 20.0, 30.0])
    rng = np.random.default_rng(42)
    assert np.allclose(add_noise(pred, 0.0, rng), pred)


def test_noise_positive_sigma():
    pred = np.full(2000, 50.0)
    rng = np.random.default_rng(42)
    noisy = add_noise(pred, 0.3, rng)
    assert np.std(noisy - pred) == pytest.approx(0.3, abs=0.02)
    assert np.all(noisy >= 0.0)


def test_noise_seeded_reproducible():
    pred = np.full(100, 50.0)
    a = add_noise(pred, 0.1, np.random.default_rng(7))
    b = add_noise(pred, 0.1, np.random.default_rng(7))
    assert np.array_equal(a, b)
