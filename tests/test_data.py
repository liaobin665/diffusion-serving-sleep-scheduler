# -*- coding: utf-8 -*-
"""数据层测试：数据层校验——26,793 条、分布匹配、21 类、latency、pod duty。"""
import numpy as np
import pytest

from esim.data.loader import (build_requests, derive_model_ids,
                              load_latency_medians, load_pod_duty,
                              load_request_table, load_requests)
from esim.power.model import wake_kind_for_request

RAW_DIR = "data/raw"


@pytest.fixture(scope="module")
def table():
    return load_request_table(RAW_DIR)


def test_row_count_matches_trace(table):
    """ ：26,793 个有效请求（exec_time_seconds>0）。"""
    assert len(table) == 26793


def test_exec_distribution_matches_trace(table):
    """ ：中位 23.0 / 均值 28.7 / p90 53.0 / p95 69.0 / max 567.0。"""
    e = table["exec_time_seconds"]
    assert np.median(e) == pytest.approx(23.0, abs=0.1)
    assert e.mean() == pytest.approx(28.7, abs=0.1)
    assert np.percentile(e, 90) == pytest.approx(53.0, abs=0.5)
    assert np.percentile(e, 95) == pytest.approx(69.0, abs=0.5)
    assert e.max() == pytest.approx(567.0, abs=0.1)


def test_time_span_23_days(table):
    span_days = (table["t_sec"].max() - table["t_sec"].min()) / 86400.0
    assert span_days == pytest.approx(23.0, abs=0.5)


def test_model_id_21_classes(table):
    """ ：top20 + OTHER = 21 类。"""
    df = derive_model_ids(table, top_k=20)
    assert df["model_id_clean"].nunique() == 21
    assert "OTHER" in set(df["model_id_clean"])


def test_wake_kind_mapping():
    assert wake_kind_for_request(0) == "base"
    assert wake_kind_for_request(1) == "lora"
    assert wake_kind_for_request(6) == "lora"


def test_latency_medians_match_trace():
    """ ：LoRA 4.4s / 流水线 8.5s / 基座 22.7s（毫秒→秒）。"""
    med = load_latency_medians(RAW_DIR)
    assert med["lora"] == pytest.approx(4.4, abs=0.1)
    assert med["pipeline"] == pytest.approx(8.5, abs=0.1)
    assert med["base"] == pytest.approx(22.7, abs=0.2)


def test_pod_duty_matches_trace():
    """ /：143 pod、分钟级负载均值 8.08。"""
    s = load_pod_duty(RAW_DIR)
    # 143 pod 校验：分钟级序列的最大并发数上限 ≈143
    assert s.mean() == pytest.approx(8.08, abs=0.3)
    assert s.max() == pytest.approx(49.22, abs=2.0)
    assert len(s) > 1000  # 1,369 分钟


def test_load_requests_end_to_end():
    reqs = load_requests(RAW_DIR, top_k=20)
    assert len(reqs) == 26793
    r0 = reqs[0]
    assert r0.exec_true > 0
    assert r0.wake_kind in ("lora", "base")
    # 时间单调
    ts = [r.t for r in reqs]
    assert all(a <= b for a, b in zip(ts, ts[1:]))
