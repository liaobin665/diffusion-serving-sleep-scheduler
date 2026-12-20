# -*- coding: utf-8 -*-
"""排队层测试：Erlang-C 数值验证、E[W_q] 退化、U 型曲线复现、PS 工具。"""
import numpy as np
import pytest

from esim.data.loader import load_pod_duty
from esim.queueing.mmk import erlang_c, expected_wait_q, violation_prob
from esim.queueing.ps import ps_completion_delta, ps_share
from esim.queueing.ushape import (E_k_series, find_k_slo, find_k_star,
                                  scan_ushape, viol_k)

LAMBDA = 0.282          # 附录：λ = 8.08/28.7
MU = 1.0 / 28.7         # μ = 1/28.7


# ---------- Erlang-C ----------
def test_erlang_c_k1_degrades_to_mm1():
    """k=1 退化 M/M/1：P_wait = ρ = a。"""
    assert erlang_c(0.5, 1) == pytest.approx(0.5)
    assert erlang_c(0.8, 1) == pytest.approx(0.8)


def test_erlang_c_monotonic_in_k():
    """固定负载下，k 越大等待概率越小。"""
    a = 8.08  # 业务量
    p_prev = 1.0
    for k in (10, 15, 20, 27, 31, 50):
        p = erlang_c(a, k)
        assert p < p_prev
        assert 0.0 <= p <= 1.0
        p_prev = p


def test_erlang_c_unstable():
    """k ≤ λ/μ 时队列发散，P_wait = 1。"""
    assert erlang_c(8.08, 5) == pytest.approx(1.0)


def test_expected_wait_q_mm1_closed_form():
    """M/M/1 闭式：E[W_q] = λ/(μ(μ−λ))。λ=1, μ=2 → 0.5s。"""
    assert expected_wait_q(1.0, 2.0, 1) == pytest.approx(0.5)


def test_expected_wait_q_inf_when_unstable():
    assert expected_wait_q(3.0, 1.0, 2) == float("inf")


def test_violation_prob_no_queue_small_k_large():
    """k 很大时排队可忽略：P_viol ≈ e^{−μ·SLO}（纯服务时间超 SLO）。"""
    k = 100
    slo = 69.0
    p = violation_prob(LAMBDA, MU, k, slo)
    assert p == pytest.approx(np.exp(-MU * slo), abs=1e-6)


# ---------- U 型曲线 ----------
@pytest.fixture(scope="module")
def L():
    return load_pod_duty("data/raw").values.astype(float)


def test_ushape_k_star(L):
    """：谷底 k*=31、E=12.88（α=0.15）。"""
    k_star, e_star = find_k_star(L, 0.15)
    assert k_star == 31
    assert e_star == pytest.approx(12.88, abs=0.01)


def test_ushape_k_slo(L):
    """：k_slo=27（违约≤2%，实测 1.75%）、E=13.44。"""
    k_slo, e_slo, v = find_k_slo(L, 0.15, viol_limit=0.02)
    assert k_slo == 27
    assert v == pytest.approx(0.0175, abs=0.001)
    assert e_slo == pytest.approx(13.44, abs=0.01)


def test_ushape_saving_vs_full_active(L):
    """：相对全活跃（k=143）节能 52.5%。"""
    e_slo = E_k_series(L, 27, 0.15)
    e_full = E_k_series(L, 143, 0.15)
    assert (1 - e_slo / e_full) * 100 == pytest.approx(52.5, abs=0.2)


def test_ushape_alpha_sensitivity(L):
    """附录：α=0.100 → k*=29（L40S）；α 增大谷底右移。"""
    k29, _ = find_k_star(L, 0.100)
    assert k29 == 29
    k31, _ = find_k_star(L, 0.150)
    k33, _ = find_k_star(L, 0.200)
    assert k31 <= k33


def test_ushape_viol_k(L):
    assert viol_k(L, 27) == pytest.approx(0.0175, abs=0.001)
    assert viol_k(L, 143) == pytest.approx(0.0, abs=1e-3)


def test_scan_ushape_shape(L):
    ks, E = scan_ushape(L, 0.15)
    assert len(ks) == 143
    assert len(E) == 143
    # U 型：两端（k=1 排队惩罚巨大、k=143 空闲堆积）均高于谷底
    i_min = int(np.argmin(E))
    assert 0 < i_min < len(E) - 1
    assert E[i_min] < E[0] and E[i_min] < E[-1]


# ---------- PS 工具 ----------
def test_ps_completion_delta():
    assert ps_completion_delta(5.0, 10.0) == pytest.approx(15.0)   # (5+10)/1
    assert ps_completion_delta(5.0, 10.0, cap=0.5) == pytest.approx(30.0)


def test_ps_share():
    assert ps_share(1.0, 1) == pytest.approx(1.0)
    assert ps_share(1.0, 2) == pytest.approx(0.5)
    assert ps_share(1.0, 0) == pytest.approx(0.0)
