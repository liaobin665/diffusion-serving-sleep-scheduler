# -*- coding: utf-8 -*-
"""M/M/k 排队解析工具。

- erlang_c：Erlang-C 等待概率 P_wait（递推稳定算法）
- expected_wait_q：E[W_q] = P_wait / (kμ − λ)
- violation_prob：SLO 违约率（附录.2 式）
- 稳态条件：k > λ/μ（否则队列发散，P_wait 取 1）
"""
from __future__ import annotations

import math


def erlang_c(a: float, k: int) -> float:
    """M/M/k 等待概率（Erlang-C）。

    a = 业务量（Erlang）= λ/μ；k = worker 数。
    递推算法（数值稳定）：E_0=1，E_j = a·E_{j-1}/(j + a·E_{j-1})，
    P_wait = k·E_k / (k − a + a·E_k)。
    k=1 退化 M/M/1：P_wait = a = ρ（到达时服务器忙的概率）✓
    """
    if k <= 0:
        raise ValueError(f"k 必须为正整数，got {k}")
    if a <= 0:
        return 0.0
    if k <= a:
        return 1.0                     # 不稳定：队列发散，必然等待
    E = 1.0
    for j in range(1, k + 1):
        E = a * E / (j + a * E)
    return (k * E) / (k - a + a * E)


def expected_wait_q(lmbda: float, mu: float, k: int) -> float:
    """平均排队等待时间 E[W_q] = P_wait/(kμ − λ)（秒）。

    附录.3.2；kμ ≤ λ 时队列发散，返回 inf。
    """
    if k * mu <= lmbda:
        return float("inf")
    p = erlang_c(lmbda / mu, k)
    return p / (k * mu - lmbda)


def violation_prob(lmbda: float, mu: float, k: int, slo: float) -> float:
    """SLO 违约率。

    P_viol = P_wait·e^{−μ(SLO−E[W_q])} + (1−P_wait)·e^{−μ·SLO}
    排队部分：到达即排队（概率 P_wait）时，总时间 = W_q + S，
    指数服务无记忆性 ⇒ P(S > SLO − W_q) = e^{−μ(SLO−W_q)}；
    SLO − E[W_q] ≤ 0 时该概率取 1（排队本身就超预算）。
    """
    if slo <= 0:
        return 1.0
    p_wait = erlang_c(lmbda / mu, k)
    w_q = expected_wait_q(lmbda, mu, k)
    if math.isinf(w_q):
        return 1.0
    if slo > w_q:
        p_viol_queue = math.exp(-mu * (slo - w_q))
    else:
        p_viol_queue = 1.0
    p_viol_noqueue = math.exp(-mu * slo)
    return p_wait * p_viol_queue + (1.0 - p_wait) * p_viol_noqueue
