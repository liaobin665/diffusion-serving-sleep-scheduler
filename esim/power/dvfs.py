# -*- coding: utf-8 -*-
"""DVFS 功耗/能耗模型（仅第 6.4 节对比基线用，主机制 f=1）。

口径（DVFS功耗模型）：P_dyn ∝ C·V²·f，V ∝ f ⇒ P_dyn ∝ f³，
执行时间 ∝ 1/f ⇒ E_dyn ∝ f²。静态功耗部分不受频率影响。
"""
from __future__ import annotations


def dvfs_power(u: float, freq: float, alpha: float) -> float:
    """DVFS 下归一化功耗：P(f, u) = α + (1−α)·u·f³。

    u 为利用率（0~1），freq 为归一化频率倍率（0<f≤1）。
    空闲（u=0）时动态部分为零，P=α 与频率无关——DVFS 收益上界受限的根源。
    """
    return alpha + (1.0 - alpha) * u * (freq ** 3)


def dvfs_exec_energy(e_true: float, freq: float, alpha: float) -> float:
    """单请求在频率 f 下的执行能耗（归一化）。

    E(f) = α·e/f + (1−α)·e·f²
    - 静态部分：α × 执行时长（时长因降频拉长至 e/f）
    - 动态部分：动态功率 (1−α)·f³ × 时长 e/f ⇒ (1−α)·e·f²
    """
    return alpha * e_true / freq + (1.0 - alpha) * e_true * (freq ** 2)


def freq_for_slo(e_true: float, slo: float, f_min: float = 0.9) -> float:
    """SLO 感知最低频率：在满足完成时间 ≤ SLO 的前提下尽量降频。

    f = max(f_min, e_true / slo)。执行时间 e/f ≤ slo ⇒ f ≥ e/slo。
    仅在 f_min ≤ e/slo ≤ 1 时降频有效；请求本身超出 SLO 预算时保持全频。
    f_min 取 0.9： DVFS-Full 仅节能 1.1%（对比），数字反推频率下限 ≈0.9
    。
    """
    needed = e_true / slo if slo > 0 else 1.0
    if needed >= 1.0:
        return 1.0
    return max(f_min, needed)
