# -*- coding: utf-8 -*-
"""功耗模型测试：线性模型端点、唤醒计价、DVFS 退化性质。"""
import pytest

from esim.power.dvfs import dvfs_exec_energy, dvfs_power, freq_for_slo
from esim.power.gpu_library import alpha_for, gpu_spec, list_gpus
from esim.power.model import P, wake_delay_s


def test_linear_power_endpoints():
    a = 0.15
    assert P(0.0, a) == pytest.approx(a)      # 空闲 = α
    assert P(1.0, a) == pytest.approx(1.0)    # 满负载 = 1
    assert P(0.5, a) == pytest.approx((1 + a) / 2)


def test_alpha_range_all_gpus():
    for name in list_gpus():
        assert 0.0 < alpha_for(name) < 1.0
        spec = gpu_spec(name)
        assert spec["tdp_w"] > spec["idle_w"] > 0


def test_wake_delay_typed():
    assert wake_delay_s("lora", "typed") == pytest.approx(4.4)
    assert wake_delay_s("base", "typed") == pytest.approx(22.7)
    assert wake_delay_s("pipeline", "typed") == pytest.approx(8.5)


def test_wake_delay_fixed():
    assert wake_delay_s("lora", "fixed", 8.5) == pytest.approx(8.5)
    assert wake_delay_s("base", "fixed", 4.4) == pytest.approx(4.4)


def test_wake_delay_unknown_kind():
    with pytest.raises(KeyError):
        wake_delay_s("bogus", "typed")


def test_dvfs_f1_degrades_to_linear():
    """f=1 时 DVFS 能耗退化为线性模型：E = e。"""
    a, e = 0.15, 30.0
    assert dvfs_power(1.0, 1.0, a) == pytest.approx(1.0)
    assert dvfs_exec_energy(e, 1.0, a) == pytest.approx(e)


def test_dvfs_exec_energy_f2():
    """E_dyn ∝ f²：f=0.5 时动态部分为 f²=0.25 倍，静态部分时长拉长 2 倍。"""
    a, e = 0.15, 30.0
    E_half = dvfs_exec_energy(e, 0.5, a)
    E_static = a * e / 0.5        # α·e/f
    E_dyn = (1 - a) * e * 0.25    # (1−α)·e·f²
    assert E_half == pytest.approx(E_static + E_dyn)


def test_freq_for_slo():
    # 正常：按 e/slo 降频（needed=40/69≈0.58 > f_min）
    assert freq_for_slo(40.0, 69.0, 0.5) == pytest.approx(40.0 / 69.0)
    assert freq_for_slo(30.0, 69.0, 0.5) == pytest.approx(0.5)   # 触底 f_min
    # 超 SLO 预算：保持全频
    assert freq_for_slo(80.0, 69.0, 0.5) == pytest.approx(1.0)
