# -*- coding: utf-8 -*-
"""配置层测试：YAML 加载、校验、未知键拒绝、α 覆盖。"""
import pytest

from config.schemas import (ConfigError, EsimConfig, GPU_POWER_LIB,
                            SystemConfig)

DEFAULT_YAML = "config/default.yaml"


def test_default_yaml_loads():
    cfg = EsimConfig.from_yaml(DEFAULT_YAML)
    assert cfg.system.n_workers == 32
    assert cfg.system.slo == 69.0
    assert cfg.supply.idle_sleep_s == 300.0
    assert cfg.placement.strategy == "energy"


def test_effective_alpha_from_gpu_lib():
    cfg = EsimConfig.from_yaml(DEFAULT_YAML)
    assert cfg.system.effective_alpha() == pytest.approx(0.15)  # A100 SXM


def test_alpha_override():
    cfg = EsimConfig(system=SystemConfig(alpha=0.3))
    assert cfg.system.effective_alpha() == pytest.approx(0.3)


def test_gpu_lib_complete():
    assert set(GPU_POWER_LIB) == {"A100_SXM", "A100_PCIe", "H100_SXM",
                                  "H100_PCIe", "L40S"}
    for spec in GPU_POWER_LIB.values():
        assert 0.0 < spec["alpha"] < 1.0


def test_unknown_yaml_key_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("system:\n  n_workers: 8\n  bogus_key: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="bogus_key"):
        EsimConfig.from_yaml(str(p))


def test_unknown_section_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("bogus_section:\n  a: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="bogus_section"):
        EsimConfig.from_yaml(str(p))


def test_invalid_alpha_rejected():
    with pytest.raises(ConfigError):
        EsimConfig(system=SystemConfig(alpha=1.5))


def test_invalid_strategy_rejected():
    from config.schemas import PlacementConfig
    with pytest.raises(ConfigError, match="未知放置策略"):
        EsimConfig(placement=PlacementConfig(strategy="bogus"))


def test_to_dict_has_effective_alpha():
    d = EsimConfig.from_yaml(DEFAULT_YAML).to_dict()
    assert d["system"]["effective_alpha"] == pytest.approx(0.15)
