# -*- coding: utf-8 -*-
"""配置模型：YAML 加载 + dataclass 校验（未知键报错、类型/范围检查）。

设计原则：
- 全部超参数集中管理（超参数扰动分析的前瞻需求：任何参数可被实验脚本覆盖）
- 冻结配置（frozen=True）：运行期不可变，校验安全
- validate() 在构造时执行：非法参数启动即报错
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Dict, Optional

import yaml

# GPU 功耗库
GPU_POWER_LIB: Dict[str, dict] = {
    "A100_SXM":  {"tdp_w": 400, "idle_w": 60.0, "alpha": 0.150, "source": "表1 官方+实测"},
    "A100_PCIe": {"tdp_w": 300, "idle_w": 45.0, "alpha": 0.150, "source": "表1 外推(附录)"},
    "H100_SXM":  {"tdp_w": 700, "idle_w": 85.0, "alpha": 0.121, "source": "表1 DynamoLLM"},
    "H100_PCIe": {"tdp_w": 350, "idle_w": 45.0, "alpha": 0.129, "source": "表1 外推(附录)"},
    "L40S":      {"tdp_w": 350, "idle_w": 35.0, "alpha": 0.100, "source": "表1 Ada外推(附录)"},
}

# 唤醒/加载中位
WAKE_MEDIAN_LORA = 4.4      # LoRA 更新中位
WAKE_MEDIAN_PIPE = 8.5      # 流水线更新中位
WAKE_MEDIAN_BASE = 22.7     # 基座模型加载中位

# 放置策略与供给模式白名单
PLACEMENT_STRATEGIES = {"fcfs", "rr", "random", "mincomp", "greedy", "energy", "dvfs"}
SUPPLY_MODES = {"threshold", "ewma", "none"}
WAKE_MODES = {"typed", "fixed"}


class ConfigError(ValueError):
    """配置校验失败。"""


@dataclass(frozen=True)
class SystemConfig:
    n_workers: int = 32
    gpu: str = "A100_SXM"
    alpha: Optional[float] = None       # 显式覆盖（None = 取 GPU 库）
    slo: float = 69.0                   # SLO（秒，p95 执行时间）
    cap: float = 1.0                    # worker 服务容量（归一化）
    seed: int = 42

    def effective_alpha(self) -> float:
        if self.alpha is not None:
            return self.alpha
        if self.gpu not in GPU_POWER_LIB:
            raise ConfigError(f"未知 GPU 型号 {self.gpu}，可用 {sorted(GPU_POWER_LIB)}")
        return GPU_POWER_LIB[self.gpu]["alpha"]


@dataclass(frozen=True)
class SupplyConfig:
    mode: str = "threshold"             # threshold | ewma | none
    idle_sleep_s: float = 300.0         # θ：连续空闲休眠阈值
    ewma_beta: float = 0.3              # EWMA 平滑系数
    supply_margin: float = 1.2          # EWMA 供给余量
    delay_sleep_s: float = 10.0         # Part B 延迟休眠（秒）
    wake_mode: str = "typed"            # typed（按模型类型中位）| fixed
    wake_median_s: float = 8.5          # fixed 模式统一中位


@dataclass(frozen=True)
class PlacementConfig:
    strategy: str = "energy"            # fcfs | rr | random | mincomp | greedy | energy | dvfs
    affinity: bool = False              # fcfs/dvfs 是否模型亲和
    enforce_slo: bool = True            # energy 是否强制 SLO 可行性（False = 贪心打包）
    f_min: float = 0.5                  # DVFS 最低频率倍率


@dataclass(frozen=True)
class BudgetConfig:
    """违约预算控制器参数。"""

    v_target: float = 0.20              # 违约预算（比例，用户输入）
    theta_init: float = 300.0           # 控制器 θ 初值（= 供给默认 300s）
    theta_min: float = 60.0             # θ 下限（激进档极限）
    theta_max: float = 900.0            # θ 上限（保守档极限）
    window_s: float = 300.0             # BUDGET_WINDOW：控制窗口（秒）
    k_up: float = 1.2                   # 违约超标 → θ×1.2（保守）
    k_down: float = 0.9                 # 违约低于预算 → θ×0.9（激进）
    deadband: float = 0.10              # 死区：±10%·V_target 内不调整
    min_samples: int = 100              # 最小样本：完成数不足跨窗口累积（稀疏负载自适应）


@dataclass(frozen=True)
class PredictConfig:
    top_k_models: int = 20              # top-k 模型单独编码，其余合并 OTHER
    lut_fallback_mean_s: float = 28.7   # LUT 缺失回退（全样本均值）
    noise_sigma: float = 0.0            # 预测噪声 σ（相对 LUT 值的高斯噪声，秒）
    rf_frac: float = 0.8                # 随机森林训练集比例
    rf_seed: int = 42
    slow_threshold_s: float = 33.0      # 慢请求阈值


@dataclass(frozen=True)
class DataConfig:
    raw_dir: str = "../data/raw"        # 相对 esim 包根


@dataclass(frozen=True)
class EsimConfig:
    system: SystemConfig = field(default_factory=SystemConfig)
    supply: SupplyConfig = field(default_factory=SupplyConfig)
    placement: PlacementConfig = field(default_factory=PlacementConfig)
    predict: PredictConfig = field(default_factory=PredictConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    data: DataConfig = field(default_factory=DataConfig)

    def __post_init__(self) -> None:
        self.validate()

    # ---------- 校验 ----------
    def validate(self) -> None:
        if self.system.n_workers <= 0:
            raise ConfigError(f"n_workers 必须为正整数，got {self.system.n_workers}")
        a = self.system.effective_alpha()
        if not (0.0 < a < 1.0):
            raise ConfigError(f"alpha 必须在 (0,1)，got {a}")
        if self.system.slo <= 0:
            raise ConfigError(f"slo 必须为正，got {self.system.slo}")
        if not (0.0 < self.system.cap <= 1e6):
            raise ConfigError(f"cap 必须为正，got {self.system.cap}")
        if self.supply.idle_sleep_s < 0:
            raise ConfigError(f"idle_sleep_s 必须 >=0，got {self.supply.idle_sleep_s}")
        if not (0.0 < self.supply.ewma_beta <= 1.0):
            raise ConfigError(f"ewma_beta 必须在 (0,1]，got {self.supply.ewma_beta}")
        if self.supply.supply_margin < 1.0:
            raise ConfigError(f"supply_margin 必须 >=1，got {self.supply.supply_margin}")
        if self.supply.mode not in SUPPLY_MODES:
            raise ConfigError(f"未知供给模式 {self.supply.mode}，可用 {sorted(SUPPLY_MODES)}")
        if self.supply.wake_mode not in WAKE_MODES:
            raise ConfigError(f"未知唤醒模式 {self.supply.wake_mode}，可用 {sorted(WAKE_MODES)}")
        if self.placement.strategy not in PLACEMENT_STRATEGIES:
            raise ConfigError(f"未知放置策略 {self.placement.strategy}，可用 {sorted(PLACEMENT_STRATEGIES)}")
        if not (0.0 < self.placement.f_min <= 1.0):
            raise ConfigError(f"f_min 必须在 (0,1]，got {self.placement.f_min}")
        if self.predict.top_k_models < 1:
            raise ConfigError(f"top_k_models 必须 >=1，got {self.predict.top_k_models}")
        if self.predict.noise_sigma < 0:
            raise ConfigError(f"noise_sigma 必须 >=0，got {self.predict.noise_sigma}")
        if not (0.0 < self.predict.rf_frac < 1.0):
            raise ConfigError(f"rf_frac 必须在 (0,1)，got {self.predict.rf_frac}")
        b = self.budget
        if not (0.0 < b.v_target <= 1.0):
            raise ConfigError(f"budget.v_target 必须在 (0,1]，got {b.v_target}")
        if not (0.0 < b.theta_min <= b.theta_init <= b.theta_max):
            raise ConfigError("budget 需满足 0 < theta_min <= theta_init <= theta_max")
        if b.window_s <= 0:
            raise ConfigError(f"budget.window_s 必须为正，got {b.window_s}")
        if not (0.0 < b.k_down <= 1.0 <= b.k_up):
            raise ConfigError(f"budget 需满足 0 < k_down <= 1 <= k_up，got {b.k_down}/{b.k_up}")
        if not (0.0 <= b.deadband < 1.0):
            raise ConfigError(f"budget.deadband 必须在 [0,1)，got {b.deadband}")
        if b.min_samples < 1:
            raise ConfigError(f"budget.min_samples 必须 >=1，got {b.min_samples}")

    # ---------- 工厂 ----------
    @classmethod
    def from_yaml(cls, path: str) -> "EsimConfig":
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        _reject_unknown_keys(raw, {"system", "supply", "placement", "predict", "budget", "data"})
        kwargs = {}
        for section, cfg_cls in [("system", SystemConfig), ("supply", SupplyConfig),
                                 ("placement", PlacementConfig), ("predict", PredictConfig),
                                 ("budget", BudgetConfig), ("data", DataConfig)]:
            if section in raw:
                section_raw = raw[section]
                _reject_unknown_keys(section_raw, {f.name for f in dataclasses.fields(cfg_cls)})
                kwargs[section] = cfg_cls(**section_raw)
        return cls(**kwargs)

    def to_dict(self) -> dict:
        """生效参数全量导出。"""
        return {
            "system": dataclasses.asdict(self.system) | {"effective_alpha": self.system.effective_alpha()},
            "supply": dataclasses.asdict(self.supply),
            "placement": dataclasses.asdict(self.placement),
            "predict": dataclasses.asdict(self.predict),
            "budget": dataclasses.asdict(self.budget),
            "data": dataclasses.asdict(self.data),
        }


def _reject_unknown_keys(raw: dict, allowed: set) -> None:
    unknown = set(raw) - allowed
    if unknown:
        raise ConfigError(f"未知配置键 {sorted(unknown)}，允许 {sorted(allowed)}")
