# -*- coding: utf-8 -*-
"""违约预算控制器。

用户输入违约预算 V_target（如 20%），控制器以 BUDGET_WINDOW=300s 窗口闭环
调节两个旋钮：供给层休眠阈值 θ 与调度器放置模式（conservative/normal/
aggressive），使实际决策口径违约率收敛到预算以内，同时最小化能耗。

控制律：
- error = v_actual − V_target（每窗口实际违约率与预算偏差）
- error >  10%·V_target → θ ×1.2（保守：少休眠多活跃，压违约），模式=conservative
- error < −10%·V_target → θ ×0.9（激进：多休眠省能），模式=aggressive
- 死区内 → 模式=normal（旋钮保持）

θ 限幅 [THETA_MIN, THETA_MAX]（默认 60~900s）；空窗口（无完成请求）
不调整。稀疏负载自适应：本数据集 23 天仅 2.7 万请求，固定 300s 窗口
仅 ~4 请求/窗，违约率统计噪声巨大——控制器按设计语义每 window_s 检查，
但完成数不足 min_samples（默认 100）时跨窗口累积统计，样本充足才结算
调整（等价于自适应窗口：稀疏期窗口自然拉长，密集期贴近 300s）。
trace 记录每窗口 θ/模式/违约率/能耗增量 → controller_trace.json
。
"""
from __future__ import annotations

from typing import Any, Dict, List


class BudgetController:
    """PID 式违约预算控制器（比例增益 1.2/0.9，死区 ±10%·V_target）。"""

    def __init__(self, v_target: float, *, theta_init: float = 300.0,
                 theta_min: float = 60.0, theta_max: float = 900.0,
                 window_s: float = 300.0, k_up: float = 1.2,
                 k_down: float = 0.9, deadband: float = 0.10,
                 min_samples: int = 100) -> None:
        if not (0.0 < v_target <= 1.0):
            raise ValueError(f"v_target 必须在 (0,1]，got {v_target}")
        if not (0.0 < theta_min <= theta_init <= theta_max):
            raise ValueError("需满足 0 < theta_min <= theta_init <= theta_max")
        if min_samples < 1:
            raise ValueError(f"min_samples 必须 >=1，got {min_samples}")
        self.v_target = v_target
        self.theta = theta_init
        self.theta_init = theta_init
        self.theta_min = theta_min
        self.theta_max = theta_max
        self.window_s = window_s
        self.k_up = k_up
        self.k_down = k_down
        self.deadband = deadband
        self.min_samples = min_samples
        self.mode = "normal"
        self.trace: List[Dict[str, Any]] = []
        self.energy_cum = 0.0
        # 稀疏负载累积统计（样本不足跨窗口累积，够才结算）
        self._acc_t0 = 0.0
        self._acc_t1 = 0.0
        self._acc_completed = 0
        self._acc_viol_dec = 0
        self._acc_viol_true = 0
        self._acc_energy = 0.0

    def reset(self) -> None:
        """重跑前复位（θ 回初始值、清空轨迹与累计能耗）。"""
        self.theta = self.theta_init
        self.mode = "normal"
        self.trace = []
        self.energy_cum = 0.0
        self._acc_t0 = self._acc_t1 = 0.0
        self._acc_completed = self._acc_viol_dec = self._acc_viol_true = 0
        self._acc_energy = 0.0

    def on_window(self, win_idx: int, t_start: float, t_end: float,
                  n_completed: int, n_viol_dec: int, n_viol_true: int,
                  energy_delta: float, engine: Any) -> None:
        """引擎窗口回调：累积统计 → 样本充足才结算调整 θ/模式。

        engine 提供 set_sleep_threshold(θ)（供给层旋钮）与 scheduler.set_mode
        （调度层旋钮）；累积样本不足 min_samples 时只记录不调整（稀疏负载
        下窗口自然拉长，保证统计显著性）。"""
        self.energy_cum += energy_delta
        if self._acc_completed == 0:
            self._acc_t0 = t_start
        self._acc_t1 = t_end
        self._acc_completed += n_completed
        self._acc_viol_dec += n_viol_dec
        self._acc_viol_true += n_viol_true
        self._acc_energy += energy_delta
        if self._acc_completed < self.min_samples:
            # 样本不足：只记录观察（不调整，θ/模式保持）
            self.trace.append({
                "win": win_idx, "t_start": round(t_start, 1),
                "t_end": round(t_end, 1), "n_completed": n_completed,
                "n_viol_dec": n_viol_dec, "n_viol_true": n_viol_true,
                "acc_completed": self._acc_completed,
                "settle": False, "theta": round(self.theta, 1),
                "mode": self.mode, "energy_delta": round(energy_delta, 1),
                "energy_cum": round(self.energy_cum, 1)})
            return
        # 样本充足：结算累积窗口，调整旋钮
        v_actual = self._acc_viol_dec / self._acc_completed
        error = v_actual - self.v_target
        if error > self.deadband * self.v_target:
            self.theta = min(self.theta * self.k_up, self.theta_max)
            self.mode = "conservative"
        elif error < -self.deadband * self.v_target:
            self.theta = max(self.theta * self.k_down, self.theta_min)
            self.mode = "aggressive"
        else:
            self.mode = "normal"
        engine.set_sleep_threshold(self.theta)
        engine.scheduler.set_mode(self.mode)
        self.trace.append({
            "win": win_idx, "t_start": round(self._acc_t0, 1),
            "t_end": round(self._acc_t1, 1),
            "n_completed": self._acc_completed,
            "n_viol_dec": self._acc_viol_dec,
            "n_viol_true": self._acc_viol_true,
            "v_actual_dec_pct": round(100.0 * v_actual, 2),
            "acc_completed": self._acc_completed, "settle": True,
            "theta": round(self.theta, 1),
            "mode": self.mode,
            "theta_after": round(self.theta, 1),
            "mode_after": self.mode,
            "energy_delta": round(self._acc_energy, 1),
            "energy_cum": round(self.energy_cum, 1)})
        # 重置累积（θ 已更新；trace 中 theta 记录的是调整后值）
        self._acc_t0 = self._acc_t1 = 0.0
        self._acc_completed = self._acc_viol_dec = self._acc_viol_true = 0
        self._acc_energy = 0.0

    def summary(self) -> Dict[str, Any]:
        """收敛摘要：窗口数、θ 终值、平均违约率、累计能耗。"""
        obs = [r for r in self.trace if r["n_completed"] > 0]
        n_comp = sum(r["n_completed"] for r in obs)
        n_viol = sum(r["n_viol_dec"] for r in obs)
        return {
            "v_target_pct": round(100.0 * self.v_target, 2),
            "n_windows": len(self.trace),
            "n_settles": sum(1 for r in self.trace if r.get("settle")),
            "theta_final": round(self.theta, 1),
            "mode_final": self.mode,
            "viol_dec_achieved_pct": round(100.0 * n_viol / n_comp, 2)
            if n_comp else 0.0,
            "energy_cum": round(self.energy_cum, 1),
        }
