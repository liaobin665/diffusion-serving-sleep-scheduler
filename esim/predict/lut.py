# -*- coding: utf-8 -*-
"""LUT（查表）构建与查询。

口径：LUT 键 = model_id（top20+OTHER=21 类）；
  文字"21 个模型类别×请求类型"中 request_type 维度在实现中为空
（与旧 energy_lut.csv 一致）——记为口径差异。
画像值 = per-model 期望执行时间（均值）；最大偏置 = max|p95 − mean|
。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LutEntry:
    """单个模型画像。"""
    model_id: str
    n: int
    mean_s: float          # 期望执行时间（LUT 查询值）
    std_s: float
    p90_s: float
    p95_s: float
    mean_pred_s: Optional[float] = None   # RF 预测均值

    @property
    def pred_bias_s(self) -> float:
        """预测偏置：|mean_actual − mean_pred|。"""
        if self.mean_pred_s is None:
            return 0.0
        return abs(self.mean_s - self.mean_pred_s)

    @property
    def p95_gap_s(self) -> float:
        """模型内 p95 与均值之差。"""
        return self.p95_s - self.mean_s


class Lut:
    """O(1) 查表：model_id → 期望执行时间（秒）。"""

    def __init__(self, entries: Dict[str, LutEntry], fallback_s: float):
        self._entries = entries
        self.fallback_s = fallback_s

    def lookup(self, model_id: str) -> float:
        """查询期望执行时间；未知模型回退 fallback。"""
        e = self._entries.get(model_id)
        return e.mean_s if e is not None else self.fallback_s

    def entries(self) -> Dict[str, LutEntry]:
        return dict(self._entries)

    @property
    def max_bias_s(self) -> float:
        """最大偏置。"""
        return max((e.pred_bias_s for e in self._entries.values()), default=0.0)

    @property
    def max_p95_gap_s(self) -> float:
        """模型内 p95−mean 的最大值。"""
        return max((e.p95_gap_s for e in self._entries.values()), default=0.0)

    @property
    def n_entries(self) -> int:
        return len(self._entries)

    def to_records(self) -> list:
        rec = []
        for e in self._entries.values():
            r = {"model_id": e.model_id, "n": e.n, "mean_s": round(e.mean_s, 2),
                 "std_s": round(e.std_s, 2), "p90_s": round(e.p90_s, 2),
                 "p95_s": round(e.p95_s, 2)}
            if e.mean_pred_s is not None:
                r["mean_pred_s"] = round(e.mean_pred_s, 2)
                r["pred_bias_s"] = round(e.pred_bias_s, 2)
            rec.append(r)
        return rec


def build_lut(df: pd.DataFrame, pred: Optional[np.ndarray] = None,
              fallback_s: float = 28.7) -> Lut:
    """从请求表构建 per-model LUT（按 model_id_clean 分组取均值）。

    pred: 与 df 行对齐的预测执行时间数组（可选；提供后计算预测偏置）。
    """
    entries: Dict[str, LutEntry] = {}
    pred_s = (pd.Series(np.asarray(pred), index=df.index)
              if pred is not None else None)
    for mid, g in df.groupby("model_id_clean"):
        e = g["exec_time_seconds"]
        mean_pred = None
        if pred_s is not None:
            mean_pred = float(pred_s.loc[g.index].mean())
        entries[str(mid)] = LutEntry(
            model_id=str(mid), n=int(len(g)),
            mean_s=float(e.mean()), std_s=float(e.std()),
            p90_s=float(np.percentile(e, 90)), p95_s=float(np.percentile(e, 95)),
            mean_pred_s=mean_pred)
    return Lut(entries, fallback_s=fallback_s)
