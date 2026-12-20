# -*- coding: utf-8 -*-
"""数据加载层：请求级/pod级/延迟数据 → 领域对象。

清洗口径：
- 请求：exec_time_seconds > 0（26,793 条；status 不过滤）
- model_id：checkpoint_model_version_id，top-k 单独编码 + 其余 OTHER（21 类）
- 延迟文件 value 为毫秒 → 秒
- pod duty cycle value 为百分比利用率（0~100）
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..core.types import Request
from ..power.model import wake_kind_for_request  # noqa: F401  (re-export)

# 列名常量（原始 CSV）
COL_TIME = "gmt_create"
COL_TYPE = "predict_type"
COL_EXEC = "exec_time_seconds"
COL_GROUP = "groupId"
COL_PROMPT = "prompt_length"
COL_NEG_PROMPT = "negative_prompt_length"
COL_IMAGES = "num_images_per_prompt"
COL_STEPS = "num_inference_steps"
COL_MODEL = "checkpoint_model_version_id"
COL_LORA = "num_lora"
COL_STATUS = "predict_status"

FEATURE_COLS = [COL_PROMPT, COL_IMAGES, COL_STEPS, COL_LORA]


def raw_path(raw_dir: str) -> Path:
    """将配置中的 raw_dir 解析为绝对路径（相对 esim 包根）。"""
    p = Path(raw_dir)
    if not p.is_absolute():
        p = Path(__file__).resolve().parents[2] / raw_dir
    return p


def load_request_table(raw_dir: str, min_exec: float = 0.0) -> pd.DataFrame:
    """加载请求级遥测并清洗（exec>0；model_id 派生 top-k+OTHER）。

    返回 DataFrame（保留原始列 + model_id_clean / request_type_clean / t_sec）。
    """
    path = raw_path(raw_dir) / "lora_request_trace.csv"
    df = pd.read_csv(path)
    df = df[df[COL_EXEC] > min_exec].copy()
    # 排序（到达顺序即调度顺序）
    df = df.sort_values(COL_TIME).reset_index(drop=True)
    # 类别字段
    df["request_type_clean"] = df[COL_TYPE].astype(str)
    df["model_id_raw"] = df[COL_MODEL].astype(str)
    df["num_lora_filled"] = df[COL_LORA].fillna(0.0)
    df["num_images_filled"] = df[COL_IMAGES].fillna(1.0)
    df["prompt_filled"] = df[COL_PROMPT].fillna(0.0)
    df["steps_filled"] = df[COL_STEPS].fillna(30.0)
    # 时间归一化（相对首条，秒）
    t0 = pd.to_datetime(df[COL_TIME])
    df["t_sec"] = (t0 - t0.iloc[0]).dt.total_seconds()
    return df


def derive_model_ids(df: pd.DataFrame, top_k: int = 20) -> pd.DataFrame:
    """model_id 派生：top-k 按请求数排序单独编码，其余合并 OTHER。"""
    top = df["model_id_raw"].value_counts().head(top_k).index
    df = df.copy()
    df["model_id_clean"] = df["model_id_raw"].where(df["model_id_raw"].isin(top), "OTHER")
    return df


def build_requests(df: pd.DataFrame, predict: Optional[Dict[str, float]] = None) -> List[Request]:
    """DataFrame → Request 列表（exec_pred 由 predict 字典 model_id→预测值填充，可选）。"""
    reqs: List[Request] = []
    for i, row in df.iterrows():
        e_true = float(row[COL_EXEC])
        e_pred = None
        if predict is not None:
            e_pred = float(predict.get(row["model_id_clean"],
                                       predict.get("__fallback__", e_true)))
        reqs.append(Request(
            idx=i,
            t=float(row["t_sec"]),
            model_id=row["model_id_clean"],
            request_type=row["request_type_clean"],
            exec_true=e_true,
            exec_pred=e_pred,
            wake_kind=wake_kind_for_request(float(row.get("num_lora_filled", 0.0))),
            group_id=str(row.get(COL_GROUP, "")),
            features={
                "prompt_length": float(row["prompt_filled"]),
                "num_images_per_prompt": float(row["num_images_filled"]),
                "num_inference_steps": float(row["steps_filled"]),
                "num_lora": float(row["num_lora_filled"]),
            },
        ))
    return reqs


def load_requests(raw_dir: str, top_k: int = 20,
                  predict: Optional[Dict[str, float]] = None) -> List[Request]:
    """一站式：加载 + 清洗 + model_id 派生 + 构建 Request 流（主实验入口）。"""
    df = load_request_table(raw_dir)
    df = derive_model_ids(df, top_k=top_k)
    return build_requests(df, predict=predict)


def load_pod_duty(raw_dir: str) -> pd.Series:
    """pod 级利用率 → 分钟级"GPU 等效负载"序列（Part B 供给模拟）。

    口径（/）：143 pod 分钟级利用率，等效负载均值 8.08、峰值 49.22。
    每分钟负载 = Σ(util/100)，即该分钟内所有 pod 的 GPU 等效并发数。
    """
    path = raw_path(raw_dir) / "pod_gpu_duty_cycle_anon.csv"
    df = pd.read_csv(path)
    df["minute"] = (df["timestamp_anon"] // 60).astype(np.int64)
    s = df.groupby("minute")["value"].sum() / 100.0
    s.index = (s.index - s.index.min()).astype(float) * 60.0  # 相对分钟起点，秒
    return s


def load_pod_memory(raw_dir: str) -> pd.Series:
    """pod 显存遥测（字节 → GB，分钟级，可选）。"""
    path = raw_path(raw_dir) / "pod_gpu_memory_used_bytes_anon.csv"
    df = pd.read_csv(path)
    df["minute"] = (df["timestamp_anon"] // 60).astype(np.int64)
    s = df.groupby("minute")["value"].median() / 1e9
    return s


def load_latency_medians(raw_dir: str) -> Dict[str, float]:
    """三类模型加载延迟实测中位（毫秒 → 秒）。

    返回 {"lora": 4.38, "pipeline": 8.45, "base": 22.72}。
    """
    files = {
        "lora": "lora_update_latency_anon.csv",
        "pipeline": "pipeline_update_latency_anon.csv",
        "base": "basemodel_update_latency_anon.csv",
    }
    med = {}
    for kind, fname in files.items():
        df = pd.read_csv(raw_path(raw_dir) / fname)
        med[kind] = float(df["value"].median() / 1000.0)
    return med
