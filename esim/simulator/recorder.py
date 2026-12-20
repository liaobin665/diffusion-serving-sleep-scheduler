# -*- coding: utf-8 -*-
"""校验输出（计划决策 6）：每 run 落盘 requests/workers/ledger/config。"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List

import pandas as pd


def save_run(run_dir: str, *, name: str, config_dict: Dict[str, Any],
             req_records: List[Dict[str, Any]], active_history: List,
             ledger_breakdown: Dict[str, float], summary: Dict[str, Any],
             worker_time: List[Dict[str, Any]]) -> str:
    """保存一次模拟运行的校验产物，返回 run 目录。"""
    os.makedirs(run_dir, exist_ok=True)
    # 请求级
    pd.DataFrame(req_records).to_csv(
        os.path.join(run_dir, f"{name}_requests.csv"), index=False, encoding="utf-8")
    # worker 状态时间明细
    pd.DataFrame(worker_time).to_csv(
        os.path.join(run_dir, f"{name}_workers.csv"), index=False, encoding="utf-8")
    # 能耗账本 + 汇总
    with open(os.path.join(run_dir, f"{name}_ledger.json"), "w", encoding="utf-8") as fh:
        json.dump({"breakdown": ledger_breakdown, "summary": summary},
                  fh, indent=2, ensure_ascii=False)
    # 生效配置
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(config_dict, fh, indent=2, ensure_ascii=False)
    return run_dir
