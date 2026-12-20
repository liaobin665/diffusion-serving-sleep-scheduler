# -*- coding: utf-8 -*-
"""pytest 根路径配置：确保可 import esim 包（无需安装）。"""
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))
