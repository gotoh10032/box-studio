# -*- coding: utf-8 -*-
"""数据集配置：根目录、类别表、划分比例。首次扫描时自动推断类别 id。"""
from __future__ import annotations

import json
from pathlib import Path

from .paths import CONFIG_PATH, DEFAULT_ROOT, ensure_dirs


def default_config() -> dict:
    return {
        "root": DEFAULT_ROOT,
        "label_dir": "labels_clean",   # 首选工作标签目录；不存在时回落到 labels
        "classes": [],                 # [{"id":0,"name":"object","dir":"object"}]
        "split": {"train": 0.8, "val": 0.1, "test": 0.1, "seed": 42},
    }


def load() -> dict:
    ensure_dirs()
    if CONFIG_PATH.exists():
        try:
            cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            cfg = default_config()
    else:
        cfg = default_config()
    base = default_config()
    for k, v in base.items():
        cfg.setdefault(k, v)
    return cfg


def save(cfg: dict) -> None:
    ensure_dirs()
    CONFIG_PATH.write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def root_path(cfg: dict) -> Path:
    return Path(cfg["root"])
