# -*- coding: utf-8 -*-
"""全局路径与常量。所有中间产物都落在 app/ 下，绝不写数据集目录以外的位置。"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = APP_DIR / "data"
BACKUP_DIR = DATA_DIR / "backups"
DB_DIR = DATA_DIR / "db"
LEGACY_DB_PATH = DATA_DIR / "index.sqlite"
DB_PATH = LEGACY_DB_PATH          # 兼容旧引用；实际使用 db_path_for(root)
CONFIG_PATH = DATA_DIR / "config.json"
WEB_DIR = APP_DIR / "web"

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMG_DIR_NAMES = ("images", "image", "Images", "JPEGImages")
LABEL_DIR_NAMES = ("labels_clean", "labels", "Labels")

DEFAULT_ROOT = ""

# 类别配色：id -> (边框色, 浅底色)
PALETTE = [
    ("#E4572E", "#FDE9E3"),
    ("#6C4AB6", "#EEE8FA"),
    ("#2E86AB", "#E3F0F7"),
    ("#C98A1B", "#FBF0DB"),
    ("#2A9D8F", "#DFF4F1"),
    ("#6B7C8C", "#EAEEF2"),
    ("#C2185B", "#FBE4EC"),
    ("#4C6B22", "#ECF3DF"),
]


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    DB_DIR.mkdir(parents=True, exist_ok=True)


def _safe_name(name: str) -> str:
    s = re.sub(r"[^\w\-]+", "_", name, flags=re.UNICODE).strip("_")
    return (s or "dataset")[:40]


def db_path_for(root: str) -> Path:
    """每个数据集一个索引库：切换数据集互不干扰，排除标记各自保留。"""
    p = Path(str(root)).expanduser()
    try:
        key = str(p.resolve()).lower()
    except OSError:
        key = str(p).lower()
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()[:8]
    return DB_DIR / f"{_safe_name(p.name)}_{digest}.sqlite"
