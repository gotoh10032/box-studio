# -*- coding: utf-8 -*-
"""导出为标准 YOLO 训练结构：

    <out>/
      images/{train,val,test}/<cls>__<stem>.jpg
      labels/{train,val,test}/<cls>__<stem>.txt
      data.yaml

标签内容一律从索引重建，因此畸形行会被自然丢弃，导出的必是干净数据。
图片优先尝试硬链接（同盘瞬间完成），跨盘自动回退为复制。
"""
from __future__ import annotations

import json
import os
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

from . import config, store
from .paths import APP_DIR
from .yolo_io import format_boxes


def _slug(name: str) -> str:
    s = re.sub(r"[^\w\-]+", "_", name, flags=re.UNICODE).strip("_")
    return s or "cls"


def _split_dataset(rows: list[dict], ratio: dict, seed: int) -> dict[str, list[dict]]:
    """按类别分层随机划分，保证各类在三个子集里的比例一致。"""
    rng = random.Random(seed)
    by_cls: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_cls[r["cls"]].append(r)

    out: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for cls, items in by_cls.items():
        items = items[:]
        rng.shuffle(items)
        n = len(items)
        n_val = max(1, int(round(n * ratio.get("val", 0.1)))) if n >= 3 else 0
        n_test = max(1, int(round(n * ratio.get("test", 0.1)))) if n >= 3 else 0
        n_train = n - n_val - n_test
        if n_train < 1:  # 样本过少时全部给 train
            out["train"] += items
            continue
        out["train"] += items[:n_train]
        out["val"] += items[n_train:n_train + n_val]
        out["test"] += items[n_train + n_val:]
    return out


def export(out_dir: str = "", ratio: dict | None = None, include_empty: bool = True,
           link: bool = True, log=print) -> dict:
    cfg = config.load()
    ratio = ratio or cfg.get("split", {"train": 0.8, "val": 0.1, "test": 0.1, "seed": 42})
    out = Path(out_dir) if out_dir else APP_DIR / "output" / "yolo_dataset"
    out = out.resolve()

    conn = store.connect()
    rows = [dict(r) for r in conn.execute(
        "SELECT id,cls,split,stem,img_path,n_boxes,ids FROM images "
        "WHERE excluded=0 ORDER BY cls,split,id")]
    skipped = conn.execute(
        "SELECT COUNT(*) n FROM images WHERE excluded=1").fetchone()["n"]
    skipped_boxes = conn.execute(
        "SELECT COALESCE(SUM(n_boxes),0) n FROM images WHERE excluded=1").fetchone()["n"]
    if not include_empty:
        rows = [r for r in rows if r["n_boxes"] > 0]
    if not rows:
        raise ValueError("可用图片为 0（可能全部被标记排除了），请先恢复部分图片")

    classes = sorted(cfg.get("classes", []), key=lambda c: c["id"])
    if not classes:
        raise ValueError("未配置类别，请先扫描数据集")
    id_to_name = {c["id"]: c["name"] for c in classes}
    max_id = max(id_to_name)

    # 原始数据自带 train/val/test 时保留原划分，否则按类别分层随机划分
    if all(r["split"] for r in rows):
        splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
        for r in rows:
            sub = r["split"] if r["split"] in splits else "train"
            splits[sub].append(r)
    else:
        splits = _split_dataset(rows, ratio, int(ratio.get("seed", 42)))

    # 文件名前缀：类别目录格式用目录名，其余格式用数据集名，避免同名冲突
    fallback = _slug(Path(str(cfg.get("root", ""))).name or "img")
    used_keys: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}

    # 一次性载入所有框，避免逐图查询
    all_boxes: dict[int, list[tuple]] = defaultdict(list)
    for b in conn.execute(
            "SELECT image_id,cid,cx,cy,bw,bh FROM boxes ORDER BY image_id,idx"):
        all_boxes[b["image_id"]].append((b["cid"], b["cx"], b["cy"], b["bw"], b["bh"]))

    for sub in ("train", "val", "test"):
        (out / "images" / sub).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sub).mkdir(parents=True, exist_ok=True)

    stats = {s: {"images": 0, "boxes": 0, "linked": 0, "copied": 0} for s in splits}

    for sub, items in splits.items():
        for r in items:
            base = f"{_slug(r['cls']) if r['cls'] else fallback}__{r['stem']}"
            key = base
            n = 2
            while key in used_keys[sub]:       # 不同目录下可能出现同名文件
                key = f"{base}_{n}"
                n += 1
            used_keys[sub].add(key)
            src = Path(r["img_path"])
            if not src.exists():
                continue
            dst = out / "images" / sub / (key + src.suffix.lower())
            try:
                if link and not dst.exists():
                    os.link(src, dst)
                    stats[sub]["linked"] += 1
                elif not dst.exists():
                    shutil.copy2(src, dst)
                    stats[sub]["copied"] += 1
            except OSError:
                shutil.copy2(src, dst)
                stats[sub]["copied"] += 1

            boxes = all_boxes.get(r["id"], [])
            (out / "labels" / sub / (key + ".txt")).write_text(
                format_boxes(boxes), encoding="utf-8")
            stats[sub]["images"] += 1
            stats[sub]["boxes"] += len(boxes)

    names = "\n".join(f"  {i}: {id_to_name.get(i, f'class_{i}')}" for i in range(max_id + 1))
    yaml_text = (
        "# 由数据集处理工具自动生成\n"
        f"path: {out.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"nc: {max_id + 1}\n"
        "names:\n" + names + "\n"
    )
    (out / "data.yaml").write_text(yaml_text, encoding="utf-8")

    summary = {
        "ok": True,
        "out_dir": str(out),
        "splits": stats,
        "classes": {str(c["id"]): c["name"] for c in classes},
        "total_images": sum(s["images"] for s in stats.values()),
        "total_boxes": sum(s["boxes"] for s in stats.values()),
        "excluded_images": skipped,
        "excluded_boxes": skipped_boxes,
        "data_yaml": str(out / "data.yaml"),
    }
    (out / "export_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[export] {summary['total_images']} 张图 → {out}")
    return summary
