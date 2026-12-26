# -*- coding: utf-8 -*-
"""扫描数据集 → 建立 SQLite 索引。

格式识别与逐条读取交给 formats.py，本模块只负责：
1. 组装统一的行（类别、划分、框数、脏行、跨类数）；
2. 补读缺失的图片宽高（只读文件头，多线程）；
3. 写库并记录本次扫描的格式与能力（是否可写）。

「跨类污染」只对「一类一个目录」的数据集有意义：目录的类别 id 记在
expect_id 上，与它不符的框计入 cross_boxes。其余格式 expect_id = -1，
不做这个判断。
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import config, formats, store
from .imgmeta import image_size


def scan(cfg: dict, log=print) -> dict:
    t0 = time.time()
    root = Path(cfg["root"])
    if not root.is_dir():
        raise FileNotFoundError(f"数据集根目录不存在：{root}")

    res = formats.scan_dataset(root, cfg, log)
    entries = res["entries"]
    if not entries:
        raise ValueError(f"{root} 下没有读到任何图片，请确认目录结构")
    classes = res["classes"]

    # ---------- 补读宽高 ----------
    need = [i for i, e in enumerate(entries) if not (e.get("w") and e.get("h"))]
    if need:
        def size_of(i: int):
            return image_size(Path(entries[i]["img_path"]))
        with ThreadPoolExecutor(max_workers=16) as ex:
            sizes = list(ex.map(size_of, need))
        for i, wh in zip(need, sizes):
            entries[i]["w"], entries[i]["h"] = wh if wh else (0, 0)

    # ---------- 组装行 ----------
    fmt = res["format"]
    rows = []
    for i, e in enumerate(entries, 1):
        expect = e.get("expect_id", -1)
        boxes = e["boxes"]
        cross = sum(1 for b in boxes if expect >= 0 and b[0] != expect)
        rows.append({
            "id": i, "cls": e["cls"], "split": e.get("split", ""),
            "stem": e["stem"],
            "img_path": e["img_path"], "label_path": e["label_path"],
            "w": e["w"], "h": e["h"], "n_boxes": len(boxes),
            "ids": _json_ids(boxes), "expect_id": expect,
            "bad_lines": len(e["issues"]), "cross_boxes": cross,
            "no_label": 0 if e["has_label"] else 1,
            "n_polygon": int(e.get("polygon", 0)),
            "mtime": 0.0, "_boxes": boxes,
        })

    # 重建索引会重排图片 id，先用 (归属组, 划分, 文件名) 记住标记，稍后还原
    keep_excluded = store.excluded_keys()
    keep_model = store.model_marks()

    store.clear()
    store.insert_many(rows)
    if keep_excluded:
        store.set_excluded_by_keys(keep_excluded, True)
    if keep_model:
        store.restore_model_marks(keep_model)

    cfg["classes"] = classes
    cfg["label_dirs"] = res.get("label_dirs", {})
    cfg["format"] = fmt
    cfg["format_label"] = res.get("format_label", fmt)
    cfg["writable"] = bool(res.get("writable"))
    cfg["readonly_reason"] = res.get("readonly_reason", "")
    config.save(cfg)
    store.set_meta("root", cfg["root"])
    store.set_meta("format", fmt)
    store.set_meta("writable", "1" if cfg["writable"] else "0")
    store.set_meta("scanned_at", time.strftime("%Y-%m-%d %H:%M:%S"))

    elapsed = round(time.time() - t0, 2)
    st = store.stats()
    extra = []
    if st.get("no_label"):
        extra.append(f"{st['no_label']} 张无标签")
    if st.get("badline_images"):
        extra.append(f"{st['badline_images']} 张有畸形标注")
    if st.get("cross_images"):
        extra.append(f"{st['cross_images']} 张跨类")
    log(f"[done] {len(rows)} 张图 / {st['boxes']} 个框，用时 {elapsed}s"
        + (f"（{res.get('format_label')}；" + "，".join(extra) + "）" if extra else ""))
    return {
        "classes": classes,
        "label_dirs": cfg["label_dirs"],
        "format": fmt,
        "format_label": res.get("format_label", fmt),
        "writable": cfg["writable"],
        "readonly_reason": cfg["readonly_reason"],
        "note": res.get("note", ""),
        "elapsed": elapsed,
        "stats": st,
        "total_images": len(rows),
    }


def _json_ids(boxes: list[tuple]) -> str:
    return json.dumps(sorted({b[0] for b in boxes}))
