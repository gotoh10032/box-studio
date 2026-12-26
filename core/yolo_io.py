# -*- coding: utf-8 -*-
"""YOLO 标签的容错解析与安全写入。

设计原则：
1. 解析永不抛异常——脏行进 issues，好行照常返回；
2. 写入必须原子——先写临时文件再 os.replace；
3. 改动前必须备份——整份复制到 app/data/backups/<时间戳>/<原相对路径>。
"""
from __future__ import annotations

import os
import re
import shutil
import time
from pathlib import Path

from .paths import BACKUP_DIR, ensure_dirs

_SPLIT = re.compile(r"[,\s]+")


def parse_label_text(text: str, polygons: str = "issue",
                     stats: dict | None = None
                     ) -> tuple[list[tuple[int, float, float, float, float]], list[dict]]:
    """解析 YOLO 检测标签。

    返回 (boxes, issues)：
      boxes  = [(cid, cx, cy, w, h), ...]
      issues = [{"line": 行号, "text": 原文, "type": "bad_format"|"out_of_range"}]

    polygons 控制「分割标注」（class + 3 对以上坐标）的处理方式：
      "issue" 记为 issue（默认，保持原有可写数据集的行为）
      "bbox"  取外接矩形当作检测框，供只读格式使用
    stats 传入时会被写入 {"polygon": 转换的多边形行数}。
    """
    boxes: list[tuple[int, float, float, float, float]] = []
    issues: list[dict] = []
    n_poly = 0

    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        parts = [p for p in _SPLIT.split(line) if p]
        n = len(parts)

        # 分割标注：1 个类别 + 若干 (x,y) 对，至少 3 个点
        if n >= 7 and (n - 1) % 2 == 0:
            try:
                cid = int(float(parts[0]))
                vals = [float(v) for v in parts[1:]]
            except (ValueError, OverflowError):
                issues.append({"line": lineno, "text": line[:80], "type": "bad_format"})
                continue
            if not (0 <= cid <= 9999):
                issues.append({"line": lineno, "text": line[:80], "type": "bad_id"})
                continue
            if not all(-0.02 <= v <= 1.02 for v in vals):
                issues.append({"line": lineno, "text": line[:80], "type": "out_of_range"})
                continue
            xs, ys = vals[0::2], vals[1::2]
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)
            w, h = x2 - x1, y2 - y1
            if w <= 0 or h <= 0:
                issues.append({"line": lineno, "text": line[:80], "type": "degenerate"})
                continue
            if polygons == "bbox":
                cx = min(max((x1 + x2) / 2, w / 2), 1 - w / 2)
                cy = min(max((y1 + y2) / 2, h / 2), 1 - h / 2)
                boxes.append((cid, cx, cy, min(w, 1.0), min(h, 1.0)))
                n_poly += 1
            else:
                issues.append({"line": lineno, "text": line[:80], "type": "polygon"})
            continue

        if n != 5:
            issues.append({"line": lineno, "text": line[:80], "type": "bad_format"})
            continue
        try:
            cid = int(float(parts[0]))
            cx, cy, w, h = (float(v) for v in parts[1:5])
        except (ValueError, OverflowError):
            issues.append({"line": lineno, "text": line[:80], "type": "bad_format"})
            continue
        if not (0 <= cid <= 9999):
            issues.append({"line": lineno, "text": line[:80], "type": "bad_id"})
            continue
        if w <= 0 or h <= 0 or not all(-0.02 <= v <= 1.02 for v in (cx, cy, w, h)):
            issues.append({"line": lineno, "text": line[:80], "type": "out_of_range"})
            continue
        boxes.append((cid, cx, cy, w, h))

    if stats is not None:
        stats["polygon"] = n_poly
    return boxes, issues


def format_boxes(boxes: list[tuple[int, float, float, float, float]]) -> str:
    """序列化为 YOLO 标签文本。"""
    out = []
    for cid, cx, cy, w, h in boxes:
        out.append(f"{int(cid)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return ("\n".join(out) + "\n") if out else ""


def read_label(path: Path) -> tuple[list[tuple[int, float, float, float, float]], list[dict], str]:
    """读取标签文件，返回 (boxes, issues, 原始文本)。文件不存在时返回空。"""
    if not path or not path.exists():
        return [], [], ""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return [], [{"line": 0, "text": "<读取失败>", "type": "io_error"}], ""
    boxes, issues = parse_label_text(text)
    return boxes, issues, text


def atomic_write_text(path: Path, text: str) -> None:
    """原子写入：同目录临时文件 → fsync → os.replace。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class BackupSession:
    """一次操作的备份会话：同一批修改共用一个时间戳目录。"""

    def __init__(self, root: Path, tag: str = "edit") -> None:
        ensure_dirs()
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.root = Path(root)
        self.dir = BACKUP_DIR / f"{stamp}_{tag}"
        self._saved: set[str] = set()
        self.count = 0

    def save(self, path: Path) -> None:
        """备份单个文件（同一会话内不重复备份）。"""
        try:
            rel = path.relative_to(self.root)
        except ValueError:
            rel = Path(path.name)
        key = str(rel)
        if key in self._saved or not path.exists():
            return
        dest = self.dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        self._saved.add(key)
        self.count += 1

    def info(self) -> dict:
        return {"dir": str(self.dir) if self.count else "", "files": self.count}
