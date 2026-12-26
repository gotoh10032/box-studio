# -*- coding: utf-8 -*-
"""
按类别目录组织的 数据集扫描脚本（仅标准库，无需第三方依赖）
输出：app/recon/report.json + 控制台摘要

用途：
1) 为"数据集处理软件"建立基线索引，验证解析器容错能力
2) 找出标注脏数据（畸形行、类别 id 冲突、越界框、图片/标签不配对）
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "recon"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def image_size(p: Path) -> tuple[int, int] | None:
    """不依赖 PIL，直接读文件头拿宽高（支持 JPEG/PNG/BMP）。"""
    try:
        with p.open("rb") as f:
            head = f.read(26)
            if head[:2] == b"\xff\xd8":  # JPEG
                f.seek(2)
                while True:
                    b = f.read(1)
                    if not b:
                        return None
                    if b != b"\xff":
                        continue
                    marker = f.read(1)
                    while marker == b"\xff":
                        marker = f.read(1)
                    if marker in (b"\xc0", b"\xc1", b"\xc2", b"\xc3", b"\xc5",
                                  b"\xc6", b"\xc7", b"\xc9", b"\xca", b"\xcb",
                                  b"\xcd", b"\xce", b"\xcf"):
                        f.read(3)
                        h, w = struct.unpack(">HH", f.read(4))
                        return w, h
                    seg = f.read(2)
                    if len(seg) < 2:
                        return None
                    length = struct.unpack(">H", seg)[0]
                    f.seek(length - 2, 1)
            elif head[:8] == b"\x89PNG\r\n\x1a\n":
                f.seek(16)
                w, h = struct.unpack(">II", f.read(8))
                return w, h
            elif head[:2] == b"BM":
                f.seek(18)
                w, h = struct.unpack("<ii", f.read(8))
                return abs(w), abs(h)
    except Exception:
        return None
    return None


def parse_label(path: Path) -> dict:
    """容错解析 YOLO 检测标签，记录每一类问题行。"""
    res = {
        "boxes": [],          # (cid, cx, cy, w, h)
        "bad_lines": [],      # 无法解析 / 字段数不对
        "bad_values": [],     # 数值非法或越界
        "is_empty": False,
        "raw_lines": 0,
    }
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        res["bad_lines"].append(f"<READ_ERROR:{e}>")
        return res
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    res["raw_lines"] = len(lines)
    if not lines:
        res["is_empty"] = True
    for ln in lines:
        parts = re.split(r"[,\s]+", ln)
        if len(parts) < 5:
            res["bad_lines"].append(ln[:80])
            continue
        try:
            cid = int(float(parts[0]))
            cx, cy, w, h = (float(v) for v in parts[1:5])
        except ValueError:
            res["bad_lines"].append(ln[:80])
            continue
        if not (0 <= cid <= 999):
            res["bad_values"].append(ln[:80])
            continue
        if not all(0.0 <= v <= 1.0001 for v in (cx, cy, w, h)) or w <= 0 or h <= 0:
            res["bad_values"].append(ln[:80])
            continue
        res["boxes"].append((cid, cx, cy, w, h))
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="检查类别目录的图片与标签")
    parser.add_argument("root", type=Path)
    ROOT = parser.parse_args().root.expanduser().resolve()
    if not ROOT.is_dir():
        print(f"[FATAL] 数据集目录不存在: {ROOT}")
        return 1

    class_dirs = sorted([d for d in ROOT.iterdir() if d.is_dir()])
    report = {"root": str(ROOT), "generated_by": "recon.py", "classes": {}}
    global_ids: dict[str, Counter] = {}
    totals = Counter()
    dim_counter = Counter()

    for cdir in class_dirs:
        # 兼容 images / image 两种命名
        img_dir = None
        for name in ("images", "image", "Images", "JPEGImages"):
            if (cdir / name).is_dir():
                img_dir = cdir / name
                break
        lbl_clean = cdir / "labels_clean"
        lbl_raw = cdir / "labels"

        images = [p for p in img_dir.glob("*") if p.suffix.lower() in IMG_EXT] if img_dir else []
        stems = {p.stem for p in images}

        def scan_labels(ldir: Path) -> dict:
            info = {"dir": str(ldir), "exists": ldir.is_dir(), "count": 0,
                    "matched": 0, "orphan": 0, "empty": 0,
                    "bad_lines": 0, "bad_values": 0, "boxes": 0,
                    "id_hist": Counter(), "samples_bad": [], "non_label_files": []}
            if not ldir.is_dir():
                return info
            txts_all = sorted(ldir.glob("*.txt"))
            txts = [t for t in txts_all if t.stem.lower() not in ("classes", "labels")]
            info["non_label_files"] = [t.name for t in txts_all if t not in txts]
            info["count"] = len(txts)
            for t in txts:
                if t.stem in stems:
                    info["matched"] += 1
                else:
                    info["orphan"] += 1
                r = parse_label(t)
                if r["is_empty"]:
                    info["empty"] += 1
                info["bad_lines"] += len(r["bad_lines"])
                info["bad_values"] += len(r["bad_values"])
                info["boxes"] += len(r["boxes"])
                for b in r["boxes"]:
                    info["id_hist"][b[0]] += 1
                if r["bad_lines"] or r["bad_values"]:
                    if len(info["samples_bad"]) < 5:
                        info["samples_bad"].append({
                            "file": t.name,
                            "bad_lines": r["bad_lines"][:2],
                            "bad_values": r["bad_values"][:2],
                        })
            info["id_hist"] = dict(sorted(info["id_hist"].items()))
            return info

        clean = scan_labels(lbl_clean)
        raw = scan_labels(lbl_raw)

        # 图片尺寸抽样（每类最多 200 张）
        dims = Counter()
        missing_label = 0
        for p in images[:200]:
            wh = image_size(p)
            if wh:
                dims[f"{wh[0]}x{wh[1]}"] += 1
                dim_counter[f"{wh[0]}x{wh[1]}"] += 1
        if lbl_clean.is_dir():
            for p in images:
                if not (lbl_clean / f"{p.stem}.txt").exists():
                    missing_label += 1

        report["classes"][cdir.name] = {
            "images": len(images),
            "image_dir": str(img_dir) if img_dir else None,
            "labels_clean": clean,
            "labels_raw": raw,
            "images_without_label": missing_label,
            "dims_sample": dict(dims.most_common(5)),
        }
        if clean["id_hist"]:
            global_ids[cdir.name] = Counter(clean["id_hist"])

        totals["images"] += len(images)
        totals["boxes"] += clean["boxes"]
        totals["bad_lines"] += clean["bad_lines"] + raw["bad_lines"]
        totals["bad_values"] += clean["bad_values"] + raw["bad_values"]

    # —— 类别 id 冲突检测：不同文件夹出现同一 id，或同一文件夹出现多个 id ——
    conflicts = []
    for cls, hist in global_ids.items():
        if len(hist) > 1:
            conflicts.append({"folder": cls, "id_hist": dict(hist),
                              "note": "同一文件夹内出现多个类别 id"})
    id_owner: dict[int, list[str]] = defaultdict(list)
    for cls, hist in global_ids.items():
        for cid in hist:
            id_owner[cid].append(cls)
    for cid, owners in sorted(id_owner.items()):
        if len(owners) > 1:
            conflicts.append({"id": cid, "folders": owners,
                              "note": "同一 id 被多个文件夹使用"})

    report["summary"] = {
        "total_images": totals["images"],
        "total_boxes_clean": totals["boxes"],
        "bad_lines_total": totals["bad_lines"],
        "bad_values_total": totals["bad_values"],
        "image_dims_sample": dict(dim_counter.most_common(10)),
        "id_owner_map": {str(k): v for k, v in sorted(id_owner.items())},
        "conflicts": conflicts,
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # —— 控制台摘要 ——
    print("=" * 78)
    print(f"数据集: {ROOT.name}")
    print(f"总图片: {totals['images']}   清洗后框数: {totals['boxes']}   "
          f"畸形行: {totals['bad_lines']}   非法数值行: {totals['bad_values']}")
    print("=" * 78)
    print(f"{'类别目录':<16}{'图片':>6}{'clean标签':>10}{'配对':>6}{'空标签':>7}"
          f"{'孤儿':>6}{'框数':>7}   id分布")
    print("-" * 78)
    for name, c in report["classes"].items():
        lc = c["labels_clean"]
        print(f"{name:<16}{c['images']:>6}{lc['count']:>10}{lc['matched']:>6}"
              f"{lc['empty']:>7}{lc['orphan']:>6}{lc['boxes']:>7}   "
              f"{lc['id_hist'] if lc['id_hist'] else '-'}")
    print("-" * 78)
    print("图片尺寸 Top:", dict(dim_counter.most_common(5)))
    print("类别 id → 文件夹:", {k: v for k, v in sorted(id_owner.items())})
    if conflicts:
        print("\n[!] 类别 id 冲突:")
        for c in conflicts:
            print("   ", c)
    print(f"\n报告已写入: {OUT / 'report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
