#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""使用本地模型检查指定的两个类别，生成漏检、误检与混淆报告。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = APP_DIR / "data"
DB_DIR = DATA_DIR / "db"
CONFIG_PATH = DATA_DIR / "config.json"
OUT_DIR = DATA_DIR / "model_eval"
WEB_DIR = APP_DIR / "web"

MODEL_COLS = (
    ("model_tag", "ALTER TABLE images ADD COLUMN model_tag INTEGER DEFAULT 0"),
    ("model_tags", "ALTER TABLE images ADD COLUMN model_tags TEXT DEFAULT ''"),
    ("model_note", "ALTER TABLE images ADD COLUMN model_note TEXT DEFAULT ''"),
    ("model_detail", "ALTER TABLE images ADD COLUMN model_detail TEXT DEFAULT ''"),
    ("model_level", "ALTER TABLE images ADD COLUMN model_level INTEGER DEFAULT 0"),
    ("model_score", "ALTER TABLE images ADD COLUMN model_score REAL DEFAULT 0"),
    ("model_gt", "ALTER TABLE images ADD COLUMN model_gt INTEGER DEFAULT 0"),
    ("model_pred", "ALTER TABLE images ADD COLUMN model_pred INTEGER DEFAULT 0"),
    ("model_miss", "ALTER TABLE images ADD COLUMN model_miss INTEGER DEFAULT 0"),
    ("model_fp", "ALTER TABLE images ADD COLUMN model_fp INTEGER DEFAULT 0"),
    ("model_conf", "ALTER TABLE images ADD COLUMN model_conf INTEGER DEFAULT 0"),
    ("model_confuse", "ALTER TABLE images ADD COLUMN model_confuse INTEGER DEFAULT 0"),
    ("model_weak", "ALTER TABLE images ADD COLUMN model_weak INTEGER DEFAULT 0"),
    ("model_loc", "ALTER TABLE images ADD COLUMN model_loc INTEGER DEFAULT 0"),
    ("model_pbox", "ALTER TABLE images ADD COLUMN model_pbox TEXT DEFAULT ''"),
)


# ---------------------------------------------------------------- 基础工具
def norm_name(s: str) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", str(s).lower())


def db_path_for(root: str) -> Path:
    key = str(Path(str(root)).expanduser().resolve()).lower()
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()[:8]
    safe = re.sub(r"[^\w\-]+", "_", Path(str(root)).name, flags=re.UNICODE).strip("_") or "dataset"
    return DB_DIR / f"{safe[:40]}_{digest}.sqlite"


def iou(a, b) -> float:
    """a/b = (x1,y1,x2,y2) 像素坐标。"""
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1); ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def to_xyxy(b: dict, w: float, h: float):
    cx, cy, bw, bh = b["cx"] * w, b["cy"] * h, b["bw"] * w, b["bh"] * h
    return (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)


# ---------------------------------------------------------------- 读索引
def load_index(db: Path, root: str):
    uri = "file:%s?mode=ro" % str(db).replace("\\", "/")
    c = sqlite3.connect(uri, uri=True)
    c.row_factory = sqlite3.Row
    imgs = {}
    for r in c.execute("SELECT id,cls,split,stem,img_path,w,h,n_boxes FROM images"):
        imgs[r["id"]] = dict(r)
    boxes = defaultdict(list)
    for r in c.execute("SELECT image_id,idx,cid,cx,cy,bw,bh FROM boxes ORDER BY image_id,idx"):
        boxes[r["image_id"]].append(dict(r))
    meta = {r["k"]: r["v"] for r in c.execute("SELECT k,v FROM meta")}
    c.close()
    if meta.get("root") and str(meta["root"]).lower() != str(root).lower():
        raise SystemExit(f"索引库属于另一个数据集：{meta['root']} ≠ {root}")
    return imgs, boxes, meta


# ---------------------------------------------------------------- 推理
class _Empty:
    """读不出来的图兜底：没有框，但保留尺寸，保证结果与图片一一对齐。"""
    def __init__(self, h: int, w: int) -> None:
        self.boxes = None
        self.orig_shape = (int(h or 0), int(w or 0))


def iter_predict(model, todo: list, args, chunk: int = 240):
    """分块推理；显存不足时自动减半批量，仍失败再逐张兜底，避免错位。"""
    import torch
    batch = max(1, int(args.batch))
    oom = 0
    for s in range(0, len(todo), chunk):
        part = todo[s:s + chunk]
        paths = [it["img_path"] for _, it in part]
        res = []
        while True:
            kw = dict(batch=batch, conf=args.probe_conf, iou=args.iou,
                      imgsz=args.imgsz, device=args.device, verbose=False)
            try:
                res = model.predict(source=paths, **kw)
                break
            except RuntimeError as e:
                if "out of memory" in str(e).lower() and batch > 1:
                    batch = max(1, batch // 2)
                    torch.cuda.empty_cache()
                    oom += 1
                    if oom <= 3:
                        print(f"  [显存] 批量降到 {batch} 重试…")
                    continue
                print(f"  [重试] 批量推理失败，改逐张：{str(e)[:160]}")
                res = []
                break
            except Exception as e:  # noqa: BLE001
                print(f"  [重试] 批量推理失败，改逐张：{str(e)[:160]}")
                res = []
                break
        if len(res) == len(part):
            yield from res
            torch.cuda.empty_cache()
            continue
        for (_, it), p in zip(part, paths):
            try:
                one = model.predict(source=p, batch=1, conf=args.probe_conf, iou=args.iou,
                                    imgsz=args.imgsz, device=args.device, verbose=False)
                yield one[0]
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    torch.cuda.empty_cache()
                    try:
                        one = model.predict(source=p, batch=1, conf=args.probe_conf,
                                            iou=args.iou, imgsz=args.imgsz,
                                            device=args.device, verbose=False)
                        yield one[0]
                        continue
                    except Exception:  # noqa: BLE001
                        pass
                print(f"  [跳过] 读不出来：{it['img_path'][-60:]}")
                yield _Empty(it.get("h") or 0, it.get("w") or 0)
            except Exception:  # noqa: BLE001
                yield _Empty(it.get("h") or 0, it.get("w") or 0)
    if oom:
        print(f"  [显存] 本轮回退 {oom} 次，最终 batch={batch}")


# ---------------------------------------------------------------- 主流程
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--classes", nargs=2, required=True, help="两个要比较的类别名")
    ap.add_argument("--root", default="")
    ap.add_argument("--db", default="")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25, help="判定为检出的置信度阈值")
    ap.add_argument("--probe-conf", type=float, default=0.05, help="低阈值探针，用来看'其实扫到过'")
    ap.add_argument("--iou", type=float, default=0.45, help="NMS IoU")
    ap.add_argument("--match-iou", type=float, default=0.5)
    ap.add_argument("--low-conf", type=float, default=0.5, help="配对成功但置信度低于此算'低置信'")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="0")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 张（调试用）")
    ap.add_argument("--no-db", action="store_true", help="只出报告，不写索引库")
    ap.add_argument("--keep", action="store_true", help="不清空上一次的体检标记")
    args = ap.parse_args()

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    root = args.root or cfg["root"]
    db = Path(args.db) if args.db else db_path_for(root)
    if not db.exists():
        raise SystemExit(f"索引库不存在：{db}\n先在 app 里打开一次该数据集建索引。")
    classes = cfg.get("classes") or []
    by_name = {norm_name(c["name"]): int(c["id"]) for c in classes}
    target_ids = {}
    for nm in args.classes:
        cid = by_name.get(norm_name(nm))
        if cid is None:
            raise SystemExit(f"数据集里找不到类别 {nm}")
        target_ids[cid] = nm.split("__")[-1]
    if len(target_ids) != 2:
        ap.error("请指定两个不同的类别")
    target_set = set(target_ids)

    print(f"[索引] {db.name}")
    imgs, gt_boxes, meta = load_index(db, root)
    order = sorted(imgs)
    if args.limit:
        order = order[: args.limit]
    todo = [(i, imgs[i]) for i in order if Path(imgs[i]["img_path"]).is_file()]
    print(f"[数据] {len(imgs)} 张图，实际推理 {len(todo)} 张；目标类 {target_ids}")

    import torch
    from ultralytics import YOLO

    if args.device == "auto":
        args.device = "0" if torch.cuda.is_available() else "cpu"
    print(f"[环境] torch {torch.__version__} / device {args.device} / ultralytics "
          f"{__import__('ultralytics').__version__}")
    model = YOLO(args.weights)
    model_names = {int(k): str(v) for k, v in (model.names or {}).items()}
    pid2cid = {}
    for pid, nm in model_names.items():
        cid = by_name.get(norm_name(nm))
        if cid is not None:
            pid2cid[pid] = cid
    missing = [n for p, n in model_names.items() if p not in pid2cid]
    print(f"[模型] {Path(args.weights).name} · {len(model_names)} 类，映射 {len(pid2cid)} 类"
          + (f"，丢弃 {len(missing)} 个非本数据集类" if missing else ""))

    # ---------- 逐张推理与评估 ----------
    stat = defaultdict(int)
    per_class = {cid: {"gt": 0, "tp": 0, "fp": 0, "fn": 0, "conf_sum": 0.0}
                 for cid in target_set}
    confusion = Counter()
    rows_out = []
    t0 = time.time()

    results = iter_predict(model, todo, args)
    for k, (r, (iid, it)) in enumerate(zip(results, todo)):
        w = it["w"] or int(r.orig_shape[1]); h = it["h"] or int(r.orig_shape[0])
        # --- 标注（只留与本图尺寸对应的）---
        gts = []
        for b in gt_boxes.get(iid, []):
            gts.append({"cid": int(b["cid"]), "box": to_xyxy(b, w, h), "matched": False})
        # --- 预测 ---
        preds = []
        boxes = r.boxes
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            for bb, cf, pc in zip(xyxy, confs, clss):
                cid = pid2cid.get(int(pc))
                if cid is None:
                    continue
                preds.append({"cid": cid, "box": (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])),
                              "conf": float(cf), "matched": False})
        preds.sort(key=lambda x: -x["conf"])

        # --- 贪心配对：同类 + IoU>=match_iou，先高置信 ---
        for p in preds:
            best, best_iou = None, 0.0
            for g in gts:
                if g["matched"] or g["cid"] != p["cid"]:
                    continue
                v = iou(p["box"], g["box"])
                if v > best_iou:
                    best, best_iou = g, v
            if best is not None and best_iou >= args.match_iou:
                best["matched"] = True
                best["pred_conf"] = p["conf"]
                p["matched"] = True
                p["gt_cid"] = best["cid"]
                p["gt_iou"] = best_iou

        issues = []
        miss = fp = conf_n = confu = weak = loc = 0

        # 标注侧：低置信 / 定位偏差 / 漏检（弱响应）
        for g in gts:
            if g["cid"] not in target_set:
                continue
            per_class[g["cid"]]["gt"] += 1
            if g["matched"]:
                cf = float(g.get("pred_conf", 0.0))
                per_class[g["cid"]]["tp"] += 1
                per_class[g["cid"]]["conf_sum"] += cf
                if cf < args.low_conf:
                    conf_n += 1
                    issues.append({"type": "conf", "cid": g["cid"],
                                   "text": f"{target_ids[g['cid']]} 已检出但置信度低（{cf:.2f}）"})
                continue
            per_class[g["cid"]]["fn"] += 1
            # 同类框给出了，但 IoU 不够 → 定位偏差（框偏 / 框太大太小）
            same = max((x for x in preds if not x.get("used") and x["cid"] == g["cid"]
                        and iou(x["box"], g["box"]) >= 0.1),
                       key=lambda x: iou(x["box"], g["box"]), default=None)
            if same is not None and same["conf"] >= args.conf:
                loc += 1
                same["used"] = True
                same["gt_cid"] = g["cid"]
                issues.append({"type": "loc", "cid": g["cid"],
                               "text": f"{target_ids[g['cid']]} 定位偏差：同类框 IoU 只有 "
                                       f"{iou(same['box'], g['box']):.2f}"
                                       f"（conf {same['conf']:.2f}，需 ≥{args.match_iou}）"})
                continue
            miss += 1
            # 找最像的预测（含低阈值探针），用来解释"被认成了什么"
            cand = max((x for x in preds if iou(x["box"], g["box"]) >= 0.3),
                       key=lambda x: (iou(x["box"], g["box"]), x["conf"]), default=None)
            if cand and cand["conf"] < args.conf:
                weak += 1
                issues.append({"type": "weak", "cid": g["cid"],
                               "text": f"{target_ids[g['cid']]} 弱响应：模型扫到过（{cand['conf']:.2f}，"
                                       f"IoU {iou(cand['box'], g['box']):.2f}），低于阈值 {args.conf}"})
            elif cand:
                same_cls = cand["cid"] == g["cid"]
                who = ("同类框 IoU 过低" if same_cls else
                       f"被识别为 {target_ids.get(cand['cid'], name_of(classes, cand['cid']))}")
                issues.append({"type": "miss", "cid": g["cid"],
                               "text": f"{target_ids[g['cid']]} 漏检：{who}"
                                       f"（conf {cand['conf']:.2f}，IoU {iou(cand['box'], g['box']):.2f}）"})
            else:
                issues.append({"type": "miss", "cid": g["cid"],
                               "text": f"{target_ids[g['cid']]} 漏检：模型完全没有响应"})

        # 预测侧：混淆 / 误检 / 定位偏差
        for p in preds:
            if p["matched"] or p["cid"] not in target_set or p["conf"] < args.conf:
                continue
            # 标准口径：没配上的预测都算该类 FP（定位偏差也计入，另在 issue 里单列）
            per_class[p["cid"]]["fp"] += 1
            if p.get("used"):
                continue
            best_g, best_iou = None, 0.0
            for g in gts:
                if g["matched"] or g["cid"] == p["cid"]:
                    continue
                v = iou(p["box"], g["box"])
                if v > best_iou:
                    best_g, best_iou = g, v
            if best_g is not None and best_iou >= args.match_iou:
                confusion[(best_g["cid"], p["cid"])] += 1
                if best_g["cid"] in target_set:
                    confu += 1
                    issues.append({"type": "confuse", "cid": p["cid"],
                                   "text": f"{target_ids[p['cid']]} 误认：标注是 "
                                           f"{target_ids[best_g['cid']]}（conf {p['conf']:.2f}，IoU {best_iou:.2f}）"})
                else:
                    fp += 1
                    issues.append({"type": "fp", "cid": p["cid"],
                                   "text": f"{target_ids[p['cid']]} 误检：该位置真实类别是 "
                                           f"{name_of(classes, best_g['cid'])}（conf {p['conf']:.2f}）"})
            else:
                same = max((g for g in gts if g["cid"] == p["cid"] and not g["matched"]
                            and iou(p["box"], g["box"]) >= 0.1),
                           key=lambda g: iou(p["box"], g["box"]), default=None)
                if same is not None:
                    loc += 1
                    issues.append({"type": "loc", "cid": p["cid"],
                                   "text": f"{target_ids[p['cid']]} 定位偏差：IoU "
                                           f"{iou(p['box'], same['box']):.2f}（conf {p['conf']:.2f}）"})
                else:
                    fp += 1
                    issues.append({"type": "fp", "cid": p["cid"],
                                   "text": f"{target_ids[p['cid']]} 误检：图中没有对应目标（conf {p['conf']:.2f}）"})

        # 该图目标类标注/预测数量
        n_gt_t = sum(1 for g in gts if g["cid"] in target_set)
        n_pred_t = sum(1 for p in preds if p["cid"] in target_set and p["conf"] >= args.conf)

        tags = []
        if miss:
            tags.append("miss")
        if confu:
            tags.append("confuse")
        if loc:
            tags.append("loc")
        if fp:
            tags.append("fp")
        if conf_n:
            tags.append("conf")
        if weak and not miss:
            tags.append("weak")
        if miss == 0 and conf_n == 0 and fp == 0 and confu == 0 and weak == 0 and loc == 0:
            continue
        if not tags:
            tags.append("weak")

        score = miss * 1.0 + confu * 1.3 + fp * 0.8 + loc * 0.7 + conf_n * 0.3 + weak * 0.4
        level = 3 if score >= 3 else (2 if score >= 1.2 else 1)
        bits = []
        if miss:
            bits.append(f"漏检 {miss}")
        if confu:
            bits.append(f"混淆 {confu}")
        if loc:
            bits.append(f"定位偏差 {loc}")
        if fp:
            bits.append(f"误检 {fp}")
        if conf_n:
            bits.append(f"低置信 {conf_n}")
        if weak and not miss:
            bits.append(f"弱响应 {weak}")
        note = " · ".join(bits)

        # 归一化预测框，界面用它画虚线叠加（含低阈值探针，能看出"扫到过"）
        # 格式：[cid, x1, y1, bw, bh, conf]，x1/y1 是左上角（不是中心点）
        pbox = [[p["cid"],
                 round((p["box"][0]) / max(1, w), 4), round((p["box"][1]) / max(1, h), 4),
                 round((p["box"][2] - p["box"][0]) / max(1, w), 4),
                 round((p["box"][3] - p["box"][1]) / max(1, h), 4),
                 round(p["conf"], 3)] for p in preds]
        detail = {
            "w": w, "h": h,
            "gt": [{"cid": g["cid"], "matched": bool(g["matched"]),
                    "pred_conf": round(float(g.get("pred_conf") or 0), 3),
                    "box": [round(v, 1) for v in g["box"]]} for g in gts],
            "pred": [{"cid": p["cid"], "conf": round(p["conf"], 3),
                      "matched": bool(p["matched"]), "used": bool(p.get("used")),
                      "box": [round(v, 1) for v in p["box"]]}
                     for p in preds if p["conf"] >= args.probe_conf],
            "issues": issues[:12],
        }
        stat["bad"] += 1
        if n_gt_t:
            stat["bad_with_gt"] += 1
        rows_out.append({
            "id": iid, "split": it["split"], "stem": it["stem"],
            "tags": ",".join(tags), "note": note, "level": level, "score": round(score, 2),
            "gt": n_gt_t, "pred": n_pred_t,
            "miss": miss, "fp": fp, "conf": conf_n, "confuse": confu,
            "weak": weak, "loc": loc,
            "detail": json.dumps(detail, ensure_ascii=False),
            "pbox": json.dumps(pbox, ensure_ascii=False),
        })

        if (k + 1) % 500 == 0:
            el = time.time() - t0
            print(f"  {k + 1}/{len(todo)} · {el:.0f}s · 问题图 {stat['bad']}")

    elapsed = time.time() - t0

    # ---------- 汇总 ----------
    cls_summary = {}
    for cid, d in per_class.items():
        prec = d["tp"] / (d["tp"] + d["fp"]) if (d["tp"] + d["fp"]) else 0.0
        rec = d["tp"] / (d["tp"] + d["fn"]) if (d["tp"] + d["fn"]) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        cls_summary[str(cid)] = {
            "name": target_ids[cid], "gt": d["gt"], "tp": d["tp"], "fp": d["fp"], "fn": d["fn"],
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "mean_tp_conf": round(d["conf_sum"] / d["tp"], 4) if d["tp"] else 0.0,
        }
    confusion_list = [
        {"gt_cid": g, "gt_name": name_of(classes, g),
         "pred_cid": p, "pred_name": name_of(classes, p), "n": n}
        for (g, p), n in confusion.most_common(12)
    ]
    rows_out.sort(key=lambda r: (-r["score"], r["id"]))
    by_tag = Counter()
    for r in rows_out:
        for t in r["tags"].split(","):
            if t:
                by_tag[t] += 1

    summary = {
        "ok": True,
        "dataset": root,
        "db": str(db),
        "weights": str(args.weights),
        "weights_name": Path(args.weights).name,
        "imgsz": args.imgsz, "conf": args.conf, "probe_conf": args.probe_conf,
        "iou": args.iou, "match_iou": args.match_iou, "low_conf": args.low_conf,
        "device": str(args.device),
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(elapsed, 1),
        "images_total": len(imgs), "images_run": len(todo),
        "target_classes": {str(k): v for k, v in target_ids.items()},
        "images_with_target_gt": len({iid for iid in order
                                      if any(b["cid"] in target_set for b in gt_boxes.get(iid, []))}),
        "bad_images": stat["bad"], "bad_with_target_gt": stat["bad_with_gt"],
        "bad_boxes": {k: by_tag.get(k, 0) for k in ("miss", "loc", "fp", "confuse", "conf", "weak")},
        "bad_loc": by_tag.get("loc", 0),
        "classes": cls_summary,
        "confusions": confusion_list,
        "top": [{k: r[k] for k in ("id", "split", "stem", "note", "score", "gt", "pred")}
                for r in rows_out[:40]],
    }

    # ---------- 落盘 ----------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    (OUT_DIR / f"{stamp}.json").write_text(json.dumps({**summary, "rows": rows_out},
                                                     ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT_DIR / "latest.json").write_text(json.dumps({**summary, "rows": rows_out},
                                                   ensure_ascii=False, indent=1), encoding="utf-8")
    # 前端要读的轻量摘要
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    (WEB_DIR / "model_eval.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                             encoding="utf-8")
    with (OUT_DIR / f"{stamp}_bad.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wrt = csv.writer(f)
        wrt.writerow(["image_id", "split", "stem", "tags", "note", "level", "score",
                      "gt_target", "pred_target", "miss", "loc", "fp", "confuse",
                      "lowconf", "weak"])
        for r in rows_out:
            wrt.writerow([r["id"], r["split"], r["stem"], r["tags"], r["note"], r["level"],
                          r["score"], r["gt"], r["pred"], r["miss"], r["loc"], r["fp"],
                          r["confuse"], r["conf"], r["weak"]])

    # ---------- 写索引库 ----------
    if not args.no_db:
        for _ in range(5):
            try:
                c = sqlite3.connect(str(db), timeout=30)
                c.execute("PRAGMA busy_timeout=30000")
                cols = {r[1] for r in c.execute("PRAGMA table_info(images)")}
                for name, ddl in MODEL_COLS:
                    if name not in cols:
                        c.execute(ddl)
                c.execute("CREATE INDEX IF NOT EXISTS ix_model ON images(model_tag)")
                if not args.keep:
                    c.execute("""UPDATE images SET model_tag=0, model_tags='', model_note='',
                                 model_detail='', model_level=0, model_score=0, model_gt=0,
                                 model_pred=0, model_miss=0, model_fp=0, model_conf=0,
                                 model_confuse=0, model_weak=0, model_loc=0,
                                 model_pbox=''""")
                c.executemany(
                    """UPDATE images SET model_tag=1, model_tags=?, model_note=?,
                       model_detail=?, model_level=?, model_score=?, model_gt=?, model_pred=?,
                       model_miss=?, model_fp=?, model_conf=?, model_confuse=?, model_weak=?,
                       model_loc=?, model_pbox=?
                       WHERE id=?""",
                    [(r["tags"], r["note"], r["detail"], r["level"], r["score"], r["gt"],
                      r["pred"], r["miss"], r["fp"], r["conf"], r["confuse"], r["weak"],
                      r["loc"], r["pbox"], r["id"])
                     for r in rows_out])
                c.execute("INSERT INTO meta(k,v) VALUES('model_eval',?) "
                          "ON CONFLICT(k) DO UPDATE SET v=excluded.v",
                          (json.dumps(summary, ensure_ascii=False),))
                c.execute("INSERT INTO meta(k,v) VALUES('model_eval_at',?) "
                          "ON CONFLICT(k) DO UPDATE SET v=excluded.v",
                          (summary["evaluated_at"],))
                c.commit()
                c.execute("PRAGMA wal_checkpoint(PASSIVE)")
                c.close()
                print(f"[写入] images.model_* 已更新：{len(rows_out)} 张标记为模型问题图")
                break
            except sqlite3.OperationalError as e:
                print(f"[等待] 索引库被占用（{e}），1s 后重试…")
                time.sleep(1)
        else:
            print("[警告] 索引库持续被占用，未写入。报告已生成，可关掉服务后重跑。")

    print("=" * 64)
    print(f"推理 {len(todo)} 张 / {elapsed:.1f}s（{elapsed / max(1, len(todo)) * 1000:.1f} ms/张）")
    print(f"目标类图片 {summary['images_with_target_gt']} 张，问题图 {stat['bad']} 张"
          f"（其中含目标类标注 {stat['bad_with_gt']} 张）")
    for cid, d in cls_summary.items():
        print(f"  [{cid}] {d['name']:<28} GT {d['gt']:>5}  TP {d['tp']:>5}  FP {d['fp']:>5}  "
              f"FN {d['fn']:>5}  P {d['precision']:.3f}  R {d['recall']:.3f}  F1 {d['f1']:.3f}")
    print("  问题类型：" + "，".join(f"{k} {v}" for k, v in summary["bad_boxes"].items()))
    if confusion_list:
        print("  主要混淆：")
        for x in confusion_list[:5]:
            print(f"    GT {x['gt_name']} → 预测 {x['pred_name']}：{x['n']} 次")
    print(f"报告：{OUT_DIR / 'latest.json'}")


def name_of(classes: list[dict], cid: int) -> str:
    for c in classes:
        if int(c["id"]) == int(cid):
            return c["name"]
    return f"class_{cid}"


if __name__ == "__main__":
    main()
