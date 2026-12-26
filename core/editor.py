# -*- coding: utf-8 -*-
"""改类与批量重映射：所有写操作统一走这里，保证备份、原子写、可撤销。

三种粒度：
  1. 单图改类   set_image_class(image_id, cid)     —— 整张图所有框改成同一类
  2. 单框改类   change_boxes(image_id, updates)    —— 按 idx 精确改
  3. 规则批量   remap(cls, from_ids, to_id)        —— 跨图批量改，先 dry-run 预览
"""
from __future__ import annotations

from pathlib import Path

from . import config, store
from .paths import ensure_dirs
from .yolo_io import BackupSession, atomic_write_text, format_boxes, parse_label_text


def _dataset_root() -> Path:
    return Path(config.load()["root"])


def _rewrite(img: dict, boxes: list[tuple], session: BackupSession,
             label_path: str | None = None) -> dict | None:
    """把新框写回标签文件，并更新索引。返回操作日志条目（用于撤销）。"""
    lp = label_path if label_path is not None else (img.get("label_path") or "")
    if not lp:
        return None
    p = Path(lp)
    existed = p.is_file()
    before = p.read_text(encoding="utf-8", errors="replace") if existed else ""
    after = format_boxes(boxes)
    if after == before:
        return None
    session.save(p)
    atomic_write_text(p, after)
    _, issues = parse_label_text(after)
    store.update_image(img["id"], boxes, len(issues))
    store.mark_labeled(img["id"])
    # existed 用于撤销时区分「新建的文件」和「原本为空的文件」：
    # 前者要删掉，后者只能清空，删了就是丢原数据
    return {"image_id": img["id"], "path": str(p), "before": before,
            "after": after, "existed": existed}


def _derive_label_path(img: dict) -> str:
    """图片原本没有标签文件时，按该类的标签目录推导出应写入的路径。"""
    cfg = config.load()
    dirs = cfg.get("label_dirs") or {}
    # 类别目录式按类名查；YOLO 划分按划分名查（未划分记作 "-"）
    lbl_dir = dirs.get(img["cls"], "") or dirs.get(img.get("split") or "-", "")
    if not lbl_dir:
        # 配置里没有记录时，现场探测（老索引也能用）
        cls_dir = Path(cfg["root"]) / img["cls"]
        for name in (cfg.get("label_dir") or "labels_clean", "labels_clean", "labels"):
            if (cls_dir / name).is_dir():
                lbl_dir = str(cls_dir / name)
                break
    if not lbl_dir:
        if cfg.get("format") == "yolo":
            # 标准 YOLO 布局：<root>/labels/<split>/
            split = img.get("split") or ""
            return str(Path(cfg["root"]) / "labels" / split / f"{img['stem']}.txt")
        # 该类没有标签目录：按配置的工作目录新建
        return str(Path(cfg["root"]) / img["cls"] /
                   (cfg.get("label_dir") or "labels_clean") / f"{img['stem']}.txt")
    return str(Path(lbl_dir) / f"{img['stem']}.txt")


def _label_path_of(img: dict) -> str:
    """该图要写入的标签路径；撤销清空过路径时按当前格式重新推导。"""
    lp = img.get("label_path") or ""
    if not lp and config.load().get("format") == "yolo":
        lp = _derive_label_path(img)
    return lp


def _summarize(entries: list[dict], images_touched: int, dropped: int,
               session: BackupSession) -> dict:
    return {
        "files": len(entries),
        "images_touched": images_touched,
        "dropped_bad_lines": dropped,
        "backup": session.info(),
    }


def _dropped(text: str) -> int:
    _, issues = parse_label_text(text)
    return len(issues)


# ---------------- 单图 / 单框 ----------------

def change_boxes(image_id: int, updates: list[dict]) -> dict:
    """updates: [{"idx": 0, "cid": 3}, ...]"""
    img = store.get_image(image_id)
    if not img:
        raise KeyError(f"图片不存在：{image_id}")

    boxes = [(b["cid"], b["cx"], b["cy"], b["bw"], b["bh"]) for b in img["boxes"]]
    moved = 0
    for u in updates:
        i = int(u["idx"])
        cid = int(u["cid"])
        if 0 <= i < len(boxes) and boxes[i][0] != cid:
            b = boxes[i]
            boxes[i] = (cid, b[1], b[2], b[3], b[4])
            moved += 1
    if not moved:
        return {"ok": True, "changed": 0, "message": "无变化"}

    session = BackupSession(_dataset_root(), "edit")
    # 标签路径可能因撤销被清空（撤销时删掉了新建文件），按当前格式重新推导
    lp_str = _label_path_of(img)
    lp = Path(lp_str) if lp_str else None
    dropped = _dropped(lp.read_text(encoding="utf-8", errors="replace")) if (
        lp and lp.is_file()) else 0
    entry = _rewrite(img, boxes, session, label_path=lp_str)
    if entry is None:
        return {"ok": True, "changed": 0, "message": "无变化"}

    op_id = store.log_op("edit", f"{img['stem']}：改动 {moved} 个框", [entry])
    return {"ok": True, "changed": moved, "op_id": op_id,
            "dropped_bad_lines": dropped,
            "backup": session.info(),
            "image": store.get_image(image_id)}


def set_boxes(image_id: int, boxes: list[dict], kind: str = "edit",
              note: str = "") -> dict:
    """用给定的框列表整体替换（用于画框 / 删框 / 拖动 / 缩放 / 采纳模型预测）。

    坐标统一裁剪到图内，宽高为 0 的框直接丢弃，避免写出非法标签。
    kind / note 用于在操作历史里区分来源（如模型的预测结果）。
    """
    img = store.get_image(image_id)
    if not img:
        raise KeyError(f"图片不存在：{image_id}")

    norm: list[tuple] = []
    for b in boxes:
        try:
            cid = int(b.get("cid", 0))
            cx, cy = float(b["cx"]), float(b["cy"])
            bw, bh = float(b["bw"]), float(b["bh"])
        except (KeyError, TypeError, ValueError):
            continue
        if bw <= 0 or bh <= 0:
            continue
        bw = min(bw, 1.0)
        bh = min(bh, 1.0)
        cx = min(max(cx, bw / 2), 1 - bw / 2)
        cy = min(max(cy, bh / 2), 1 - bh / 2)
        norm.append((cid, round(cx, 6), round(cy, 6), round(bw, 6), round(bh, 6)))

    lp = img.get("label_path") or _derive_label_path(img)
    if not lp:
        raise ValueError("该图片所在目录没有标签文件夹，无法写入")

    session = BackupSession(_dataset_root(), "edit")
    entry = _rewrite(img, norm, session, label_path=lp)
    if entry is None:
        return {"ok": True, "changed": 0, "message": "无变化",
                "image": store.get_image(image_id)}

    op_id = store.log_op(
        kind, note or f"{img['stem']}：{len(img['boxes'])} → {len(norm)} 个框", [entry])
    return {"ok": True, "changed": 1, "op_id": op_id,
            "backup": session.info(), "image": store.get_image(image_id)}


def set_image_class(image_id: int, cid: int) -> dict:
    img = store.get_image(image_id)
    if not img:
        raise KeyError(f"图片不存在：{image_id}")
    updates = [{"idx": b["idx"], "cid": cid} for b in img["boxes"]]
    if not updates:
        return {"ok": True, "changed": 0, "message": "该图没有检测框（负样本）"}
    return change_boxes(image_id, updates)


# ---------------- 规则批量 --------------------------------

def _scope_images(cls: str = "", from_ids: list[int] | None = None,
                  flag: str = "", q: str = "",
                  cid: int | None = None, split: str = "") -> list[dict]:
    import sqlite3
    where, args = [], []
    if cls:
        where.append("i.cls=?")
        args.append(cls)
    if split:
        where.append("i.split=?")
        args.append(split)
    if cid is not None:
        # 含该类的图片（YOLO 按 cid 展示时用这个口径）
        where.append("EXISTS (SELECT 1 FROM boxes bx "
                     "WHERE bx.image_id=i.id AND bx.cid=?)")
        args.append(int(cid))
    if flag == "cross":
        where.append("i.cross_boxes>0")
    elif flag == "badline":
        where.append("i.bad_lines>0")
    elif flag == "nolabel":
        where.append("i.no_label=1")
    elif flag == "any":
        where.append("(i.cross_boxes>0 OR i.bad_lines>0)")
    if q:
        where.append("i.stem LIKE ?")
        args.append(f"%{q}%")
    if from_ids:
        where.append(f"b.cid IN ({','.join('?' * len(from_ids))})")
        args += from_ids
        clause = "WHERE " + " AND ".join(where)
        sql = f"""SELECT DISTINCT i.id FROM images i JOIN boxes b ON b.image_id=i.id {clause}"""
    else:
        clause = ("WHERE " + " AND ".join(where)) if where else ""
        sql = f"SELECT i.id FROM images i {clause}"
    conn = store.connect()
    ids = [r["id"] for r in conn.execute(sql, args).fetchall()]
    return [store.get_image(i) for i in ids]


def remap(to_id: int, cls: str = "", from_ids: list[int] | None = None,
          flag: str = "", q: str = "", apply: bool = False,
          cid: int | None = None, split: str = "") -> dict:
    """把作用域内 from_ids 类别的框统一改成 to_id。先预览，再执行。"""
    imgs = _scope_images(cls, from_ids, flag, q, cid, split)
    plan, n_boxes, affected = [], 0, 0
    for img in imgs:
        hit = [b for b in img["boxes"] if not from_ids or b["cid"] in from_ids]
        if not hit:
            continue
        n_boxes += len(hit)
        affected += 1
        if len(plan) < 60:
            plan.append({"id": img["id"], "stem": img["stem"], "cls": img["cls"],
                         "split": img.get("split", ""),
                         "n": len(hit), "ids": sorted({b["cid"] for b in hit})})

    result = {
        "dry_run": not apply,
        "images_affected": affected,
        "boxes": n_boxes,
        "to_id": to_id,
        "sample": plan,
    }
    if not apply or n_boxes == 0:
        return result

    ensure_dirs()
    session = BackupSession(_dataset_root(), "remap")
    entries, touched, moved, dropped = [], 0, 0, 0
    for img in imgs:
        boxes = [(b["cid"], b["cx"], b["cy"], b["bw"], b["bh"]) for b in img["boxes"]]
        hit = 0
        for i, b in enumerate(boxes):
            if not from_ids or b[0] in from_ids:
                if b[0] != to_id:
                    boxes[i] = (to_id, b[1], b[2], b[3], b[4])
                    hit += 1
        if not hit:
            continue
        e = _rewrite(img, boxes, session, label_path=_label_path_of(img))
        if e:
            entries.append(e)
            touched += 1
            moved += hit
            dropped += _dropped(e["before"])

    summary = _summarize(entries, touched, dropped, session)
    summary.update({"ok": True, "dry_run": False, "images_affected": touched,
                    "boxes": moved, "op_id": store.log_op(
                        "remap",
                        f"批量改类 → {to_id}：{touched} 张图 / {moved} 个框",
                        entries)})
    return summary


# ---------------- 排除图片（软删除） ----------------

def set_excluded(image_id: int, on: bool = True) -> dict:
    """给图片打 / 取消「排除」标记。

    只改索引库，磁盘上的图片和标签一个字节都不动；导出时跳过这些图。
    标记会进操作日志，因此 Ctrl+Z 可以逐次回退。
    """
    img = store.get_image(image_id)
    if not img:
        raise KeyError(f"图片不存在：{image_id}")
    on = bool(on)
    if bool(img.get("excluded")) == on:
        return {"ok": True, "changed": 0, "excluded": on, "image": img}

    store.set_excluded([image_id], on)
    op_id = store.log_op(
        "exclude",
        f"{img['stem']}：{'标记排除' if on else '取消排除'}",
        [{"image_id": image_id, "excluded": on}])
    return {"ok": True, "changed": 1, "excluded": on, "op_id": op_id,
            "image": store.get_image(image_id)}


def set_excluded_scope(on: bool = True, cls: str = "", flag: str = "",
                       q: str = "", cid: int | None = None,
                       split: str = "") -> dict:
    """按筛选条件批量打 / 取消排除标记。"""
    on = bool(on)
    ids = store.set_excluded_scope(cls, flag, q, on, cid, split)
    if ids:
        store.log_op("exclude", f"批量{'排除' if on else '恢复'} {len(ids)} 张图",
                     [{"ids": ids, "excluded": on}])
    return {"ok": True, "changed": len(ids), "excluded": on}


# ---------------- 撤销 ------------------------------------

def undo_last() -> dict:
    op = store.last_op()
    if not op:
        return {"ok": False, "message": "没有可撤销的操作"}

    # 排除标记只动索引，回退方式与标签文件不同
    if op["kind"] == "exclude":
        for e in op["payload"]:
            ids = e.get("ids") or [e["image_id"]]
            store.set_excluded(ids, not e["excluded"])
        store.drop_op(op["id"])
        return {"ok": True, "restored": len(op["payload"]),
                "summary": op["summary"], "kind": "exclude"}
    restored = 0
    for e in op["payload"]:
        p = Path(e["path"])
        # 只有「本次操作新建的文件」才在撤销时删除；
        # 原本存在但内容为空的标签（负样本）必须写回空内容，否则等于删了原文件。
        # 老日志没有 existed 字段，按「保留文件」处理，宁可留空也不误删。
        created = e.get("existed") is False
        if e["before"] == "" and created and p.exists():
            p.unlink()
            store.mark_unlabeled(e["image_id"])
        else:
            atomic_write_text(p, e["before"])
            boxes, issues = parse_label_text(e["before"])
            store.update_image(e["image_id"], boxes, len(issues))
            if e["before"] == "":
                store.mark_labeled(e["image_id"])
        restored += 1
    store.drop_op(op["id"])
    return {"ok": True, "restored": restored, "summary": op["summary"]}
