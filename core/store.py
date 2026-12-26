# -*- coding: utf-8 -*-
"""SQLite 索引层：图片、检测框、操作日志（支持撤销）。"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

from .paths import DB_PATH, db_path_for, ensure_dirs

_lock = threading.RLock()
_conn: sqlite3.Connection | None = None
_db_path: Path = DB_PATH

# 模型体检的细分筛选：flag -> 用来判断"有该问题"的列
MODEL_FLAG_COLS = {
    "model_miss": "model_miss",
    "model_fp": "model_fp",
    "model_conf": "model_conf",
    "model_confuse": "model_confuse",
    "model_weak": "model_weak",
    "model_loc": "model_loc",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    id          INTEGER PRIMARY KEY,
    cls         TEXT NOT NULL,      -- 归属组：类别目录名（其余格式为空）
    split       TEXT DEFAULT '',    -- train / val / test；类别目录格式为空
    stem        TEXT NOT NULL,
    img_path    TEXT NOT NULL,
    label_path  TEXT NOT NULL DEFAULT '',
    w           INTEGER DEFAULT 0,
    h           INTEGER DEFAULT 0,
    n_boxes     INTEGER DEFAULT 0,
    ids         TEXT DEFAULT '[]',  -- 该图出现的类别 id 列表
    expect_id   INTEGER DEFAULT -1, -- 按目录应有的类别 id（仅类别目录格式）
    bad_lines   INTEGER DEFAULT 0,  -- 畸形行数
    cross_boxes INTEGER DEFAULT 0,  -- 与目录类别不符的框数
    no_label    INTEGER DEFAULT 0,  -- 无标签文件
    n_polygon   INTEGER DEFAULT 0,  -- 由多边形转成矩形的框数
    excluded    INTEGER DEFAULT 0,  -- 标记排除（软删除：不删原图，导出时跳过）
    model_tag   INTEGER DEFAULT 0,  -- 模型体检：该图存在识别问题
    model_tags  TEXT DEFAULT '',    -- miss,fp,confuse,conf,weak
    model_note  TEXT DEFAULT '',    -- 人话摘要
    model_detail TEXT DEFAULT '',   -- 逐框明细 JSON
    model_level INTEGER DEFAULT 0,  -- 1 轻微 / 2 明显 / 3 严重
    model_score REAL DEFAULT 0,     -- 排序用严重度
    model_gt    INTEGER DEFAULT 0,  -- 该图目标类标注框数
    model_pred  INTEGER DEFAULT 0,  -- 该图目标类预测框数（>=conf）
    model_miss  INTEGER DEFAULT 0,
    model_fp    INTEGER DEFAULT 0,
    model_conf  INTEGER DEFAULT 0,
    model_confuse INTEGER DEFAULT 0,
    model_weak  INTEGER DEFAULT 0,
    model_loc   INTEGER DEFAULT 0,
    model_pbox  TEXT DEFAULT '',    -- 归一化预测框 JSON（界面画虚线）
    mtime       REAL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_cls  ON images(cls);
CREATE INDEX IF NOT EXISTS ix_flag ON images(cross_boxes, bad_lines, no_label);
-- 旧库可能缺少 model_tag，ix_model 统一在 _migrate 补列后创建。

CREATE TABLE IF NOT EXISTS boxes (
    image_id INTEGER NOT NULL,
    idx      INTEGER NOT NULL,
    cid      INTEGER NOT NULL,
    cx       REAL, cy REAL, bw REAL, bh REAL,
    PRIMARY KEY (image_id, idx)
);
CREATE INDEX IF NOT EXISTS ix_cid ON boxes(cid);
CREATE INDEX IF NOT EXISTS ix_img ON boxes(image_id);

CREATE TABLE IF NOT EXISTS ops (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      TEXT,
    kind    TEXT,
    summary TEXT,
    payload TEXT       -- [{"path":..,"before":..,"after":..}, ...]
);

CREATE TABLE IF NOT EXISTS meta (
    k TEXT PRIMARY KEY,
    v TEXT
);
"""


def connect() -> sqlite3.Connection:
    global _conn
    with _lock:
        if _conn is None:
            ensure_dirs()
            conn = sqlite3.connect(_db_path, check_same_thread=False)
            try:
                conn.row_factory = sqlite3.Row
                conn.executescript(SCHEMA)
                with conn:
                    conn.execute("BEGIN IMMEDIATE")
                    _migrate(conn)
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
            except Exception:
                conn.close()
                raise
            _conn = conn
        return _conn


def activate(db_path: Path) -> None:
    """切换到某个数据集的索引库（切换数据集时调用）。"""
    global _conn, _db_path
    with _lock:
        if _conn is not None:
            try:
                _conn.commit()
                _conn.close()
            except sqlite3.Error:
                pass
            _conn = None
        _db_path = Path(db_path)
        connect()


def active_db() -> Path:
    return _db_path


def _migrate(c: sqlite3.Connection) -> None:
    """老索引库就地补列，不丢已有数据。"""
    cols = {r["name"] for r in c.execute("PRAGMA table_info(images)")}
    for name, ddl in (
        ("excluded", "ALTER TABLE images ADD COLUMN excluded INTEGER DEFAULT 0"),
        ("split", "ALTER TABLE images ADD COLUMN split TEXT DEFAULT ''"),
        ("n_polygon", "ALTER TABLE images ADD COLUMN n_polygon INTEGER DEFAULT 0"),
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
    ):
        if name not in cols:
            c.execute(ddl)
    c.execute("CREATE INDEX IF NOT EXISTS ix_excluded ON images(excluded)")
    c.execute("CREATE INDEX IF NOT EXISTS ix_split ON images(split)")
    c.execute("CREATE INDEX IF NOT EXISTS ix_model ON images(model_tag)")
    c.execute("CREATE INDEX IF NOT EXISTS ix_img ON boxes(image_id)")


def set_meta(k: str, v: str) -> None:
    with _lock:
        c = connect()
        c.execute("INSERT INTO meta(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (k, v))
        c.commit()


def get_meta(k: str, default: str = "") -> str:
    with _lock:
        row = connect().execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
        return row["v"] if row else default


# ---------------- 写索引 ----------------

def clear() -> None:
    with _lock:
        c = connect()
        c.execute("DELETE FROM images")
        c.execute("DELETE FROM boxes")
        c.commit()


def insert_many(rows: list[dict]) -> None:
    """批量写入图片与其检测框。rows 由 indexer 构造。"""
    with _lock:
        c = connect()
        c.executemany(
            """INSERT INTO images
               (id,cls,split,stem,img_path,label_path,w,h,n_boxes,ids,expect_id,
                bad_lines,cross_boxes,no_label,n_polygon,mtime)
               VALUES (:id,:cls,:split,:stem,:img_path,:label_path,:w,:h,:n_boxes,:ids,
                       :expect_id,:bad_lines,:cross_boxes,:no_label,:n_polygon,:mtime)""",
            [{k: r[k] for k in ("id", "cls", "split", "stem", "img_path", "label_path",
                                "w", "h", "n_boxes", "ids", "expect_id", "bad_lines",
                                "cross_boxes", "no_label", "n_polygon", "mtime")}
             for r in rows],
        )
        box_rows = []
        for r in rows:
            for i, b in enumerate(r["_boxes"]):
                box_rows.append((r["id"], i, b[0], b[1], b[2], b[3], b[4]))
        c.executemany(
            "INSERT INTO boxes(image_id,idx,cid,cx,cy,bw,bh) VALUES(?,?,?,?,?,?,?)", box_rows)
        c.commit()


# ---------------- 查询 ----------------

def stats() -> dict:
    with _lock:
        c = connect()
        total = c.execute("SELECT COUNT(*) n FROM images").fetchone()["n"]
        boxes = c.execute("SELECT COUNT(*) n FROM boxes").fetchone()["n"]
        flagged = c.execute(
            "SELECT COUNT(*) n FROM images WHERE cross_boxes>0 OR bad_lines>0").fetchone()["n"]
        cross_i = c.execute("SELECT COUNT(*) n FROM images WHERE cross_boxes>0").fetchone()["n"]
        badline_i = c.execute("SELECT COUNT(*) n FROM images WHERE bad_lines>0").fetchone()["n"]
        nolabel = c.execute(
            "SELECT COUNT(*) n FROM images WHERE no_label=1").fetchone()["n"]
        excl = c.execute(
            "SELECT COUNT(*) n FROM images WHERE excluded=1").fetchone()["n"]
        excl_boxes = c.execute(
            "SELECT COALESCE(SUM(n_boxes),0) n FROM images WHERE excluded=1").fetchone()["n"]
        poly = c.execute(
            "SELECT COALESCE(SUM(n_polygon),0) n FROM images").fetchone()["n"]
        mrow = c.execute(
            """SELECT COUNT(*) n, COALESCE(SUM(model_level>=3),0) severe,
                      COALESCE(SUM(model_miss>0),0) miss, COALESCE(SUM(model_fp>0),0) fp,
                      COALESCE(SUM(model_conf>0),0) conf,
                      COALESCE(SUM(model_confuse>0),0) confuse,
                      COALESCE(SUM(model_weak>0),0) weak,
                      COALESCE(SUM(model_loc>0),0) loc
               FROM images WHERE model_tag=1""").fetchone()

        # 按类统计：「含该类即计入」——有该类框的图 + 该类目录下的负样本
        per: dict[int, dict] = {}
        for r in c.execute(
                """SELECT b.cid cid, COUNT(DISTINCT b.image_id) n_images, COUNT(*) n_boxes
                   FROM boxes b JOIN images i ON i.id=b.image_id GROUP BY b.cid"""):
            per[r["cid"]] = {"cid": r["cid"], "n_images": r["n_images"],
                             "n_boxes": r["n_boxes"]}
        for r in c.execute(
                """SELECT expect_id cid, COUNT(*) n FROM images
                   WHERE n_boxes=0 AND expect_id>=0 GROUP BY expect_id"""):
            d = per.setdefault(r["cid"], {"cid": r["cid"], "n_images": 0, "n_boxes": 0})
            d["n_images"] += r["n"]
        per_cls = [per[k] for k in sorted(per)]

        per_split = [dict(r) for r in c.execute(
            """SELECT split, COUNT(*) n_images, COALESCE(SUM(n_boxes),0) n_boxes,
                      COALESCE(SUM(CASE WHEN excluded=1 THEN 1 ELSE 0 END),0) n_excluded
               FROM images GROUP BY split ORDER BY split""")]
        dist = [dict(r) for r in c.execute(
            """SELECT cid, COUNT(*) n FROM boxes b JOIN images i ON i.id=b.image_id
               WHERE i.excluded=0 GROUP BY cid ORDER BY cid""")]
        cross = [dict(r) for r in c.execute(
            """SELECT cls, cid, COUNT(*) n FROM boxes b
               JOIN images i ON i.id=b.image_id
               WHERE b.cid != i.expect_id AND i.expect_id >= 0 AND i.excluded=0
               GROUP BY cls, cid ORDER BY cls, n DESC""")]
        return {"images": total, "boxes": boxes, "flagged": flagged,
                "cross_images": cross_i, "badline_images": badline_i,
                "no_label": nolabel, "excluded_images": excl, "excluded_boxes": excl_boxes,
                "polygon_boxes": poly,
                "model_images": mrow["n"], "model_severe": mrow["severe"],
                "model_miss": mrow["miss"], "model_fp": mrow["fp"],
                "model_conf": mrow["conf"], "model_confuse": mrow["confuse"],
                "model_weak": mrow["weak"], "model_loc": mrow["loc"],
                "model_eval_at": get_meta("model_eval_at", ""),
                "per_class": per_cls, "per_split": per_split,
                "id_dist": dist, "cross": cross}


def _scope_where(cls: str = "", flag: str = "", q: str = "",
                 cid: int | None = None, split: str = "") -> tuple[str, list]:
    """构造 WHERE 子句（裸列名，images 表单独使用或带 i. 别名均可复用）。"""
    where, args = [], []
    if cls:
        where.append("cls=?")
        args.append(cls)
    if cid is not None:
        # 「含该类即列出」：有该类框的图，加上该类目录下的负样本（无框）
        where.append(
            "(EXISTS(SELECT 1 FROM boxes x WHERE x.image_id=images.id AND x.cid=?)"
            " OR (expect_id=? AND n_boxes=0))")
        args += [int(cid), int(cid)]
    if split:
        where.append("split=?")
        args.append(split)
    if flag == "cross":
        where.append("cross_boxes>0")
    elif flag == "badline":
        where.append("bad_lines>0")
    elif flag == "nolabel":
        where.append("no_label=1")
    elif flag == "excluded":
        where.append("excluded=1")
    elif flag == "active":
        where.append("excluded=0")
    elif flag == "any":
        where.append("(cross_boxes>0 OR bad_lines>0)")
    elif flag == "model":
        where.append("model_tag=1")
    elif flag in MODEL_FLAG_COLS:
        where.append(f"{MODEL_FLAG_COLS[flag]}>0")
    if q:
        where.append("(stem LIKE ? OR label_path LIKE ?)")
        args += [f"%{q}%", f"%{q}%"]
    return ("WHERE " + " AND ".join(where)) if where else "", args


def query_images(cls: str = "", flag: str = "", q: str = "",
                 page: int = 1, size: int = 60,
                 cid: int | None = None, split: str = "") -> dict:
    clause, args = _scope_where(cls, flag, q, cid, split)

    with _lock:
        c = connect()
        total = c.execute(f"SELECT COUNT(*) n FROM images {clause}", args).fetchone()["n"]
        order = "model_score DESC, cls, split, id" if flag.startswith("model") else "cls, split, id"
        rows = c.execute(
            f"""SELECT id,cls,split,stem,w,h,n_boxes,ids,expect_id,bad_lines,cross_boxes,
                       no_label,n_polygon,excluded,model_tag,model_tags,model_note,
                       model_level,model_score,model_gt,model_pred,model_miss,model_fp,
                       model_conf,model_confuse,model_weak,model_loc,model_pbox
                FROM images {clause} ORDER BY {order} LIMIT ? OFFSET ?""",
            args + [size, (page - 1) * size]).fetchall()
        items = [dict(r) for r in rows]
        # 一次性取回本页所有检测框，供网格直接叠加预览
        if items:
            ids = [it["id"] for it in items]
            marks = ",".join("?" * len(ids))
            box_map: dict[int, list] = {i: [] for i in ids}
            for b in c.execute(
                    f"""SELECT image_id,cid,cx,cy,bw,bh FROM boxes
                        WHERE image_id IN ({marks}) ORDER BY image_id,idx""", ids):
                box_map[b["image_id"]].append(
                    {"cid": b["cid"], "cx": b["cx"], "cy": b["cy"],
                     "bw": b["bw"], "bh": b["bh"]})
            for it in items:
                it["boxes"] = box_map.get(it["id"], [])
                it["ids"] = json.loads(it["ids"] or "[]")
    return {"total": total, "page": page, "size": size, "items": items}


def get_image(image_id: int) -> dict | None:
    with _lock:
        c = connect()
        row = c.execute("SELECT * FROM images WHERE id=?", (image_id,)).fetchone()
        if not row:
            return None
        boxes = c.execute(
            "SELECT idx,cid,cx,cy,bw,bh FROM boxes WHERE image_id=? ORDER BY idx",
            (image_id,)).fetchall()
    d = dict(row)
    d["ids"] = json.loads(d["ids"] or "[]")
    d["boxes"] = [dict(b) for b in boxes]
    return d


def image_path(image_id: int) -> str:
    with _lock:
        row = connect().execute(
            "SELECT img_path FROM images WHERE id=?", (image_id,)).fetchone()
    return row["img_path"] if row else ""


def mark_labeled(image_id: int) -> None:
    """该图已有标签文件（画框时可能是新建的），清掉"无标签"标记。"""
    with _lock:
        c = connect()
        c.execute("UPDATE images SET no_label=0 WHERE id=?", (image_id,))
        c.commit()


def mark_unlabeled(image_id: int) -> None:
    """撤销后标签文件被删掉，恢复成"无标签"状态。"""
    with _lock:
        c = connect()
        c.execute("UPDATE images SET no_label=1, label_path='' WHERE id=?", (image_id,))
        c.commit()


# ---------------- 排除标记（软删除） ----------------

def set_excluded(ids: list[int], on: bool = True) -> int:
    """给一批图片打上 / 取消「排除」标记。只动索引，不碰磁盘上的图片。"""
    ids = [int(i) for i in ids]
    if not ids:
        return 0
    target = 1 if on else 0
    marks = ",".join("?" * len(ids))
    with _lock:
        c = connect()
        changed = c.execute(
            f"SELECT COUNT(*) n FROM images WHERE id IN ({marks}) AND excluded<>?",
            ids + [target]).fetchone()["n"]
        c.execute(f"UPDATE images SET excluded=? WHERE id IN ({marks})",
                  [target] + ids)
        c.commit()
    return int(changed)


def set_excluded_scope(cls: str = "", flag: str = "", q: str = "",
                       on: bool = True, cid: int | None = None,
                       split: str = "") -> list[int]:
    """按筛选条件批量打 / 取消排除标记，返回实际变更的图片 id。"""
    clause, args = _scope_where(cls, flag, q, cid, split)
    cond = clause[len("WHERE "):] if clause else "1=1"
    target = 1 if on else 0
    with _lock:
        c = connect()
        ids = [r["id"] for r in c.execute(
            f"SELECT id FROM images WHERE ({cond}) AND excluded<>?",
            args + [target]).fetchall()]
        if ids:
            marks = ",".join("?" * len(ids))
            c.execute(f"UPDATE images SET excluded=? WHERE id IN ({marks})",
                      [target] + ids)
            c.commit()
    return ids


def excluded_keys() -> list[tuple[str, str, str]]:
    """已排除图片的 (归属组, 划分, 文件名)，用于重建索引后还原标记。"""
    with _lock:
        rows = connect().execute(
            "SELECT cls, split, stem FROM images WHERE excluded=1").fetchall()
    return [(r["cls"], r["split"] or "", r["stem"]) for r in rows]


def set_excluded_by_keys(keys: list[tuple], on: bool = True) -> int:
    keys = [tuple(k) for k in keys if k]
    if not keys:
        return 0
    target = 1 if on else 0
    with _lock:
        c = connect()
        c.executemany(
            "UPDATE images SET excluded=? WHERE cls=? AND split=? AND stem=?",
            [(target, k[0], (k[1] if len(k) > 1 else ""), k[-1]) for k in keys])
        c.commit()
        return c.execute(
            "SELECT COUNT(*) n FROM images WHERE excluded=1").fetchone()["n"]


# ---------------- 模型体检标记（重建索引后按文件名还原） ----------------
MODEL_FIELDS = ("model_tag", "model_tags", "model_note", "model_detail", "model_level",
                "model_score", "model_gt", "model_pred", "model_miss", "model_fp",
                "model_conf", "model_confuse", "model_weak", "model_loc", "model_pbox")


def model_marks() -> list[dict]:
    with _lock:
        rows = connect().execute(
            f"""SELECT cls, split, stem, {', '.join(MODEL_FIELDS)}
                FROM images WHERE model_tag=1""").fetchall()
    return [dict(r) for r in rows]


def restore_model_marks(rows: list[dict]) -> int:
    rows = [r for r in rows if r and r.get("stem")]
    if not rows:
        return 0
    sets = ", ".join(f"{k}=?" for k in MODEL_FIELDS)
    with _lock:
        c = connect()
        c.executemany(
            f"UPDATE images SET {sets} WHERE cls=? AND split=? AND stem=?",
            [[r.get(k, 0) for k in MODEL_FIELDS] + [r["cls"], r["split"] or "", r["stem"]]
             for r in rows])
        c.commit()
        return c.execute("SELECT COUNT(*) n FROM images WHERE model_tag=1").fetchone()["n"]


def update_image(image_id: int, boxes: list[tuple], bad_lines: int) -> None:
    """更新某图的检测框（改类后调用）。"""
    ids = sorted({b[0] for b in boxes})
    with _lock:
        c = connect()
        row = c.execute("SELECT expect_id FROM images WHERE id=?", (image_id,)).fetchone()
        expect = row["expect_id"] if row else -1
        cross = sum(1 for b in boxes if expect >= 0 and b[0] != expect)
        c.execute("DELETE FROM boxes WHERE image_id=?", (image_id,))
        c.executemany(
            "INSERT INTO boxes(image_id,idx,cid,cx,cy,bw,bh) VALUES(?,?,?,?,?,?,?)",
            [(image_id, i, b[0], b[1], b[2], b[3], b[4]) for i, b in enumerate(boxes)])
        c.execute(
            """UPDATE images SET n_boxes=?, ids=?, bad_lines=?, cross_boxes=?
               WHERE id=?""",
            (len(boxes), json.dumps(ids), bad_lines, cross, image_id))
        c.commit()


def ids_in_scope(cls: str = "", from_ids: list[int] | None = None) -> list[int]:
    """某作用域下现存的类别 id。"""
    where, args = [], []
    if cls:
        where.append("i.cls=?")
        args.append(cls)
    if from_ids:
        where.append(f"b.cid IN ({','.join('?' * len(from_ids))})")
        args += from_ids
    clause = ("WHERE " + " AND ".join(where)) if where else ""
    with _lock:
        rows = connect().execute(
            f"""SELECT b.cid cid, COUNT(*) n FROM boxes b JOIN images i ON i.id=b.image_id
                {clause} GROUP BY b.cid ORDER BY n DESC""", args).fetchall()
    return [dict(r) for r in rows]


# ---------------- 操作日志 / 撤销 ----------------

def log_op(kind: str, summary: str, payload: list[dict]) -> int:
    with _lock:
        c = connect()
        cur = c.execute(
            "INSERT INTO ops(ts,kind,summary,payload) VALUES(?,?,?,?)",
            (time.strftime("%Y-%m-%d %H:%M:%S"), kind, summary,
             json.dumps(payload, ensure_ascii=False)))
        c.commit()
        return int(cur.lastrowid)


def last_op() -> dict | None:
    with _lock:
        row = connect().execute(
            "SELECT * FROM ops ORDER BY id DESC LIMIT 1").fetchone()
    if not row:
        return None
    d = dict(row)
    d["payload"] = json.loads(d["payload"] or "[]")
    return d


def drop_op(op_id: int) -> None:
    with _lock:
        c = connect()
        c.execute("DELETE FROM ops WHERE id=?", (op_id,))
        c.commit()


def recent_ops(limit: int = 8) -> list[dict]:
    with _lock:
        rows = connect().execute(
            "SELECT id,ts,kind,summary FROM ops ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]
