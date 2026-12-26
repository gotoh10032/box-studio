# -*- coding: utf-8 -*-
"""YOLO 数据集处理工具 — 本地服务（零第三方依赖，仅用标准库）。

启动：  python server.py [端口]
访问：  http://127.0.0.1:8765

支持四类数据集：类别目录 / YOLO 划分 / VOC XML / COCO JSON。
「类别目录」与「YOLO 划分」可直接改标签；VOC / COCO，以及含多边形标注的
YOLO 数据集按只读处理：能浏览、按类筛选、标记排除、导出，但不改源标签。

另有「模型推理」：拉起一个装了 torch + ultralytics 的子进程加载 .pt 权重，
对当前图预测框（预览不落盘），确认后整图替换写入标签（可撤销）。
"""
from __future__ import annotations

import json
import mimetypes
import os
import sqlite3
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import config, editor, exporter, formats, indexer, infer, store  # noqa: E402
from core.paths import APP_DIR, LEGACY_DB_PATH, WEB_DIR, db_path_for  # noqa: E402

PORT = 8765
READONLY = bool(os.environ.get("YOLO_READONLY"))
# 这些接口会改写数据集里的标签文件，只读格式（VOC/COCO、多边形 YOLO）一律拒绝
LABEL_ENDPOINTS = {"/api/boxes", "/api/boxes/set", "/api/image-class",
                   "/api/remap", "/api/infer/apply"}
# 只读模式下拒绝所有会改动数据集的操作
WRITE_ENDPOINTS = LABEL_ENDPOINTS | {"/api/exclude", "/api/exclude/bulk",
                                     "/api/undo", "/api/export", "/api/config"}
mimetypes.add_type("image/webp", ".webp")

_write_lock = threading.Lock()
_dataset_cache: dict = {"root": "", "items": [], "ts": 0.0}


def _writable() -> bool:
    return not READONLY and bool(config.load().get("writable", True))


def _int_or_none(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _activate_db(root: str) -> None:
    """切到该数据集的索引库；首次使用旧版索引时原地迁移（保留排除标记）。"""
    target = db_path_for(root)
    if not target.exists() and LEGACY_DB_PATH.exists():
        try:
            src = sqlite3.connect(LEGACY_DB_PATH)
            row = src.execute("SELECT v FROM meta WHERE k='root'").fetchone()
            same = row and str(row[0]).lower() == str(Path(root)).lower()
            if same:
                target.parent.mkdir(parents=True, exist_ok=True)
                dst = sqlite3.connect(target)
                src.backup(dst)
                dst.close()
                print(f"[db] 已迁移旧索引 → {target.name}")
            src.close()
        except sqlite3.Error as e:
            print(f"[db] 旧索引迁移失败（不影响使用）：{e}")
    store.activate(target)


class Handler(BaseHTTPRequestHandler):
    server_version = "YoloBoxStudio/1.1"
    protocol_version = "HTTP/1.1"

    # ---------- 基础输出 ----------
    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send(code, body, "application/json; charset=utf-8")

    def _err(self, msg: str, code: int = 400) -> None:
        self._json({"ok": False, "error": str(msg)}, code)

    def log_message(self, fmt, *args):  # 只在出错时打日志，避免刷屏
        if args and str(args[1] if len(args) > 1 else "").startswith(("4", "5")):
            sys.stderr.write("[%s] %s\n" % (self.log_date_time_string(), fmt % args))

    # ---------- 路由 ----------
    def do_GET(self):
        try:
            u = urlparse(self.path)
            p, qs = u.path, parse_qs(u.query)

            if p in ("/", "/index.html"):
                return self._static("index.html")
            if p.startswith("/static/"):
                return self._static(p[len("/static/"):])
            if p.startswith("/img/"):
                return self._image(int(p.split("/")[2]))
            if p == "/api/state":
                return self._state()
            if p == "/api/datasets/browse":
                path = (qs.get("path") or [""])[0].strip().strip('"')
                if not path:
                    last = config.load().get("root")
                    path = Path(last).parent if last and Path(last).is_dir() else APP_DIR.parent
                try:
                    return self._json(infer.browse(str(path), folders_only=True))
                except (ValueError, OSError) as exc:
                    return self._err(exc)
            if p == "/api/datasets":
                return self._datasets(bool((qs.get("refresh") or [""])[0]))
            if p == "/api/images":
                return self._list(qs)
            if p.startswith("/api/items/"):
                return self._item(int(p.split("/")[3]))
            if p == "/api/ops":
                return self._json({"ok": True, "ops": store.recent_ops(10)})
            if p == "/api/infer":
                return self._json(infer.status(
                    refresh=bool((qs.get("refresh") or [""])[0])))
            if p == "/api/infer/browse":
                return self._json(infer.browse((qs.get("path") or [""])[0]))
            if p == "/api/health":
                return self._json({"ok": True, "time": time.time()})
            return self._err("未知路径 " + p, 404)
        except Exception as e:
            traceback.print_exc()
            return self._err(e, 500)

    def do_POST(self):
        with _write_lock:
            self._post()

    def _post(self):
        try:
            u = urlparse(self.path)
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            data = json.loads(raw or b"{}")
            p = u.path

            if p in WRITE_ENDPOINTS | {"/api/scan"}:
                current = config.load().get("root")
                if not current or data.get("dataset_root", current) != current:
                    return self._err("数据集已切换，请重新打开目录", 409)
            if READONLY and p in WRITE_ENDPOINTS:
                return self._err("当前为只读模式（YOLO_READONLY），已拒绝写入", 403)
            if p in LABEL_ENDPOINTS and not _writable():
                return self._err("当前数据集为只读格式，不支持修改标签（可浏览、筛选、导出）", 403)

            if p == "/api/scan":
                return self._scan()
            if p == "/api/datasets/open":
                return self._open_dataset(str(data.get("root") or ""))
            if p == "/api/boxes":
                r = editor.change_boxes(int(data["image_id"]), data.get("updates", []))
                return self._json(r)
            if p == "/api/boxes/set":
                r = editor.set_boxes(int(data["image_id"]), data.get("boxes", []))
                return self._json(r)
            if p == "/api/image-class":
                r = editor.set_image_class(int(data["image_id"]), int(data["cid"]))
                return self._json(r)
            if p == "/api/exclude":
                r = editor.set_excluded(int(data["image_id"]), bool(data.get("on", True)))
                return self._json(r)
            if p == "/api/exclude/bulk":
                sc = data.get("scope") or {}
                r = editor.set_excluded_scope(
                    bool(data.get("on", True)), sc.get("cls", ""),
                    sc.get("flag", ""), sc.get("q", ""),
                    _int_or_none(sc.get("cid")), sc.get("split", ""))
                return self._json(r)
            if p == "/api/remap":
                r = editor.remap(int(data["to_id"]), data.get("cls", ""),
                                 data.get("from_ids") or None,
                                 data.get("flag", ""), data.get("q", ""),
                                 bool(data.get("apply")),
                                 _int_or_none(data.get("cid")),
                                 data.get("split", "") or "")
                return self._json(r)
            if p == "/api/undo":
                return self._json(editor.undo_last())
            if p == "/api/infer/settings":
                try:
                    r = infer.save_settings(data or {})
                except ValueError as e:
                    return self._err(str(e), 400)
                return self._json({"ok": True, "settings": r, "status": infer.quick()})
            if p == "/api/infer/run":
                return self._run_infer(data)
            if p == "/api/infer/apply":
                return self._apply_infer(data)
            if p == "/api/export":
                r = exporter.export(data.get("out_dir", ""), data.get("ratio"),
                                    bool(data.get("include_empty", True)))
                return self._json(r)
            if p == "/api/config":
                cfg = config.load()
                if "classes" in data:
                    cfg["classes"] = data["classes"]
                if "root" in data:
                    cfg["root"] = data["root"]
                config.save(cfg)
                return self._json({"ok": True, "config": cfg})
            return self._err("未知路径 " + p, 404)
        except KeyError as e:
            return self._err(f"缺少参数 {e}", 400)
        except Exception as e:
            traceback.print_exc()
            return self._err(e, 500)

    do_HEAD = do_GET

    # ---------- 具体处理 ----------
    def _static(self, rel: str) -> None:
        path = (WEB_DIR / rel).resolve()
        if not str(path).startswith(str(WEB_DIR.resolve())) or not path.is_file():
            return self._err("文件不存在", 404)
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype.endswith("javascript"):
            ctype += "; charset=utf-8"
        self._send(200, path.read_bytes(), ctype)

    def _image(self, image_id: int) -> None:
        p = store.image_path(image_id)
        if not p or not os.path.exists(p):
            return self._err("图片不存在", 404)
        st = os.stat(p)
        etag = f'"{st.st_mtime_ns}-{st.st_size}"'
        if self.headers.get("If-None-Match") == etag:
            self.send_response(304)
            self.send_header("ETag", etag)
            self.end_headers()
            return
        ctype = mimetypes.guess_type(p)[0] or "image/jpeg"
        self._send(200, Path(p).read_bytes(), ctype,
                   {"ETag": etag, "Cache-Control": "max-age=3600"})

    def _state(self) -> None:
        cfg = config.load()
        classes = sorted(cfg.get("classes", []), key=lambda c: c["id"])
        st = store.stats()
        return self._json({
            "ok": True,
            "root": cfg["root"],
            "label_dir": cfg.get("label_dir"),
            "classes": classes,
            "format": cfg.get("format", ""),
            "format_label": cfg.get("format_label", ""),
            "writable": bool(cfg.get("writable", True)) and not READONLY,
            "readonly_reason": cfg.get("readonly_reason", ""),
            "scanned_at": store.get_meta("scanned_at", ""),
            "stats": st,
            "splits": cfg.get("split"),
            "default_export": str(APP_DIR / "output" / "yolo_dataset"),
            "readonly": READONLY,
            "datasets": _dataset_cache["items"],
            "scan_home": str(Path(cfg["root"]).parent),
            "ops": store.recent_ops(10),
            "infer": infer.quick(),
        })

    def _datasets(self, refresh: bool) -> None:
        cfg = config.load()
        root = Path(cfg["root"])
        home = root.parent if root.parent != root else root
        if refresh or not _dataset_cache["items"] or _dataset_cache["root"] != str(home):
            items = formats.discover(home, depth=4)
            # 当前数据集必须出现在列表里
            if not any(Path(i["path"]) == root for i in items):
                fmt = formats.detect(root) or ""
                items.insert(0, {"path": str(root), "name": root.name,
                                 "format": fmt,
                                 "format_label": formats.FORMAT_LABEL.get(fmt, fmt)})
            for i in items:
                i["active"] = Path(i["path"]) == root
            _dataset_cache.update(root=str(home), items=items, ts=time.time())
        return self._json({"ok": True, "items": _dataset_cache["items"],
                           "home": str(home)})

    def _open_dataset(self, root: str) -> None:
        root = root.strip().strip('"')
        if not root:
            return self._err("缺少 root 参数", 400)
        p = Path(root).expanduser().resolve()
        if not p.is_dir():
            return self._err(f"目录不存在：{p}", 400)
        fmt = formats.detect(p)
        if not fmt:
            return self._err(f"无法识别数据集格式：{p}", 400)

        previous = config.load()
        cfg = previous.copy()
        cfg["root"] = str(p)
        cfg["classes"] = []          # 换数据集后重新推断类别
        logs: list[str] = []
        try:
            _activate_db(str(p))
            res = indexer.scan(cfg, log=lambda m: logs.append(str(m)))
        except Exception as e:
            # 扫描失败：回到原来的数据集，避免留下半切换状态
            config.save(previous)
            _activate_db(previous["root"])
            traceback.print_exc()
            return self._err(f"载入失败，已恢复到原数据集：{e}", 400)
        _dataset_cache["items"] = []
        res["ok"] = True
        res["logs"] = logs
        res["stats"] = store.stats()
        res["root"] = cfg["root"]
        return self._json(res)

    def _list(self, qs: dict) -> None:
        r = store.query_images(
            cls=(qs.get("cls") or [""])[0],
            flag=(qs.get("flag") or [""])[0],
            q=(qs.get("q") or [""])[0],
            page=int((qs.get("page") or ["1"])[0]),
            size=min(200, int((qs.get("size") or ["60"])[0])),
            cid=_int_or_none((qs.get("cid") or [""])[0] or None),
            split=(qs.get("split") or [""])[0],
        )
        r["ok"] = True
        return self._json(r)

    def _item(self, image_id: int) -> None:
        img = store.get_image(image_id)
        if not img:
            return self._err("图片不存在", 404)
        return self._json({"ok": True, "item": img})

    def _run_infer(self, data: dict) -> None:
        """对一张图跑一次推理，只返回结果，不落盘。只读数据集也能用。"""
        iid = int(data["image_id"])
        img = store.get_image(iid)
        if not img:
            return self._err(f"图片不存在：{iid}", 404)
        try:
            r = infer.predict(img["img_path"], data.get("conf"), data.get("iou"),
                              data.get("imgsz"))
        except (ValueError, RuntimeError) as e:
            return self._err(str(e), 400)
        except FileNotFoundError as e:
            return self._err(str(e), 400)
        r["image_id"] = iid
        r["box_count"] = len(r["boxes"])
        r["can_apply"] = _writable()
        return self._json(r)

    def _apply_infer(self, data: dict) -> None:
        """把预测框整图替换写入标签（可撤销）。"""
        iid = int(data["image_id"])
        img = store.get_image(iid)
        if not img:
            return self._err(f"图片不存在：{iid}", 404)
        boxes = data.get("boxes") or []
        if not boxes:
            return self._err("预测结果为空，没有可写入的框", 400)
        meta = data.get("meta") or {}
        extra = []
        if meta.get("weights_name"):
            extra.append(str(meta["weights_name"]))
        if meta.get("conf") is not None:
            extra.append(f"conf {meta['conf']}")
        note = (f"{img['stem']}：应用模型预测 {len(boxes)} 个框"
                + (f"（{' · '.join(extra)}）" if extra else ""))
        r = editor.set_boxes(iid, boxes, kind="infer", note=note)
        r["applied"] = len(boxes)
        return self._json(r)

    def _scan(self) -> None:
        cfg = config.load()
        logs: list[str] = []
        res = indexer.scan(cfg, log=lambda m: logs.append(str(m)))
        res["ok"] = True
        res["logs"] = logs
        res["stats"] = store.stats()
        res["classes"] = cfg["classes"]
        res["root"] = cfg["root"]
        res["format"] = cfg.get("format", "")
        res["format_label"] = cfg.get("format_label", "")
        res["writable"] = bool(cfg.get("writable")) and not READONLY
        res["readonly_reason"] = cfg.get("readonly_reason", "")
        _dataset_cache["items"] = []
        return self._json(res)


def main() -> None:
    global PORT
    if len(sys.argv) > 1:
        PORT = int(sys.argv[1])
    cfg = config.load()
    _activate_db(cfg["root"])
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:
        print(f"端口 {PORT} 已被占用，可能已有一个实例在运行：http://127.0.0.1:{PORT}/")
        print("如需另开一个，请指定端口：python server.py 8766")
        sys.exit(1)
    url = f"http://127.0.0.1:{PORT}/"
    print("=" * 60)
    print("  YOLO 数据集处理工具")
    print(f"  工作目录 : {APP_DIR}")
    print("  请在浏览器中选择数据集根目录")
    print(f"  访问地址 : {url}")
    print("  关闭窗口或按 Ctrl+C 退出")
    print("=" * 60)
    threading.Timer(0.8, lambda: webbrowser.open(url)).start() if not os.environ.get("YOLO_NO_BROWSER") else None
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已退出")
    finally:
        infer.stop()
        srv.server_close()


if __name__ == "__main__":
    main()
