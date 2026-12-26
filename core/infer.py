# -*- coding: utf-8 -*-
"""模型推理：环境探测 + 常驻 worker 管理 + 类别映射。

设计要点
--------
1. 推理进程必须跑在装了 torch + ultralytics 的 Python 里，而主服务是零依赖
   的标准库程序，所以用「子进程 + JSON 行协议」通信（scripts/infer_worker.py）。
2. worker 常驻，模型只加载一次；换权重 / 换设备时才重新加载。避免每按一次
   快捷键都吃 5~10 秒的冷启动。
3. worker 崩了或超时自动重启，并把 stderr 尾部带进错误信息，便于定位。
4. 模型类别与数据集类别按「名字归一化」映射，映射不上的记下来给界面提示。
"""
from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import config
from .paths import APP_DIR, DATA_DIR, ensure_dirs

WORKER = APP_DIR / "scripts" / "infer_worker.py"
ENV_CACHE = DATA_DIR / "infer_env.json"

DEFAULT_WEIGHTS = ""

# 推理线程（加载成功后记历史）与 HTTP 线程（保存设置）都会写 config.json，加锁避免互相覆盖
_cfg_lock = threading.Lock()

DEFAULT = {
    "weights": DEFAULT_WEIGHTS,
    "python": "",            # 空 = 自动探测
    "device": "auto",        # auto | 0 | cpu
    "conf": 0.25,
    "iou": 0.45,
    "imgsz": 640,
    "history": [],           # [{path,name,size,mtime,used_at,names}]
}

_PY_HINTS = [
    APP_DIR / ".venv" / "Scripts" / "python.exe",
    APP_DIR / ".venv" / "bin" / "python",
]


# ---------------------------------------------------------------- 配置读写
def settings() -> dict:
    cfg = config.load()
    cur = cfg.get("infer") or {}
    out = {**DEFAULT, **{k: v for k, v in cur.items() if k in DEFAULT}}
    out["conf"] = _num(out.get("conf"), 0.25, 0.01, 0.99)
    out["iou"] = _num(out.get("iou"), 0.45, 0.05, 0.95)
    out["imgsz"] = int(_num(out.get("imgsz"), 640, 128, 2048))
    out["history"] = [h for h in (out.get("history") or []) if isinstance(h, dict) and h.get("path")]
    return out


def _num(v, dflt: float, lo: float, hi: float) -> float:
    try:
        return max(lo, min(hi, float(v)))
    except (TypeError, ValueError):
        return dflt


def save_settings(patch: dict) -> dict:
    cfg = config.load()
    cur = settings()
    if patch.get("weights"):
        w = str(patch["weights"]).strip().strip('"').strip("'")
        p = Path(w).expanduser()
        if not p.is_file():
            raise ValueError(f"权重文件不存在：{p}")
        if p.suffix.lower() not in (".pt", ".pth", ".onnx", ".engine"):
            raise ValueError(f"不支持的权重格式：{p.suffix}")
        cur["weights"] = str(p)
    if "python" in patch:
        py = str(patch.get("python") or "").strip().strip('"').strip("'")
        if py and not Path(py).is_file():
            raise ValueError(f"Python 解释器不存在：{py}")
        cur["python"] = py
    if "device" in patch:
        cur["device"] = str(patch["device"] or "auto")
    for k in ("conf", "iou"):
        if k in patch:
            cur[k] = _num(patch[k], cur[k], 0.01, 0.99)
    if "imgsz" in patch:
        cur["imgsz"] = int(_num(patch["imgsz"], cur["imgsz"], 128, 2048))
    cfg["infer"] = cur
    with _cfg_lock:
        config.save(cfg)
    return cur


def _remember(weights: str, names: dict, device: str) -> None:
    """把用过的权重记进历史（最新的排最前，最多 12 条）。"""
    cfg = config.load()
    cur = {**DEFAULT, **(cfg.get("infer") or {})}
    p = Path(weights)
    try:
        st = p.stat()
        item = {"path": str(p), "name": p.name, "size": st.st_size,
                "mtime": st.st_mtime, "used_at": time.time(),
                "names": len(names or {}), "parent": p.parent.name}
    except OSError:
        item = {"path": str(p), "name": p.name, "used_at": time.time(), "names": 0}
    hist = [h for h in (cur.get("history") or [])
            if str(h.get("path", "")).lower() != item["path"].lower()]
    hist.insert(0, item)
    cur["history"] = hist[:12]
    cur["weights"] = str(p)
    cfg["infer"] = cur
    with _cfg_lock:
        config.save(cfg)


# ---------------------------------------------------------------- 环境探测
def _find_pythons() -> list[str]:
    """候选解释器：配置指定 → 环境变量 → 常见位置 → 当前进程。"""
    out: list[str] = []
    seen: set[str] = set()

    def add(p: str | Path | None) -> None:
        if not p:
            return
        q = str(Path(p).expanduser())
        key = q.lower()
        if key in seen or not Path(q).is_file():
            return
        seen.add(key)
        out.append(q)

    add((config.load().get("infer") or {}).get("python"))
    add(os.environ.get("YOLO_INFER_PYTHON"))
    for h in _PY_HINTS:
        add(h)
    # conda 根目录下的其它 env
    for root in (Path.home() / "anaconda3/envs", Path.home() / "miniconda3/envs"):
        try:
            if not root.is_dir():
                continue
            for d in sorted(root.iterdir()):
                add(str(d / "python.exe"))
                add(str(d / "Scripts" / "python.exe"))
        except OSError:
            continue
    add(sys.executable)
    return out


def _cache_read() -> dict:
    try:
        return json.loads(ENV_CACHE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _cache_write(cache: dict) -> None:
    ensure_dirs()
    try:
        ENV_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


def probe(path: str, use_cache: bool = True) -> dict:
    """检测解释器是否具备 torch + ultralytics，结果带 mtime 缓存。"""
    p = Path(path)
    try:
        stamp = f"{p.stat().st_mtime:.0f}"
    except OSError:
        return {"path": path, "ok": False, "error": "解释器不存在"}
    cache = _cache_read() if use_cache else {}
    hit = cache.get(path.lower())
    if hit and hit.get("stamp") == stamp:
        return hit
    code = ("import json,sys\n"
            "d={'python':sys.executable,'version':sys.version.split()[0]}\n"
            "try:\n"
            "    import torch\n"
            "    d['torch']=torch.__version__; d['cuda']=bool(torch.cuda.is_available())\n"
            "except Exception as e:\n"
            "    d['error']='torch: '+str(e)\n"
            "try:\n"
            "    import ultralytics\n"
            "    d['ultralytics']=ultralytics.__version__\n"
            "except Exception as e:\n"
            "    d['error']=(d.get('error','')+'; ultralytics: '+str(e)).strip('; ')\n"
            "print(json.dumps(d))\n")
    info = {"path": str(p), "ok": False, "stamp": stamp}
    try:
        r = subprocess.run([str(p), "-c", code], capture_output=True, text=True,
                           timeout=90, encoding="utf-8", errors="replace")
        line = (r.stdout or "").strip().splitlines()[-1:] or [""]
        d = json.loads(line[0]) if line[0].startswith("{") else {}
        info.update({k: d.get(k) for k in ("version", "torch", "cuda", "ultralytics")})
        info["ok"] = bool(d.get("torch") and d.get("ultralytics"))
        if not info["ok"]:
            info["error"] = d.get("error") or (r.stderr or "缺少 torch / ultralytics").strip()[-300:]
    except subprocess.TimeoutExpired:
        info["error"] = "探测超时（90s）"
    except (OSError, json.JSONDecodeError) as e:
        info["error"] = f"{type(e).__name__}: {e}"
    cache[str(p).lower()] = info
    _cache_write(cache)
    return info


def _flat(probes: list[dict]) -> list[dict]:
    """候选列表里去掉 candidates 字段，否则会自我引用导致 JSON 序列化死循环。"""
    return [{k: v for k, v in p.items() if k != "candidates"} for p in probes]


def resolve_python(refresh: bool = False) -> dict:
    """挑一个可用的解释器；都没有时返回最后探测项并带可行建议。"""
    cands = _find_pythons()
    probes = []
    for c in cands:
        info = probe(c, use_cache=not refresh)
        probes.append(info)
        if info.get("ok"):
            info["source"] = "配置指定" if c == settings().get("python") else "自动探测"
            info["candidates"] = _flat(probes)
            return info
    best = dict(probes[0]) if probes else {"path": "", "ok": False, "error": "没有找到可用的 Python"}
    best["candidates"] = _flat(probes)
    best["error"] = (best.get("error") or "") + (
        "\n需要装有 torch + ultralytics 的 Python；可在设置里手动指定解释器路径")
    return best


# ---------------------------------------------------------------- worker
class _Worker:
    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None
        self.q: queue.Queue = queue.Queue()
        self.err: list[str] = []
        self.sig: tuple = ()      # (python, weights, device, imgsz)
        self.names: dict[str, str] = {}
        self.device = ""
        self.task = ""
        self.load_ms = 0.0
        self.error = ""
        self.lock = threading.Lock()

    # --- 进程生命周期 ---
    def _drain_err(self, pipe) -> None:
        try:
            for line in pipe:
                self.err.append(line.rstrip())
                if len(self.err) > 60:
                    del self.err[:20]
        except (ValueError, OSError):
            pass

    def _reader(self, pipe) -> None:
        try:
            for line in pipe:
                self.q.put(line)
        except (ValueError, OSError):
            pass
        finally:
            self.q.put(None)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        p = self.proc
        self.proc = None
        self.sig = ()
        self.names = {}
        self.device = ""
        self.task = ""
        if not p:
            return
        try:
            if p.poll() is None:
                p.stdin.write('{"cmd":"quit"}\n')      # type: ignore[union-attr]
                p.stdin.flush()                        # type: ignore[union-attr]
                p.wait(timeout=3)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            try:
                p.kill()
            except OSError:
                pass

    def _spawn(self, python: str) -> None:
        self.stop()
        self.q = queue.Queue()
        self.err = []
        flags = 0
        if os.name == "nt":
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["YOLO_VERBOSE"] = "False"
        env["PYTHONUTF8"] = "1"
        p = subprocess.Popen([python, "-u", str(WORKER)],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, cwd=str(APP_DIR),
                             text=True, encoding="utf-8", errors="replace",
                             bufsize=1, env=env, creationflags=flags)
        self.proc = p
        threading.Thread(target=self._reader, args=(p.stdout,), daemon=True).start()
        threading.Thread(target=self._drain_err, args=(p.stderr,), daemon=True).start()
        hello = self._read(30)
        if not hello or not hello.get("ok"):
            raise RuntimeError("推理进程启动失败：" + (self.tail_err() or "无响应"))

    def tail_err(self) -> str:
        return " | ".join(self.err[-6:])[-600:]

    def _read(self, timeout: float) -> dict | None:
        try:
            line = self.q.get(timeout=timeout)
        except queue.Empty:
            return None
        if line is None:
            return None
        line = line.strip()
        if not line.startswith("{"):
            return None
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            return None

    def request(self, payload: dict, timeout: float) -> dict:
        p = self.proc
        if not self.alive() or not p or not p.stdin:
            raise RuntimeError("推理进程已退出")
        try:
            p.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            p.stdin.flush()
        except (OSError, ValueError) as e:
            raise RuntimeError(f"写入推理进程失败：{e}") from e
        deadline = time.time() + timeout
        while time.time() < deadline:
            r = self._read(min(5.0, max(0.1, deadline - time.time())))
            if r is None:
                if not self.alive():
                    raise RuntimeError("推理进程崩溃：" + (self.tail_err() or "无输出"))
                continue
            # 跳过不匹配的旧响应（理论上不会有）
            if payload.get("req") is not None and r.get("req") not in (None, payload["req"]):
                continue
            return r
        raise RuntimeError(f"推理超时（{timeout:.0f}s）：" + (self.tail_err() or "无响应"))

    # --- 加载与推理 ---
    def load(self, python: str, weights: str, device: str, imgsz: int) -> dict:
        sig = (python, str(Path(weights)), device, int(imgsz))
        if self.alive() and self.sig == sig and self.names:
            return {"ok": True, "names": self.names, "task": self.task,
                    "device": self.device, "load_ms": self.load_ms, "cached": True}
        if not self.alive() or (self.proc and self.sig and self.sig[0] != python):
            self._spawn(python)
        r = self.request({"cmd": "load", "weights": str(weights), "device": device,
                          "imgsz": int(imgsz)}, timeout=300)
        if not r.get("ok"):
            self.error = str(r.get("error") or "加载失败")
            raise RuntimeError(self.error)
        self.names = {str(k): str(v) for k, v in (r.get("names") or {}).items()}
        self.device = str(r.get("device") or "")
        self.task = str(r.get("task") or "")
        self.load_ms = float(r.get("load_ms") or 0)
        self.sig = sig
        self.error = ""
        _remember(weights, self.names, self.device)
        return r

    def infer(self, image: str, conf: float, iou: float, imgsz: int, req: int = 1) -> dict:
        r = self.request({"cmd": "infer", "req": req, "image": str(image),
                          "conf": conf, "iou": iou, "imgsz": int(imgsz)}, timeout=300)
        if not r.get("ok"):
            raise RuntimeError(str(r.get("error") or "推理失败"))
        return r


_worker = _Worker()


def stop() -> None:
    _worker.stop()


# ---------------------------------------------------------------- 对外接口
def status(refresh: bool = False) -> dict:
    s = settings()
    w = Path(s["weights"]) if s.get("weights") else None
    info = {"ok": True, "settings": s,
            "weights": str(w) if w else "",
            "weights_name": w.name if w else "",
            "weights_exists": bool(w and w.is_file()),
            "weights_size": w.stat().st_size if (w and w.is_file()) else 0,
            "worker_alive": _worker.alive(),
            "worker_pid": _worker.proc.pid if _worker.alive() else 0,
            "loaded": _worker.alive() and bool(_worker.names),
            "device": _worker.device or s.get("device", "auto"),
            "names": _worker.names,
            "task": _worker.task,
            "load_ms": _worker.load_ms,
            "last_error": _worker.error,
            "worker_error": _worker.tail_err() if not _worker.alive() else "",
            "worker_script": str(WORKER),
            }
    py = resolve_python(refresh=refresh)
    info["python"] = py
    return info


def quick() -> dict:
    """不探测环境的轻量状态，供 /api/state 使用（避免每次开页面都跑子进程）。"""
    s = settings()
    w = Path(s["weights"]) if s.get("weights") else None
    return {"weights": str(w) if w else "",
            "weights_name": w.name if w else "",
            "weights_exists": bool(w and w.is_file()),
            "device": s.get("device", "auto"),
            "conf": s["conf"], "iou": s["iou"], "imgsz": s["imgsz"],
            "worker_alive": _worker.alive(),
            "loaded": _worker.alive() and bool(_worker.names),
            "names": _worker.names,
            "history": s.get("history") or []}


def predict(image_path: str, conf: float | None = None, iou: float | None = None,
            imgsz: int | None = None) -> dict:
    """对单张图推理，返回已映射到数据集类别 id 的框。"""
    s = settings()
    if not s.get("weights"):
        raise ValueError("尚未设置模型权重路径，请先在「模型设置」里指定")
    if not Path(s["weights"]).is_file():
        raise ValueError(f"权重文件不存在：{s['weights']}")
    py = resolve_python()
    if not py.get("ok"):
        raise ValueError("没有可用的推理环境（需要 torch + ultralytics）。\n"
                         + str(py.get("error") or ""))
    cfg = config.load()
    imgsz_eff = int(imgsz or s["imgsz"])
    with _worker.lock:
        _worker.load(py["path"], s["weights"], s.get("device", "auto"), imgsz_eff)
        r = _worker.infer(image_path, _num(conf if conf is not None else s["conf"], s["conf"], 0.01, 0.99),
                          _num(iou if iou is not None else s["iou"], s["iou"], 0.05, 0.95),
                          imgsz_eff)
    mapping, stats = map_classes(_worker.names, cfg.get("classes") or [])
    boxes = []
    dropped = 0
    for b in r.get("boxes") or []:
        cid = mapping.get(int(b["pid"]))
        if cid is None:
            dropped += 1
            continue
        boxes.append({"cid": int(cid), "pid": int(b["pid"]),
                      "cx": b["cx"], "cy": b["cy"], "bw": b["bw"], "bh": b["bh"],
                      "conf": b["conf"]})
    return {"ok": True, "boxes": boxes, "w": r.get("w"), "h": r.get("h"),
            "ms": r.get("ms"), "conf": conf if conf is not None else s["conf"],
            "iou": iou if iou is not None else s["iou"], "imgsz": imgsz_eff,
            "weights": s["weights"], "weights_name": Path(s["weights"]).name,
            "device": _worker.device, "names": _worker.names,
            "mapping": stats, "unmapped_boxes": dropped,
            "dropped": len(r.get("boxes") or []) and dropped}


def _norm_name(s: str) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", str(s).lower())


def map_classes(model_names: dict, classes: list[dict]) -> tuple[dict[int, int], dict]:
    """模型 pid → 数据集 cid。先按名字归一化匹配，再按同序号兜底。"""
    if not classes:
        return {}, {"by_name": 0, "by_id": 0, "unmapped": []}
    by_name = {_norm_name(c["name"]): c["id"] for c in classes}
    by_id = {c["id"]: c["id"] for c in classes}
    out: dict[int, int] = {}
    n_name = n_id = 0
    unmapped = []
    for pid_s, nm in model_names.items():
        pid = int(pid_s)
        key = _norm_name(nm)
        if key in by_name:
            out[pid] = by_name[key]
            n_name += 1
        elif pid in by_id:
            out[pid] = by_id[pid]
            n_id += 1
        else:
            unmapped.append(nm)
    return out, {"by_name": n_name, "by_id": n_id, "unmapped": unmapped}


# ---------------------------------------------------------------- 目录浏览
def browse(path: str = "", *, folders_only: bool = False) -> dict:
    """给权重选择器用：列出子目录和 .pt/.onnx/.engine 文件。"""
    p = Path(path).expanduser() if path else Path.home()
    p = p.resolve()
    if folders_only and not p.is_dir():
        raise ValueError(f"目录不存在：{p}")
    if p.is_file():
        p = p.parent
    if not p.is_dir():
        p = Path.home()
    dirs, files = [], []
    try:
        for d in sorted(p.iterdir(), key=lambda x: x.name.lower()):
            if d.name.startswith(".") or d.name in ("$RECYCLE.BIN", "System Volume Information"):
                continue
            try:
                if d.is_dir():
                    dirs.append({"name": d.name, "path": str(d)})
                elif not folders_only and d.suffix.lower() in (".pt", ".pth", ".onnx", ".engine"):
                    st = d.stat()
                    files.append({"name": d.name, "path": str(d), "size": st.st_size,
                                  "mtime": st.st_mtime})
            except OSError:
                continue
    except PermissionError:
        raise ValueError(f"没有权限读取：{p}") from None
    files.sort(key=lambda f: -f["mtime"])
    parent = str(p.parent) if p.parent != p else ""
    return {"ok": True, "path": str(p), "parent": parent, "dirs": dirs, "files": files,
            "drives": _drives()}


def _drives() -> list[str]:
    if os.name != "nt":
        return ["/"]
    out = []
    import ctypes
    mask = ctypes.windll.kernel32.GetLogicalDrives()
    for i, letter in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
        if not mask & (1 << i):
            continue
        d = f"{letter}:\\"
        if Path(d).exists():
            out.append(d)
    return out
