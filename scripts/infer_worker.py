# -*- coding: utf-8 -*-
"""常驻推理 worker —— 由 app 的「模型推理」功能拉起。

必须用装了 torch + ultralytics 的 Python 运行（见 core/infer.py 的环境探测）。
协议：stdin 一行一个 JSON 请求，stdout 一行一个 JSON 响应。

请求：
  {"cmd":"load","weights":"...","device":"auto|0|cpu","imgsz":640,"conf":0.25,"iou":0.45}
  {"cmd":"infer","req":1,"image":"...","conf":0.25,"iou":0.45,"imgsz":640}
  {"cmd":"ping"}
  {"cmd":"quit"}

响应：
  {"ok":true,"names":{"0":"..."},"task":"detect","device":"cuda:0","load_ms":123}
  {"ok":true,"req":1,"boxes":[{"pid":0,"cx":.5,"cy":.5,"bw":.2,"bh":.2,"conf":.91}],
   "w":1024,"h":768,"ms":18.4,"names":{...}}
  {"ok":false,"error":"..."}

注意：ultralytics / torch 会往 stdout 打印日志，会污染协议。所以启动时把真实
stdout 复制一份专门写协议，再把 fd 1 重定向到 stderr。
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

# ---- 保护协议通道 ----------------------------------------------------------
_OUT = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
os.dup2(2, 1)          # 之后所有 print / C 层 stdout 都进 stderr
sys.stdout = sys.stderr

os.environ.setdefault("YOLO_VERBOSE", "False")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

_STATE = {"model": None, "weights": "", "names": {}, "task": "", "device": "cpu"}


def emit(obj: dict) -> None:
    _OUT.write(json.dumps(obj, ensure_ascii=False) + "\n")
    _OUT.flush()


def _resolve_device(device: str) -> str:
    if not device or device == "auto":
        try:
            import torch
            return "0" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    if device in ("cpu", "CPU"):
        return "cpu"
    return str(device)


def cmd_load(req: dict) -> dict:
    from ultralytics import YOLO

    weights = req["weights"]
    if not os.path.isfile(weights):
        raise FileNotFoundError(f"权重文件不存在：{weights}")
    device = _resolve_device(str(req.get("device") or "auto"))
    t0 = time.time()
    model = YOLO(weights)
    # 先用一张 1x1 空白图触发一次前向，把 warmup 的耗时算进加载阶段
    try:
        import numpy as np
        model.predict(np.zeros((64, 64, 3), dtype="uint8"), imgsz=int(req.get("imgsz") or 640),
                      device=device, verbose=False)
    except Exception as e:      # warmup 失败不致命，真正推理时再报
        print(f"[warn] warmup failed: {e}", file=sys.stderr)
    _STATE.update(model=model, weights=weights, names=dict(model.names or {}),
                  task=str(model.task or "detect"), device=device)
    return {"ok": True, "names": {str(k): str(v) for k, v in _STATE["names"].items()},
            "task": _STATE["task"], "device": device,
            "load_ms": round((time.time() - t0) * 1000, 1)}


def cmd_infer(req: dict) -> dict:
    if _STATE["model"] is None:
        raise RuntimeError("模型尚未加载")
    image = req.get("image")
    if not image or not os.path.isfile(image):
        raise FileNotFoundError(f"图片不存在：{image}")
    conf = float(req.get("conf", 0.25))
    iou = float(req.get("iou", 0.45))
    imgsz = int(req.get("imgsz", 640))
    t0 = time.time()
    res = _STATE["model"].predict(image, conf=conf, iou=iou, imgsz=imgsz,
                                  device=_STATE["device"], verbose=False)
    ms = round((time.time() - t0) * 1000, 1)
    if not res:
        return {"ok": True, "req": req.get("req"), "boxes": [], "w": 0, "h": 0,
                "ms": ms, "names": {str(k): str(v) for k, v in _STATE["names"].items()}}
    r0 = res[0]
    h, w = r0.orig_shape[:2]
    boxes = []
    b = r0.boxes
    if b is not None and len(b):
        xywhn = b.xywhn.cpu().numpy()
        clses = b.cls.cpu().numpy()
        confs = b.conf.cpu().numpy()
        for (cx, cy, bw, bh), cid, cf in zip(xywhn, clses, confs):
            boxes.append({
                "pid": int(cid),
                "cx": float(cx), "cy": float(cy),
                "bw": float(bw), "bh": float(bh),
                "conf": round(float(cf), 4),
            })
    return {"ok": True, "req": req.get("req"), "boxes": boxes,
            "w": int(w), "h": int(h), "ms": ms,
            "names": {str(k): str(v) for k, v in _STATE["names"].items()}}


def main() -> None:
    emit({"ok": True, "hello": True, "pid": os.getpid(),
          "python": sys.executable, "version": sys.version.split()[0]})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:
            emit({"ok": False, "error": f"请求不是合法 JSON：{e}"})
            continue
        cmd = str(req.get("cmd") or "")
        try:
            if cmd == "ping":
                emit({"ok": True, "pid": os.getpid(), "loaded": _STATE["model"] is not None,
                      "weights": _STATE["weights"], "device": _STATE["device"],
                      "names": {str(k): str(v) for k, v in _STATE["names"].items()}})
            elif cmd == "load":
                emit(cmd_load(req))
            elif cmd == "infer":
                emit(cmd_infer(req))
            elif cmd == "quit":
                emit({"ok": True, "bye": True})
                return
            else:
                emit({"ok": False, "error": f"未知命令：{cmd}"})
        except Exception as e:                      # noqa: BLE001
            traceback.print_exc(file=sys.stderr)
            emit({"ok": False, "req": req.get("req"),
                  "error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
