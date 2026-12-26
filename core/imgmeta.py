# -*- coding: utf-8 -*-
"""读取图片宽高——不依赖 Pillow，只解析文件头。"""
from __future__ import annotations

import struct
from pathlib import Path

# JPEG SOFn 段（含宽高的帧头）
_SOF = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


def image_size(path: Path) -> tuple[int, int] | None:
    """返回 (width, height)，失败返回 None。"""
    try:
        with path.open("rb") as f:
            head = f.read(32)
            if head[:2] == b"\xff\xd8":  # JPEG
                f.seek(2)
                while True:
                    b = f.read(1)
                    while b and b != b"\xff":
                        b = f.read(1)
                    if not b:
                        return None
                    marker = f.read(1)
                    while marker == b"\xff":
                        marker = f.read(1)
                    if not marker:
                        return None
                    m = marker[0]
                    if m in _SOF:
                        f.read(3)
                        seg = f.read(4)
                        if len(seg) < 4:
                            return None
                        h, w = struct.unpack(">HH", seg)
                        return w, h
                    if m in (0xD8, 0xD9) or 0xD0 <= m <= 0xD7:
                        continue
                    seg = f.read(2)
                    if len(seg) < 2:
                        return None
                    f.seek(struct.unpack(">H", seg)[0] - 2, 1)
            elif head[:8] == b"\x89PNG\r\n\x1a\n":
                f.seek(16)
                w, h = struct.unpack(">II", f.read(8))
                return w, h
            elif head[:2] == b"BM":
                f.seek(18)
                w, h = struct.unpack("<ii", f.read(8))
                return abs(w), abs(h)
            elif head[:4] == b"RIFF" and head[8:12] == b"WEBP":
                # 简化处理：交给浏览器，统计时可缺省
                return None
    except Exception:
        return None
    return None
