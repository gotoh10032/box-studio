# -*- coding: utf-8 -*-
"""数据集格式识别与统一读取。

支持四种布局，统一产出同一种 entry，交给 indexer 建索引：

1. classdir  一类一个目录（原有数据集）
       <root>/<类名>/images/*.jpg
       <root>/<类名>/labels_clean|labels/*.txt
2. yolo      标准 YOLO 划分
       <root>/images/{train,val,test} + <root>/labels/{train,val,test}
       <root>/{train,valid,test}/images + .../labels（Roboflow 导出）
       <root>/images + <root>/labels（不划分）
       类别名读 <root>/data.yaml
3. voc       Pascal VOC
       <root>/JPEGImages + <root>/Annotations/*.xml
4. coco      COCO
       <root>/<split>/_annotations.coco.json + 同目录图片

多变形（分割）标注按「外接矩形」读取，只读展示，不回写。
任何单条坏行只记 issue，不影响整份数据集。
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .imgmeta import image_size
from .paths import IMG_DIR_NAMES, IMG_EXT, LABEL_DIR_NAMES

FORMAT_LABEL = {
    "classdir": "类别目录",
    "yolo": "YOLO 划分",
    "voc": "VOC XML",
    "coco": "COCO JSON",
}

_SPLIT_NAMES = ("train", "val", "valid", "test", "trainval")
_NUM = re.compile(r"^-?\d+(\.\d+)?$")


# ---------------------------------------------------------------- 工具

def _has_images(d: Path) -> bool:
    try:
        for p in d.iterdir():
            if p.is_file() and p.suffix.lower() in IMG_EXT:
                return True
    except OSError:
        return False
    return False


def _flatten_dir(d: Path, checker, depth: int = 2) -> Path:
    """解压/打包留下的重复嵌套目录（JPEGImages/JPEGImages）自动向下钻。"""
    cur = d
    for _ in range(depth):
        if not cur.is_dir() or checker(cur):
            return cur
        try:
            kids = [p for p in cur.iterdir() if p.is_dir() and not p.name.startswith(".")]
        except OSError:
            return cur
        if len(kids) != 1:
            return cur
        cur = kids[0]
    return cur


def _norm(cx: float, cy: float, w: float, h: float) -> tuple | None:
    """裁剪到图内，返回 (cx,cy,w,h)；非法返回 None。"""
    if not all(isinstance(v, (int, float)) for v in (cx, cy, w, h)):
        return None
    w = min(max(w, 0.0), 1.0)
    h = min(max(h, 0.0), 1.0)
    if w <= 0 or h <= 0:
        return None
    cx = min(max(cx, w / 2), 1 - w / 2)
    cy = min(max(cy, h / 2), 1 - h / 2)
    return (round(cx, 6), round(cy, 6), round(w, 6), round(h, 6))


# ---------------------------------------------------------------- data.yaml

def _strip_comment(line: str) -> str:
    q = None
    for i, ch in enumerate(line):
        if ch in "'\"":
            q = None if q == ch else (ch if q is None else q)
        elif ch == "#" and q is None:
            return line[:i]
    return line


def _unquote(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"":
        return s[1:-1]
    return s


def parse_data_yaml(path: Path) -> tuple[int | None, dict[int, str]]:
    """极简 YAML 读取：只认 nc 与 names（列表式 / 字典式）。"""
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return None, {}
    nc = None
    names: dict[int, str] = {}
    lines = [_strip_comment(l) for l in text.splitlines()]
    for i, line in enumerate(lines):
        s = line.strip()
        if not s:
            continue
        if s.startswith("nc:"):
            v = s[3:].strip()
            if v.isdigit():
                nc = int(v)
        elif s.startswith("names:"):
            rest = s[len("names:"):].strip()
            if rest.startswith("{") and rest.endswith("}"):
                for item in rest[1:-1].split(","):
                    key, _, value = item.partition(":")
                    if _unquote(key).isdigit() and value.strip():
                        names[int(_unquote(key))] = _unquote(value)
            elif rest.startswith("["):
                buf = rest
                j = i
                while "]" not in buf and j + 1 < len(lines):
                    j += 1
                    buf += " " + lines[j].strip()
                buf = buf[buf.index("[") + 1: buf.rindex("]")] if "]" in buf else buf[1:]
                for k, item in enumerate(buf.split(",")):
                    nm = _unquote(item)
                    if nm:
                        names[k] = nm
            else:
                base = len(line) - len(line.lstrip())
                j = i + 1
                while j < len(lines):
                    ln = lines[j]
                    if not ln.strip():
                        j += 1
                        continue
                    ind = len(ln) - len(ln.lstrip())
                    if ind >= base and ln.strip().startswith("- "):
                        names[len(names)] = _unquote(ln.strip()[2:])
                        j += 1
                        continue
                    if ind <= base or ":" not in ln:
                        break
                    k, v = ln.strip().split(":", 1)
                    k, v = _unquote(k), _unquote(v)
                    if k.isdigit():
                        names[int(k)] = v
                    j += 1
    return nc, names


def _classes_from_names(names: dict[int, str]) -> list[dict]:
    return [{"id": i, "name": name, "dir": name, "pinned": True}
            for i, name in sorted(names.items())]


def _find_classes(root: Path) -> tuple[int | None, dict[int, str], str]:
    """在根目录找类别名：优先 data.yaml，其次任意含 names 的 yaml，最后 classes.txt。"""
    cands: list[Path] = []
    for n in ("data.yaml", "data.yml"):
        if (root / n).is_file():
            cands.append(root / n)
    for n in ("*.yaml", "*.yml"):
        for p in sorted(root.glob(n)):
            if p not in cands:
                cands.append(p)
    declared = None
    for p in cands:
        nc, names = parse_data_yaml(p)
        if declared is None and nc:
            declared = nc
        if names:
            return nc, names, p.name
    for txt in (root / "classes.txt", root / "labels" / "classes.txt", root / "obj.names"):
        if not txt.is_file():
            continue
        try:
            names = [ln.strip() for ln in txt.read_text(
                encoding="utf-8-sig", errors="replace").splitlines() if ln.strip()]
        except OSError:
            names = []
        if names:
            return len(names), {i: n for i, n in enumerate(names)}, txt.name
    return declared, {}, ""


# ---------------------------------------------------------------- 探测

def _coco_files(root: Path) -> list[Path]:
    for folder in (root, root / "annotations"):
        if not folder.is_dir():
            continue
        files = sorted(folder.glob("instances*.json")) or sorted(folder.glob("*annotations*.json"))
        if files:
            return files
    return sorted(root.glob("*/*_annotations.coco.json"))


def detect(root: Path) -> str | None:
    """快速判断 root 属于哪种格式，不做完整扫描。"""
    if not root.is_dir():
        return None
    # VOC：JPEGImages 与 Annotations 同级
    if (root / "JPEGImages").is_dir() and (
            (root / "Annotations").is_dir() or (root / "ImageSets").is_dir()):
        return "voc"
    # COCO：根或一级子目录里有 coco json
    if _coco_files(root):
        return "coco"
    if any((root / n).is_dir() for n in IMG_DIR_NAMES):
        return "yolo"
    if any((root / name / "images").is_dir() for name in _SPLIT_NAMES):
        return "yolo"
    if _has_images(root):
        return "yolo"
    kids = [d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")]
    if any(_has_images(d / n) for d in kids for n in IMG_DIR_NAMES if (d / n).is_dir()):
        return "classdir"
    if any(_has_images(d) for d in kids if d.name not in LABEL_DIR_NAMES):
        return "classdir"
    return None


def discover(root: Path, depth: int = 3) -> list[dict]:
    """在 root 下找所有「看起来是数据集」的目录（含 root 自身）。

    返回 [{path, name, format}]。用于界面上的数据集切换列表。
    """
    found: list[dict] = []
    seen: set[str] = set()

    def visit(d: Path, level: int) -> None:
        key = str(d.resolve()).lower()
        if key in seen:
            return
        seen.add(key)
        fmt = detect(d)
        if fmt:
            found.append({"path": str(d), "name": d.name, "format": fmt,
                          "format_label": FORMAT_LABEL.get(fmt, fmt)})
            return  # 命中的数据集不再往里钻，避免重复
        if level >= depth:
            return
        try:
            kids = sorted([x for x in d.iterdir()
                           if x.is_dir() and not x.name.startswith(".")])
        except OSError:
            return
        for k in kids:
            visit(k, level + 1)

    visit(root, 0)
    return found


# ---------------------------------------------------------------- classdir

def _pick_img_dir(cls_dir: Path) -> Path | None:
    for name in IMG_DIR_NAMES:
        d = cls_dir / name
        if d.is_dir() and _has_images(d):
            return d
    if _has_images(cls_dir):
        return cls_dir
    return None


def _pick_label_dir(cls_dir: Path, prefer: str) -> Path | None:
    order = [prefer] + [n for n in LABEL_DIR_NAMES if n != prefer]
    for name in order:
        d = cls_dir / name
        if d.is_dir():
            return d
    return None


def _scan_classdir(root: Path, cfg: dict, log) -> dict:
    from .yolo_io import parse_label_text

    class_dirs = sorted([d for d in root.iterdir()
                         if d.is_dir() and not d.name.startswith(".")])
    entries: list[dict] = []
    id_counter: dict[str, Counter] = {}
    label_dirs: dict[str, str] = {}
    prefer = cfg.get("label_dir") or "labels_clean"

    for cdir in class_dirs:
        img_dir = _pick_img_dir(cdir)
        if img_dir is None:
            log(f"[skip] {cdir.name}: 未找到图片目录")
            continue
        lbl_dir = _pick_label_dir(cdir, prefer) or cdir / prefer
        label_dirs[cdir.name] = str(lbl_dir) if lbl_dir else ""
        images = sorted([p for p in img_dir.iterdir()
                         if p.is_file() and p.suffix.lower() in IMG_EXT])
        counter: Counter = Counter()
        for img in images:
            lbl = (lbl_dir / f"{img.stem}.txt") if lbl_dir else None
            boxes: list[tuple] = []
            issues: list[dict] = []
            has_label = bool(lbl and lbl.exists())
            if has_label:
                try:
                    text = lbl.read_text(encoding="utf-8-sig", errors="replace")
                except OSError as exc:
                    raise ValueError(f"无法读取标签：{lbl}") from exc
                stat: dict = {}
                boxes, issues = parse_label_text(text, polygons="bbox", stats=stat)
            else:
                stat = {}
            for b in boxes:
                counter[b[0]] += 1
            entries.append({
                "cls": cdir.name, "split": "", "stem": img.stem,
                "img_path": str(img),
                "label_path": str(lbl),
                "boxes": boxes, "issues": issues,
                "polygon": int(stat.get("polygon", 0)),
                "has_label": has_label, "w": 0, "h": 0,
            })
        id_counter[cdir.name] = counter
        log(f"[scan] {cdir.name:<18} 图片 {len(images):>5}  框 {sum(counter.values()):>6}")

    # 类别 id 推断：先按配置固定，再按「目录出现最多的 id」，最后补空位
    classes: list[dict] = []
    pinned = {c["dir"]: c for c in cfg.get("classes", []) if c.get("dir")}
    used: set[int] = set()
    dir_to_id: dict[str, int] = {}
    pending: list[str] = []

    for name, c in pinned.items():
        if name in id_counter and isinstance(c.get("id"), int):
            dir_to_id[name] = int(c["id"])
            used.add(int(c["id"]))

    for name, counter in id_counter.items():
        if name in dir_to_id:
            continue
        if not counter:
            pending.append(name)
            continue
        cid = counter.most_common(1)[0][0]
        if cid in used:
            pending.append(name)
            continue
        dir_to_id[name] = cid
        used.add(cid)

    free = 0
    for name in pending:
        while free in used:
            free += 1
        dir_to_id[name] = free
        used.add(free)

    for name in [d.name for d in class_dirs]:
        if name not in dir_to_id:
            continue
        pin = pinned.get(name)
        classes.append({
            "id": dir_to_id[name],
            "name": (pin.get("name") if pin and pin.get("name") else name),
            "dir": name,
            "pinned": bool(pin),
        })
    classes.sort(key=lambda c: c["id"])

    for e in entries:
        e["expect_id"] = dir_to_id.get(e["cls"], -1)
    return {"format": "classdir", "entries": entries, "classes": classes,
            "label_dirs": label_dirs}


# ---------------------------------------------------------------- yolo

def _find_yolo_layout(root: Path) -> tuple[dict[str, tuple[Path, Path]], str]:
    """返回 ({split: (images_dir, labels_dir)}, 说明)。split 为空串表示不划分。"""
    layouts: dict[str, tuple[Path, Path]] = {}

    labels_root = None
    for name in ("labels", "labels_clean", "Labels"):
        if (root / name).is_dir():
            labels_root = root / name
            break
    images_root = None
    for name in IMG_DIR_NAMES:
        if (root / name).is_dir():
            images_root = root / name
            break
    # 形如 images/{train,val}, labels/{train,val}
    if images_root:
        labels_root = labels_root or root / "labels"
        subs = [d.name for d in images_root.iterdir() if d.is_dir()]
        picked = [s for s in _SPLIT_NAMES if s in subs and _has_images(images_root / s)]
        if picked:
            for s in picked:
                layouts[s] = (images_root / s, labels_root / s)
            return layouts, "images/labels 下按划分存放"
        if _has_images(images_root):
            layouts[""] = (images_root, labels_root)
            return layouts, "images/labels 同级，未划分"
    # 形如 {train,valid,test}/images
    for s in _SPLIT_NAMES:
        d = root / s
        if (d / "images").is_dir() and _has_images(d / "images"):
            layouts[s] = (d / "images", _pick_label_dir(d, "labels") or d / "labels")
    if layouts:
        return layouts, "按 train/valid/test 子目录存放"
    if _has_images(root):
        # 图片与标签混放时沿用原位置，纯图片目录则新建 labels。
        mixed = any(p.suffix.lower() in IMG_EXT and p.with_suffix(".txt").is_file()
                    for p in root.iterdir())
        layouts[""] = (root, labels_root or (root if mixed else root / "labels"))
    return layouts, ""


def _scan_yolo(root: Path, cfg: dict, log) -> dict:
    from .yolo_io import parse_label_text

    nc, names, src = _find_classes(root)
    classes = _classes_from_names(names)
    if src:
        log(f"[classes] 来自 {src}：{len(classes)} 个类别")


    layouts, note = _find_yolo_layout(root)
    if not layouts:
        raise ValueError(f"{root} 下未找到 images/labels 结构")

    entries: list[dict] = []
    label_used: dict[str, str] = {}
    n_poly_total = 0
    for split, (img_dir, lbl_dir) in layouts.items():
        images = sorted([p for p in img_dir.iterdir()
                         if p.is_file() and p.suffix.lower() in IMG_EXT])
        n_box = 0
        n_poly = 0
        for img in images:
            lbl = lbl_dir / f"{img.stem}.txt"
            has_label = lbl.is_file()
            boxes: list[tuple] = []
            issues: list[dict] = []
            stat: dict = {}
            if has_label:
                try:
                    text = lbl.read_text(encoding="utf-8-sig", errors="replace")
                except OSError as exc:
                    raise ValueError(f"无法读取标签：{lbl}") from exc
                boxes, issues = parse_label_text(text, polygons="bbox", stats=stat)
            n_box += len(boxes)
            n_poly += int(stat.get("polygon", 0))
            entries.append({
                "cls": "", "split": split, "stem": img.stem,
                "img_path": str(img),
                # 即便标签文件还不存在也记下目标路径，画框时据此新建
                "label_path": str(lbl),
                "boxes": boxes, "issues": issues,
                "polygon": int(stat.get("polygon", 0)),
                "has_label": has_label, "w": 0, "h": 0,
            })
        n_poly_total += n_poly
        label_used[split or "-"] = str(lbl_dir)
        log(f"[scan] {split or '(全部)':<10} 图片 {len(images):>5}  框 {n_box:>6}"
            + (f"  多边形 {n_poly}" if n_poly else ""))

    ids = {b[0] for e in entries for b in e["boxes"]}
    if nc and 0 < nc <= 10000:
        ids.update(range(nc))
    if not names and not ids:
        ids.add(0)
    classes.extend({"id": i, "name": f"class_{i}", "dir": f"class_{i}", "pinned": False}
                   for i in sorted(ids - names.keys()))
    classes.sort(key=lambda c: c["id"])
    return {"format": "yolo", "entries": entries, "classes": classes,
            "label_dirs": label_used, "note": note, "nc": nc,
            "polygon_total": n_poly_total}


# ---------------------------------------------------------------- voc

def _parse_voc_xml(p: Path) -> dict | None:
    try:
        tree = ET.parse(p)
    except (ET.ParseError, OSError):
        return None
    r = tree.getroot()
    fn = (r.findtext("filename") or p.stem).strip()
    size = r.find("size")
    w = h = 0
    if size is not None:
        try:
            w = int(float(size.findtext("width") or 0))
            h = int(float(size.findtext("height") or 0))
        except (TypeError, ValueError):
            w = h = 0
    objs: list[tuple[str, float, float, float, float]] = []
    bad = 0
    for obj in r.findall("object"):
        name = (obj.findtext("name") or "").strip()
        bb = obj.find("bndbox")
        if not name or bb is None:
            bad += 1
            continue
        try:
            x1 = float(bb.findtext("xmin")); y1 = float(bb.findtext("ymin"))
            x2 = float(bb.findtext("xmax")); y2 = float(bb.findtext("ymax"))
        except (TypeError, ValueError):
            bad += 1
            continue
        if x2 <= x1 or y2 <= y1:
            bad += 1
            continue
        objs.append((name, x1, y1, x2, y2))
    return {"filename": fn, "w": w, "h": h, "objs": objs, "bad": bad}


def _scan_voc(root: Path, cfg: dict, log) -> dict:
    ann = _flatten_dir(root / "Annotations", lambda d: any(d.glob("*.xml")))
    img_root = _flatten_dir(root / "JPEGImages", _has_images)
    if not ann.is_dir() or not img_root.is_dir():
        raise ValueError(f"{root} 缺少 Annotations / JPEGImages")

    # 图片名 → 实际路径（XML 里的 filename 常没有扩展名）
    img_map: dict[str, Path] = {}
    for p in img_root.iterdir():
        if p.is_file() and p.suffix.lower() in IMG_EXT:
            img_map[p.stem] = p

    xmls = sorted(ann.glob("*.xml"))
    log(f"[scan] VOC：{len(xmls)} 份 XML / {len(img_map)} 张图")

    if not xmls:
        # 只有图片没有标注（如空壳 VOC 目录）：按无标签图片列出，便于确认
        entries = []
        for stem, img in sorted(img_map.items()):
            wh = image_size(img) or (0, 0)
            entries.append({
                "cls": "", "split": "", "stem": stem,
                "img_path": str(img), "label_path": "",
                "boxes": [], "issues": [], "polygon": 0,
                "has_label": False, "w": wh[0], "h": wh[1],
            })
        log(f"[warn] {len(entries)} 张图没有任何 XML 标注")
        return {"format": "voc", "entries": entries, "classes": [],
                "label_dirs": {"Annotations": str(ann)}}

    with ThreadPoolExecutor(max_workers=12) as ex:
        parsed = list(ex.map(_parse_voc_xml, xmls))
    parsed = [p for p in parsed if p]

    # 类别名 → id：纯数字名直接用数字，否则按字母序连续编号
    all_names = sorted({o[0] for p in parsed for o in p["objs"]})
    numeric = all_names and all(_NUM.match(n) for n in all_names)
    if numeric:
        name_to_id = {n: int(float(n)) for n in all_names}
    else:
        name_to_id = {n: i for i, n in enumerate(all_names)}
    classes = [{"id": name_to_id[n], "name": n, "dir": n, "pinned": False}
               for n in all_names]
    classes.sort(key=lambda c: c["id"])

    # 划分：优先 ImageSets/Main/*.txt
    split_of: dict[str, str] = {}
    is_dir = root / "ImageSets" / "Main"
    if is_dir.is_dir():
        for f in is_dir.glob("*.txt"):
            label = f.stem
            if label not in _SPLIT_NAMES:
                continue
            for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
                stem = line.strip().split()[0] if line.strip() else ""
                if not stem:
                    continue
                # trainval 只在没有更具体的划分时使用
                if label == "trainval" and stem in split_of:
                    continue
                if label == "trainval":
                    split_of[stem] = "train"
                else:
                    split_of[stem] = label

    entries: list[dict] = []
    missing_img = 0
    for p in parsed:
        stem = Path(p["filename"]).stem
        img = img_map.get(stem)
        if img is None:
            missing_img += 1
            continue
        w, h = p["w"], p["h"]
        if not (w and h):
            wh = image_size(img)
            w, h = wh if wh else (0, 0)
        boxes: list[tuple] = []
        issues: list[dict] = []
        if p["bad"]:
            issues.append({"line": 0, "text": f"{p['bad']} 个非法 object", "type": "bad_object"})
        for name, x1, y1, x2, y2 in p["objs"]:
            if not (w and h):
                issues.append({"line": 0, "text": "缺少图片尺寸", "type": "no_size"})
                break
            nb = _norm((x1 + x2) / 2 / w, (y1 + y2) / 2 / h,
                       (x2 - x1) / w, (y2 - y1) / h)
            if nb is None:
                issues.append({"line": 0, "text": f"{name} 框越界", "type": "out_of_range"})
                continue
            boxes.append((name_to_id[name],) + nb)
        entries.append({
            "cls": "", "split": split_of.get(stem, ""), "stem": stem,
            "img_path": str(img), "label_path": str(ann / f"{stem}.xml"),
            "boxes": boxes, "issues": issues, "polygon": 0,
            "has_label": True, "w": w, "h": h,
            "_xml": True,
        })

    if missing_img:
        log(f"[warn] {missing_img} 份 XML 找不到对应图片，已跳过")
    return {"format": "voc", "entries": entries, "classes": classes,
            "label_dirs": {"Annotations": str(ann)}}


# ---------------------------------------------------------------- coco

def _scan_coco(root: Path, cfg: dict, log) -> dict:
    jsons = _coco_files(root)
    if not jsons:
        raise ValueError(f"{root} 下未找到 *_annotations.coco.json")

    # 先合并类别：同名归一类，id 按出现顺序连续编号
    name_to_id: dict[str, int] = {}
    for jp in jsons:
        try:
            data = json.loads(jp.read_text(encoding="utf-8", errors="replace"))
        except (json.JSONDecodeError, OSError):
            log(f"[warn] 无法解析 {jp.name}")
            continue
        for c in sorted(data.get("categories", []), key=lambda x: x.get("id", 0)):
            nm = str(c.get("name", "")).strip()
            if nm and nm not in name_to_id:
                name_to_id[nm] = len(name_to_id)
    classes = [{"id": i, "name": n, "dir": n, "pinned": False}
               for n, i in sorted(name_to_id.items(), key=lambda kv: kv[1])]

    entries: list[dict] = []
    for jp in jsons:
        split = jp.parent.name if jp.parent != root else ""
        if split.lower() == "annotations" or jp.stem.startswith("instances_"):
            split = jp.stem.removeprefix("instances_") if jp.stem.startswith("instances_") else ""

        try:
            data = json.loads(jp.read_text(encoding="utf-8", errors="replace"))
        except (json.JSONDecodeError, OSError):
            continue
        imgs = {im["id"]: im for im in data.get("images", [])}
        by_img: dict[int, list[tuple]] = {k: [] for k in imgs}
        bad = Counter()
        for a in data.get("annotations", []):
            iid = a.get("image_id")
            if iid not in imgs:
                bad["orphan"] += 1
                continue
            bb = a.get("bbox")
            cat = a.get("category_id")
            cat_name = next((c["name"] for c in data.get("categories", [])
                             if c.get("id") == cat), None)
            if not bb or len(bb) != 4 or cat_name not in name_to_id:
                bad["bad_anno"] += 1
                continue
            im = imgs[iid]
            w, h = im.get("width") or 0, im.get("height") or 0
            if not (w and h):
                bad["no_size"] += 1
                continue
            x, y, bw, bh = (float(v) for v in bb)
            nb = _norm((x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h)
            if nb is None:
                bad["out_of_range"] += 1
                continue
            by_img[iid].append((name_to_id[cat_name],) + nb)

        n_box = 0
        for iid, im in imgs.items():
            fname = im.get("file_name") or ""
            bases = (jp.parent, jp.parent / "images", root / split,
                     root / "images" / split, root / "images", root)
            p = next((base / name for name in (fname, Path(fname).name)
                      for base in bases if (base / name).is_file()
                      and (base / name).resolve().is_relative_to(root.resolve())), None)
            if p is None:
                bad["missing_img"] += 1
                continue
            boxes = by_img.get(iid, [])
            n_box += len(boxes)
            issues = []
            if bad.get("bad_anno") or bad.get("out_of_range"):
                issues.append({"line": 0, "text": f"JSON 内 {bad['bad_anno']+bad['out_of_range']} 条标注异常",
                               "type": "bad_anno"})
            entries.append({
                "cls": "", "split": split, "stem": p.stem,
                "img_path": str(p), "label_path": str(jp),
                "boxes": boxes, "issues": issues, "polygon": 0,
                "has_label": True, "w": int(im.get("width") or 0),
                "h": int(im.get("height") or 0),
            })
        log(f"[scan] {split or '(全部)':<10} 图片 {len(imgs):>5}  框 {n_box:>6}")
    return {"format": "coco", "entries": entries, "classes": classes,
            "label_dirs": {jp.parent.name: str(jp.parent) for jp in jsons}}


# ---------------------------------------------------------------- 入口

def scan_dataset(root: Path, cfg: dict, log=print) -> dict:
    """识别格式并读取全部数据。返回统一结果，供 indexer 组装索引。"""
    fmt = detect(root)
    if fmt is None:
        raise ValueError(f"{root} 不是可识别的数据集目录（尝试过类别目录 / YOLO / VOC / COCO）")
    log(f"[format] {FORMAT_LABEL.get(fmt, fmt)}　{root}")
    if fmt == "classdir":
        res = _scan_classdir(root, cfg, log)
    elif fmt == "voc":
        res = _scan_voc(root, cfg, log)
    elif fmt == "coco":
        res = _scan_coco(root, cfg, log)
    else:
        res = _scan_yolo(root, cfg, log)
    res["writable"], res["readonly_reason"] = _write_capability(fmt, res, root)
    res["format_label"] = FORMAT_LABEL.get(fmt, fmt)
    return res


def _write_capability(fmt: str, res: dict, root: Path) -> tuple[bool, str]:
    if fmt in ("classdir", "yolo"):
        n_poly = sum(e["polygon"] for e in res["entries"])
        if n_poly:
            return False, f"含 {n_poly} 条多边形标注，回写会丢失顶点，已锁定只读"
        if any(e["issues"] for e in res["entries"]):
            return False, "存在无法完整解析的标签，已锁定只读，请检查异常标注"
        paths = [Path(e["label_path"]) for e in res["entries"] if e["label_path"]]
        if any(p.name.lower() == "classes.txt" for p in paths):
            return False, "图片与类别文件 classes.txt 同名，已锁定只读"
        if len(set(paths)) != len(paths):
            return False, "多张图片共用同一个标签路径，已锁定只读"
        return True, ""
    return False, f"{FORMAT_LABEL.get(fmt, fmt)} 格式暂不支持回写源标注"
