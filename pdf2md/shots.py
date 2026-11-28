"""显式开启的嵌入截图 OCR：补搜索用替代文字，成段文字另给引用块，原图始终保留。

复用扫描页的 RapidOCR 实例。每张图只识别一次，最长边限制到 2000 像素；不把
界面标签猜成正文或表格，不再对整张截图做第二轮扫描件识别。失败、空结果、已有
文字层及扫描页都可安全回退到原来的图片导出。
"""
from __future__ import annotations

import math
import warnings
from types import SimpleNamespace

import pymupdf

from . import ocr
from .inline import escape_md

_MAX_SIDE = 2000
_MIN_SCALE = 2.0
_SCORE = 0.85
_ALT_MAX = 120
_warned: set[str] = set()


def _warn(kind: str, message: str) -> None:
    if kind not in _warned:
        warnings.warn(message, RuntimeWarning, stacklevel=3)
        _warned.add(kind)


def engine():
    """复用扫描页 OCR 引擎；仅在用户显式开启截图识别后调用。"""
    try:
        import cv2  # noqa: F401
        import numpy  # noqa: F401
        import rapidocr  # noqa: F401
        return ocr._load()
    except ImportError:
        _warn("missing", "截图 OCR 未安装可选依赖 rapidocr、onnxruntime，保留原图")
    except Exception as exc:
        _warn("engine", f"截图 OCR 引擎初始化失败，保留原图（{type(exc).__name__}: {exc}）")
    return None


def _scale(doc, im) -> float:
    """按原图密度识别，优先至少 144 dpi，但 2000 像素长边上限始终生效。"""
    width, height = im.x1 - im.x0, im.y1 - im.y0
    native = 0.0
    if im.xref:
        try:
            w = int(doc.xref_get_key(im.xref, "Width")[1])
            h = int(doc.xref_get_key(im.xref, "Height")[1])
            native = min(w / max(width, 1), h / max(height, 1))
        except (RuntimeError, ValueError, TypeError):
            pass
    return min(max(_MIN_SCALE, native), _MAX_SIDE / max(width, height, 1))


def _normal(text: str) -> str:
    return "".join(c for c in text.casefold() if c.isalnum())


def _duplicate(text, box, own) -> bool:
    x0, y0, x1, y1 = box
    overlap = [c for c in own if x0 - 1 <= c.cx <= x1 + 1 and y0 - 1 <= c.cy <= y1 + 1]
    if not overlap:
        return False
    known = _normal("".join(c.c for c in sorted(overlap, key=lambda c: c.x0)))
    target = _normal(text)
    if target and target in known:
        return True
    # OCR 错一两个字时仍应去重，但只覆盖一小块的标题不能让整行截图文字消失。
    coverage = (max(c.x1 for c in overlap) - min(c.x0 for c in overlap)) / max(x1 - x0, 1)
    return bool(target and len(known) >= 0.75 * len(target) and coverage >= 0.75)


def _lines(res, im, k: float, chars) -> list[tuple[str, tuple]]:
    """将可信 OCR 框映射回页面坐标，去掉已有文字层与重复检测框。"""
    boxes, texts, scores = (getattr(res, key, None) for key in ("boxes", "txts", "scores"))
    if any(item is None for item in (boxes, texts, scores)):
        return []
    own = [c for c in chars if c.c.strip() and im.x0 <= c.cx <= im.x1 and im.y0 <= c.cy <= im.y1]
    kept = []
    for box, text, score in zip(boxes, texts, scores):
        try:
            text = " ".join(str(text).split())
            points = [(float(p[0]), float(p[1])) for p in box]
            if len(points) != 4 or not all(math.isfinite(v) for p in points for v in p):
                continue
            score = float(score)
            (ax, ay), (bx, by) = points[:2]
            if not math.isfinite(score) or score < _SCORE or abs(math.degrees(math.atan2(by - ay, bx - ax))) > 10:
                continue
            if sum(c.isalnum() for c in text) < 2:
                continue
            bounds = (im.x0 + min(x for x, _ in points) * k, im.y0 + min(y for _, y in points) * k,
                      im.x0 + max(x for x, _ in points) * k, im.y0 + max(y for _, y in points) * k)
            x0, y0, x1, y1 = bounds
            if x1 <= x0 or y1 <= y0 or y1 - y0 > 1.5 * (x1 - x0):
                continue
            if _duplicate(text, bounds, own):
                continue
            if any(text == t and abs(x0 - b[0]) < 2 and abs(y0 - b[1]) < 2 for t, b in kept):
                continue
            kept.append((text, bounds))
        except (TypeError, ValueError, IndexError):
            continue
    rows = []
    for item in sorted(kept, key=lambda t: ((t[1][1] + t[1][3]) / 2, t[1][0])):
        _, box = item
        cy, height = (box[1] + box[3]) / 2, box[3] - box[1]
        if rows and cy - rows[-1][0] < 0.5 * min(height, rows[-1][1]):
            rows[-1][2].append(item)
        else:
            rows.append((cy, height, [item]))
    return [item for _, _, row in rows for item in sorted(row, key=lambda t: t[1][0])]


def _alt(lines) -> str:
    text = " ".join(dict.fromkeys(t for t, _ in lines))
    return text[:_ALT_MAX] + ("…" if len(text) > _ALT_MAX else "")


def _quote(lines, im, plain: bool = False) -> str:
    """只把明显的成段文字写成引用，保留行界；不猜标题、表格或代码结构。"""
    total = sum(len(t) for t, _ in lines)
    if len(lines) < 3 or total < 30:
        return ""
    left, right = min(b[0] for _, b in lines), max(b[2] for _, b in lines)
    width = right - left
    if width < 0.5 * (im.x1 - im.x0):
        return ""
    full = sum(len(t) for t, b in lines if b[2] - b[0] >= 0.6 * width and b[0] - left <= 0.1 * width)
    if full < 0.8 * total:
        return ""
    # 同高有多列是表单/界面标签，不能拼成一段阅读顺序看似可靠的文字。
    for (_, a), (_, b) in zip(lines, lines[1:]):
        if min(a[3], b[3]) - max(a[1], b[1]) > 0.4 * min(a[3] - a[1], b[3] - b[1]):
            return ""
    if plain:
        return "\n".join(text for text, _ in lines)
    return "> " + "\\\n> ".join(escape_md(text) for text, _ in lines)


def read(eng, doc, raw, im, *, plain_quote: bool = False) -> tuple[str, str]:
    """返回（纯文本替代文字, 可选引用块）。xref=0 支持由几张叠图合成的区域。

    不修改 raw。扫描页与有隐形 OCR 层的扫描件不重复识别；异常只提示一次并保留原图。
    """
    if eng is None or raw.scan or ocr.needs_ocr(raw):
        return "", ""
    try:
        import numpy as np

        page = doc[raw.pno - 1]
        clip = pymupdf.Rect(im.x0, im.y0, im.x1, im.y1) & page.rect
        if clip.is_empty or min(clip.width, clip.height) < 16:
            return "", ""
        z = _scale(doc, im)
        pix = page.get_pixmap(matrix=pymupdf.Matrix(z, z), alpha=False, colorspace=pymupdf.csRGB, clip=clip)
        rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 3)
        if int(rgb.max()) - int(rgb.min()) < 40:
            return "", ""
        result = eng(np.ascontiguousarray(rgb[:, :, ::-1]), use_det=True, use_cls=False, use_rec=True,
                     return_word_box=False, return_single_char_box=False)
        actual = SimpleNamespace(x0=clip.x0, y0=clip.y0, x1=clip.x1, y1=clip.y1)
        lines = _lines(result, actual, 1 / z, raw.chars)
        return (_alt(lines), _quote(lines, actual, plain_quote)) if lines else ("", "")
    except Exception as exc:
        _warn("read", f"截图 OCR 失败，保留原图（{type(exc).__name__}: {exc}）")
        return "", ""
