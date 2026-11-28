"""扫描件：页面只有一张铺满的图、没有文字层时，渲染后用 RapidOCR 识别，合成字形交给
后面的表格、正文识别，跟文字型 PDF 走同一条路。

1. 只做文字检测，按各行文字框的斜率估出倾角，把图转正——不转正横线会断成几截，
   同一行的字基线也对不齐；
2. 找表格框线：二值化后用细长的横、竖结构元素做开运算，留下的长直线就是框线。
   找到后从图上抹掉再识别，否则文字检测会把相邻两格的字连成一个框，各栏串在一起；
3. 完整识别，取每个字的框。字号按汉字的墨迹高度量（汉字几乎撑满字身），量不出的
   按连续汉字的平均字宽算，没有汉字的行按文字框高估（框高约是字号的 1.5 倍）。

RapidOCR（rapidocr + onnxruntime）是可选依赖，没装时扫描页按原样导出成图片。
"""
from __future__ import annotations

import math
import re
import statistics
import sys
import warnings
from dataclasses import dataclass

from .layout import make_lines
from .model import Char, Seg
from .text import is_cjk, norm_char

DPI = 200
_BOX_PER_SIZE = 1.5      # OCR 文字框高 / 字号
_FIG_SIDE = 40.0  # 插图最短边（pt）
_FIG_INK = 300.0  # 插图所需图形墨迹面积（pt²）
_FIG_GAP = 6.0    # 连接插图零件的最大缝隙（pt）
_FONT = "ocr"
_engine = None
_warned = False
_failure_warned = False
_stroke: dict[int, float] = {}   # id(Char) → 本行汉字的笔画粗细 / 字号，判粗体用
_numbered: set[int] = set()      # 以章节编号开头的行里的字（id），字号归档时不并进正文
_SECTION = re.compile(r"\d+(?:\.\d+)+\.?\s*\S")


@dataclass(slots=True)
class _Line:
    """识别出的一行：合成的字、逐字字心（补缝之前记下的）、文字框。判等宽用。"""
    chars: list[Char]
    marks: list[tuple[Char, float]]
    x0: float
    y0: float
    x1: float
    y1: float
    beta: float | None = None   # 字心距随字宽变化的弹性：比例字体为正，等宽字体在 0 上下
    se: float = 0.0
    pitch: float = 0.0          # 相邻两字的平均字心距
    pairs: int = 0
    kind: str = ""              # fixed / prop / weak / break，见 _classify
    cjk: int = 0


def needs_ocr(raw) -> bool:
    """整页被一张图盖住、一个字都没有：是扫描页。

    有文字层的不算：幻灯片的整页背景图、标题下面贴一整张流程截图，都是这种版面，
    OCR 一遍反而把截图里的字当成正文。
    """
    if any(not c.c.isspace() for c in raw.chars):
        return False
    area = raw.width * raw.height
    return any((i.x1 - i.x0) * (i.y1 - i.y0) > 0.6 * area for i in raw.imgs)


def _load():
    global _engine, _warned
    if _engine is None:
        try:
            from rapidocr import RapidOCR
        except ImportError:
            if not _warned:
                print("提示：有扫描页，未安装 rapidocr、onnxruntime，扫描页按图片导出", file=sys.stderr)
                _warned = True
            return None
        _engine = RapidOCR(params={"Global.log_level": "error"})
    return _engine


def _angle(boxes) -> float:
    """各行文字框上沿的倾角（度），取够长的行的中位数。"""
    angs = []
    for b in boxes if boxes is not None else []:
        (x0, y0), (x1, y1) = b[0], b[1]
        if x1 - x0 > 100:
            angs.append(math.degrees(math.atan2(y1 - y0, x1 - x0)))
    return statistics.median(angs) if angs else 0.0



def _rule_angle(gray) -> float | None:
    """用长框线的亚像素端点估倾角；文字检测框在小角度时常被量化成水平。

    只取接近横竖方向的长线，并要求多条线方向一致。无表格时回到文字框估角，
    避免一根装饰斜线带偏整页；中位数抵抗少量未与正文对齐的图形。
    """
    import cv2

    detected = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    candidates = []
    for x0, y0, x1, y1 in detected.reshape(-1, 4) if detected is not None else []:
        dx, dy = float(x1 - x0), float(y1 - y0)
        length = math.hypot(dx, dy)
        angle = (math.degrees(math.atan2(dy, dx)) + 45) % 90 - 45
        minimum = (60 if abs(dx) >= abs(dy) else 30) * DPI / 72
        if length >= minimum and abs(angle) <= 5:
            candidates.append((angle, length))
    if len(candidates) < 3:
        return None
    candidates.sort()
    middle = sum(weight for _, weight in candidates) / 2
    total = 0.0
    median = candidates[-1][0]
    for angle, weight in candidates:
        total += weight
        if total >= middle:
            median = angle
            break
    aligned = [(angle, weight) for angle, weight in candidates if abs(angle - median) <= 0.2]
    if len(aligned) < 3 or sum(w for _, w in aligned) < middle:
        return None
    return sum(angle * weight for angle, weight in aligned) / sum(w for _, w in aligned)


def _skew(gray, boxes) -> float:
    """整页倾角：有长框线按框线量，没有时退回文字框。"""
    angle = _rule_angle(gray)
    return _angle(boxes() if callable(boxes) else boxes) if angle is None else angle


def _rotate(img, angle: float):
    """按倾角转正；灰度图和彩色图（找插图用）转同一个角度，坐标才对得上。"""
    import cv2

    if 0.03 < abs(angle) <= 5:
        height, width = img.shape[:2]
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
        fill = 255 if img.ndim == 2 else (255, 255, 255)
        return cv2.warpAffine(img, matrix, (width, height), flags=cv2.INTER_CUBIC, borderValue=fill)
    return img


def _deskew(gray, boxes):
    """整幅扫描图转正，让 OCR 字框与恢复出的表格线使用同一套坐标。"""
    return _rotate(gray, _skew(gray, boxes))

def _flatten(gray, px: float):
    """除掉大号水印这类成片的浅灰底色，找框线前用。

    浅灰大字水印和框线叠在一起是相乘的效果，水印里的框线只比水印暗一截。直接按局部
    均值二值化，水印旁边的框线被拉低的均值吞掉、断成几截；水印笔画又和穿过它的竖线
    连成一块，按粗细整条丢掉。用直径约 4pt 的圆盘做灰度闭运算估底色：框线（1pt 上下）
    和正文笔画放不进圆盘，被抹成周围的底色；5pt 上下宽的水印笔画放得进，留在底色里。
    原图除以底色，水印变回白纸，框线的对比度复原。斜 45° 的笔画放不下同宽的方块，所以用圆盘。
    比 4pt 还细的水印留在图里，照旧交给后面按粗细去笔画、补被盖住竖线的规则。
    """
    import cv2
    import numpy as np

    size = int(4 * px) | 1
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    # 深色底（照片、深色色块）最多放大一倍，噪点不会被拉成线
    flat = cv2.divide(gray, np.maximum(bg, 128), scale=255)
    return np.where(bg < 240, flat, gray)


def _lines(gray, k: float) -> tuple[list[Seg], object]:
    """图里的横竖长直线（表格框线），返回 PDF 点坐标的线段和线条蒙版（像素）。

    横线至少约 30pt 长，字的笔画够不着；竖线允许短到一行格子高，但两端都得接上
    横线（格子的左右边），孤立的竖条是字的笔画、插图之类，不要。
    """
    import cv2
    import numpy as np

    # 浅灰色框线（#e0e0e0 一类）抗锯齿后只比底色暗十几级，阈值不能高
    bw = cv2.adaptiveThreshold(_flatten(gray, 1 / k), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 41, 4)
    px = 1 / k
    found: dict[bool, list] = {}
    masks: dict[bool, object] = {}
    for horiz, unit in ((True, int(30 * px)), (False, int(10 * px))):
        size = (unit, 1) if horiz else (1, unit)
        # 在开运算之前接两像素断口：开运算之后再接，浅线已经整段消失。
        # 只沿线方向闭运算，长度保持小于字间距，避免把正文笔画连成长线。
        closed = cv2.morphologyEx(bw, cv2.MORPH_CLOSE,
                                  np.ones((1, 3) if horiz else (3, 1), np.uint8))
        m = cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, size))
        masks[horiz] = m
        # 断开几个像素的（扫描噪点）接上
        joined = cv2.dilate(m, np.ones((1, 9) if horiz else (9, 1), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
        segs = []
        for i, (x, y, w, h, _a) in enumerate(stats[1:n], 1):
            # 扣掉膨胀多出来的长度
            if horiz:
                x, w = x + 4, w - 8
            else:
                y, h = y + 4, h - 8
            if horiz and w >= unit and h <= 12:
                segs.append((Seg(True, x * k, (x + w) * k, (y + h / 2) * k, max(h * k, 0.5)), i))
            elif not horiz and h >= unit and w <= 12:
                segs.append((Seg(False, y * k, (y + h) * k, (x + w / 2) * k, max(w * k, 0.5)), i))
        found[horiz] = (segs, labels)
    eps = 3.0
    # 框线粗细全页一致；比典型框线粗出一倍多的是压在表上的浅色水印、印章的笔画
    widths = sorted(s.width for s, _ in found[True][0] + found[False][0])
    thick = 2 * widths[len(widths) // 2] + 0.3 if widths else 99
    found[True] = ([(s, i) for s, i in found[True][0] if s.width <= thick], found[True][1])
    found[False] = ([(s, i) for s, i in found[False][0] if s.width <= thick], found[False][1])
    hs = [s for s, _ in found[True][0]]
    # 跨页表格被页边切开：竖线从页顶开始（到页底为止），那里没有横线。像文字层的
    # 续表一样在页边补一条，竖线才接得上
    page_h = gray.shape[0] * k
    cand = [v for v, _ in found[False][0]]
    edges: list[Seg] = []     # 页边补的线：图上没有像素，不进蒙版
    # 只认贴着页边的（页边距以内）：表格顶上那条框线淡到认不出时，竖线也是悬空的
    for edge, near in ((0.0, lambda v: v.a0 < 0.06 * page_h),
                       (page_h, lambda v: v.a1 > 0.94 * page_h)):
        # 末端已经接上横线的是封了口的表（页底那张表画完了），不是被页边切开的
        # 被切开的框线另一头总要连进表里（碰到或穿过一条横线）；页顶标题字的竖笔画不算
        cut = [v for v in cand if near(v) and v.a1 - v.a0 >= 20 and not any(
            h.a0 - eps <= v.pos <= h.a1 + eps and abs(h.pos - (v.a0 if edge == 0 else v.a1)) <= eps
            for h in hs) and any(h.a0 - eps <= v.pos <= h.a1 + eps and v.a0 + eps < h.pos <= v.a1 + eps
                                 for h in hs)]
        if len(cut) < 3:
            continue
        y = min(v.a0 for v in cut) if edge == 0 else max(v.a1 for v in cut)
        if not any(abs(h.pos - y) <= eps for h in hs):
            x0, x1 = min(v.pos for v in cut), max(v.pos for v in cut)
            if not any(h.a0 <= x0 + eps and h.a1 >= x1 - eps and
                       (h.pos < y if edge == 0 else h.pos > y) for h in hs):
                # 画在页边上、竖线拉到页边：和文字层续表的画法一致，续表判定才认得出
                edges.append(Seg(True, x0, x1, edge, 0.5))
                hs.append(edges[-1])
                for v in cut:
                    if edge == 0:
                        v.a0 = 0.0
                    else:
                        v.a1 = edge

    def touches(v: Seg, y: float) -> bool:
        return any(h.a0 - eps <= v.pos <= h.a1 + eps and abs(h.pos - y) <= eps for h in hs)

    def crosses(v: Seg) -> int:
        return sum(1 for h in hs if h.a0 - eps <= v.pos <= h.a1 + eps and v.a0 + eps < h.pos < v.a1 - eps)

    # 表格跨到下一页时竖线在页底悬空，或水印、扫描噪点把一端吃掉：穿过三条以上横线的
    # 也是框线，字的笔画穿不过这么多行
    keep_v = [(v, i) for v, i in found[False][0]
              if (touches(v, v.a0) and touches(v, v.a1))
              or ((touches(v, v.a0) or touches(v, v.a1)) and crosses(v) >= 3)
              or crosses(v) >= 5]
    vs = [v for v, _ in keep_v]
    # 短横线两端都得落在竖线上（格子的上下边）；悬空的短横是水印笔画、下划线
    def anchored(h: Seg, x: float) -> bool:
        return any(abs(v.pos - x) <= eps and v.a0 - eps <= h.pos <= v.a1 + eps for v in vs)

    keep_h = [(h, i) for h, i in found[True][0]
              if h.a1 - h.a0 >= 60 or (anchored(h, h.a0) and anchored(h, h.a1))]
    found[True] = (keep_h, found[True][1])
    hs = [h for h, _ in keep_h] + edges
    # 端点对齐：扫描出来的线头总会长出或短缺一两个像素，表格边框要严丝合缝
    for h in hs:
        for v in vs:
            if v.a0 - eps <= h.pos <= v.a1 + eps:
                if abs(h.a0 - v.pos) <= eps:
                    h.a0 = v.pos
                if abs(h.a1 - v.pos) <= eps:
                    h.a1 = v.pos
    for v in vs:
        for h in hs:
            if h.a0 - eps <= v.pos <= h.a1 + eps:
                if abs(v.a0 - h.pos) <= eps:
                    v.a0 = h.pos
                if abs(v.a1 - h.pos) <= eps:
                    v.a1 = h.pos
    # 蒙版：认下的横线 + 认下的竖线（别的竖条可能是字的笔画，不能抹）
    mask = np.zeros_like(bw)
    for horiz, ids in ((True, [i for _, i in found[True][0]]), (False, [i for _, i in keep_v])):
        if ids:
            mask[(masks[horiz] > 0) & np.isin(found[horiz][1], ids)] = 255
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    return hs + vs, mask


def _occluded(segs: list[Seg], chars: list[Char]) -> list[Seg]:
    """补被水印、印章盖住的那几段竖线。

    一条列界的竖线画了表格大半高度、唯独某几行断开，而断开的那一格左右两边都有字、
    没有一个字骑在列界上：那是水印把线盖掉了，不是合并格（合并格的字会跨过列界，
    或者右半边是空的）。
    """
    eps = 3.0
    hs = [s for s in segs if s.horiz]
    vs = [s for s in segs if not s.horiz]
    groups: list[list[Seg]] = []
    for v in sorted(vs, key=lambda v: v.pos):
        if groups and abs(v.pos - groups[-1][0].pos) <= eps:
            groups[-1].append(v)
        else:
            groups.append([v])
    out: list[Seg] = []
    for grp in groups:
        x = sum(v.pos for v in grp) / len(grp)
        top, bot = min(v.a0 for v in grp), max(v.a1 for v in grp)
        drawn = sum(v.a1 - v.a0 for v in grp)
        if len(grp) < 2 or drawn < 0.6 * (bot - top):
            continue
        ys = sorted({round(h.pos, 1) for h in hs
                     if h.a0 - eps <= x <= h.a1 + eps and top - eps <= h.pos <= bot + eps})
        for y0, y1 in zip(ys, ys[1:]):
            if any(v.a0 <= y0 + eps and v.a1 >= y1 - eps for v in grp):
                continue
            # 本行左右最近的竖线，限定取字的范围
            row_vs = [o.pos for o in vs if o.a0 <= y0 + eps and o.a1 >= y1 - eps]
            lx = max((p for p in row_vs if p < x - eps), default=None)
            rx = min((p for p in row_vs if p > x + eps), default=None)
            if lx is None or rx is None:
                continue
            band = [c for c in chars if y0 < c.cy < y1 and not c.c.isspace()]
            if any(c.x0 < x + 1 and c.x1 > x - 1 for c in band):
                continue
            if (any(lx < c.cx < x for c in band) and any(x < c.cx < rx for c in band)):
                out.append(Seg(False, y0, y1, x, grp[0].width))
    return out


_INK_PER_SIZE = 0.955   # 汉字墨迹高度 / 字号（宋体、黑体实测 0.94~0.97）


def _ink_size(clean, box, words, k: float) -> float | None:
    """按汉字的墨迹高度量字号：汉字几乎撑满字身，比 OCR 框高、逐字框宽都稳。

    只量汉字自己那几列：夹在中间的括号、斜杠比汉字高，西文有升部降部。
    框里混进的上下行笔画、残留的框线和墨迹主体之间隔着空白，取最密的一段连续墨迹；
    剩下的不到框高的四成（「一」「二」这种扁字、断开的笔画）就不用。
    不拿逐字框宽校验：RapidOCR 的逐字框是按识别时序估的，短行常比字窄三成。
    """
    import numpy as np

    cj = [w for w in words if len(w[0]) == 1 and is_cjk(w[0])
          and not (0xFF00 <= ord(w[0]) <= 0xFFEF or 0x3000 <= ord(w[0]) <= 0x303F)]
    if not cj:
        return None
    y0, y1 = max(int(min(p[1] for p in box)), 0), int(max(p[1] for p in box))
    cols = np.zeros(clean.shape[1], bool)
    for w in cj:
        cols[max(int(min(p[0] for p in w[2])), 0):int(max(p[0] for p in w[2])) + 1] = True
    dark = (clean[y0:y1][:, cols] < 160).sum(axis=1)
    on = np.flatnonzero(dark)
    if len(on) < 3:
        return None
    # 断开处按框高定：汉字自身笔画间的空隙（「三」的横与横）远小于行间空白
    cuts = np.flatnonzero(np.diff(on) > max(2, 0.12 * (y1 - y0)))
    runs = np.split(on, cuts + 1)
    best = max(runs, key=lambda r: dark[r[0]:r[-1] + 1].sum())
    h = best[-1] - best[0] + 1
    if h < 0.4 * (y1 - y0):
        return None
    return h * k / _INK_PER_SIZE


def _stroke_ratio(clean, box, words, k: float, size: float) -> float | None:
    """本行汉字的平均笔画粗细 / 字号。同一份文档里粗体比常规体粗出两三成。"""
    import cv2
    import numpy as np

    cj = [w for w in words if len(w[0]) == 1 and is_cjk(w[0])]
    if not cj or size <= 0:
        return None
    x0 = int(min(p[0] for w in cj for p in w[2]))
    x1 = int(max(p[0] for w in cj for p in w[2]))
    y0, y1 = int(min(p[1] for p in box)), int(max(p[1] for p in box))
    ink = (clean[max(y0, 0):y1, max(x0, 0):x1] < 128).astype(np.uint8)
    if ink.sum() < 10:
        return None
    dt = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    return 2 * float(dt[dt > 0].mean()) * k / size


def _size(words, k: float, box_h: float) -> float:
    """一行的字号：连续单个汉字的平均字宽；没有就按框高估。"""
    runs, cur = [], []
    for w in words:
        if len(w[0]) == 1 and is_cjk(w[0]):
            cur.append(w)
        else:
            if len(cur) >= 2:
                runs.append(cur)
            cur = []
    if len(cur) >= 2:
        runs.append(cur)
    if runs:
        best = max(runs, key=len)
        return (best[-1][2][1][0] - best[0][2][0][0]) * k / len(best)
    return box_h / _BOX_PER_SIZE


def _slanted(box) -> bool:
    """上沿倾角超过 10° 的文字框：斜放的水印。"""
    (bx0, by0), (bx1, by1) = box[0], box[1]
    return abs(math.degrees(math.atan2(by1 - by0, bx1 - bx0))) > 10


def _figure_boxes(rgb, gray, mask, boxes, k: float) -> list[list[float]]:
    """扫描页里的插图（截图、照片、示意图），返回像素坐标的外框。

    文字框、表格框线抹掉之后，剩下的墨迹分三种：
    - 图形证据：彩色或深色的像素。截图的界面、照片、图标、流程图的色块和箭头都是；
      水印（浅灰、不带色）和正文表格抹完以后一点不剩；
    - 底色：比纸色深、开运算（9pt 见方）去不掉的大片区域，截图的灰底面板之类。
      45° 的水印笔画、字的笔画都细，开运算一抹就没；
    - 文字底色：块里有字，块高不到字高的三倍（横幅、按钮、表头底纹、页码徽标），
      或字占了两成以上、除字以外颜色均匀（代码块的灰底）。这是排版给字垫的底，
      不算插图证据，只用来把同一张图的零件连起来。
    证据、底色、框线连成片（虚线、抹掉的字留下的缝按 _FIG_GAP 接上），够大、
    证据够多的才算插图。压在区域上或同一高度紧挨着的短文字框（图里的标签）收进来，
    正文长行不收：只擦到边的长行是图旁边的正文。
    """
    import cv2
    import numpy as np

    px = 1 / k
    page_area = gray.shape[0] * gray.shape[1]
    txt = np.zeros(gray.shape, np.uint8)
    for b in boxes:
        cv2.fillPoly(txt, [np.int32(np.round(np.asarray(b)))], 255)
    # 字形抗锯齿的边会溢出框外一两个像素
    txt = cv2.dilate(txt, np.ones((5, 5), np.uint8))
    low = rgb.min(axis=2).astype(np.int16)
    chroma = rgb.max(axis=2).astype(np.int16) - low
    dark = 255 - low
    free = (txt == 0) & (mask == 0)
    strong = free & ((chroma > 40) | (gray < 160))
    # 纸色按页面上最浅的那两成算：扫描纸不一定是纯白
    paper = float(np.percentile(dark, 20))
    side = int(9 * px)
    canvas = free & (cv2.morphologyEx((dark > paper + 12).astype(np.uint8), cv2.MORPH_OPEN,
                                      np.ones((side, side), np.uint8)) > 0)
    upright = [np.asarray(b, dtype=float) for b in boxes if not _slanted(b)]
    rects = [(b[:, 0].min(), b[:, 1].min(), b[:, 0].max(), b[:, 1].max()) for b in upright]
    n, lab, st, _ = cv2.connectedComponentsWithStats((strong | canvas).astype(np.uint8), connectivity=8)
    evidence = np.zeros(gray.shape, bool)
    for j in range(1, n):
        x, y, w, h, a = st[j]
        if a * k * k < 30:
            continue
        blob = lab[y:y + h, x:x + w] == j
        inner = [r for r in rects if x <= (r[0] + r[2]) / 2 <= x + w and y <= (r[1] + r[3]) / 2 <= y + h]
        if inner and _backdrop(blob, inner, txt[y:y + h, x:x + w], low[y:y + h, x:x + w],
                               chroma[y:y + h, x:x + w], x, y):
            continue
        evidence[y:y + h, x:x + w] |= blob
    gap = int(_FIG_GAP * px)
    conn = (strong | canvas | (mask > 0)).astype(np.uint8)
    conn = (cv2.morphologyEx(conn, cv2.MORPH_CLOSE, np.ones((1, gap), np.uint8))
            | cv2.morphologyEx(conn, cv2.MORPH_CLOSE, np.ones((gap, 1), np.uint8)))
    conn = cv2.dilate(conn, np.ones((7, 7), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(conn, connectivity=8)
    found = []
    for i in range(1, n):
        x, y, w, h, _a = st[i]
        if min(w, h) * k < _FIG_SIDE or w * h > 0.6 * page_area:
            continue
        ink = int((evidence[y:y + h, x:x + w] & (lab[y:y + h, x:x + w] == i)).sum())
        if ink * k * k < _FIG_INK:
            continue
        b = _grow([float(x), float(y), float(x + w), float(y + h)], rects)
        if b is not None:
            found.append(b)
    return [b for b in _union(found) if (b[2] - b[0]) * (b[3] - b[1]) <= 0.6 * page_area]


def _backdrop(blob, inner, txt, low, chroma, x0: int, y0: int) -> bool:
    """这块颜色是不是给字垫的底（横幅、按钮、表头、代码块），见 _figure_boxes。"""
    import cv2
    import numpy as np

    h, w = blob.shape
    th = max(min(r[2] - r[0], r[3] - r[1]) for r in inner)
    if h <= 3 * th:
        return True
    # 字所在的洞也算块的一部分：从块外沿泼水，泼不到的背景就是块里的洞
    pad = np.pad((~blob).astype(np.uint8), 1, constant_values=1)
    cv2.floodFill(pad, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 2)
    filled = blob | (pad[1:-1, 1:-1] == 1)
    if (txt[filled] > 0).mean() < 0.2:
        return False
    # 颜色是否均匀只看离字、离块边都有几个像素的内部，字的抗锯齿边和块边不算
    core = (cv2.erode(blob.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & \
        (cv2.dilate(txt, np.ones((7, 7), np.uint8)) == 0)
    if core.sum() < 50:
        return True
    spread = max(float(np.percentile(v, 95) - np.percentile(v, 5)) for v in (low[core], chroma[core]))
    return spread <= 40


def _grow(b: list[float], rects) -> list[float] | None:
    """把压在区域上的文字框、同一高度紧挨着的短标签收进区域。

    文字框大半在区域里的整个收进来；同一高度、紧挨着或只压进一点、不超过六个字高长的
    是图里的标签，也收。同一高度压进区域的长行是正文：区域切断了正文行，说明是夹在
    文字里的色块、印章之类，整个不算插图（返回 None），和矢量插图的判法一致。
    只擦到上下边的不算同一高度，是图上下的正文，不收。
    """
    for _ in range(4):
        grown = list(b)
        for r in rects:
            bw, bh = r[2] - r[0], r[3] - r[1]
            iw = min(b[2], r[2]) - max(b[0], r[0])
            ih = min(b[3], r[3]) - max(b[1], r[1])
            inside = iw > 0 and ih > 0 and iw * ih >= 0.5 * bw * bh
            if not inside:
                if ih < 0.6 * bh or iw <= -0.4 * bh:
                    continue
                if bw > 6 * bh:
                    if iw > 0:
                        return None
                    continue
            grown = [min(grown[0], r[0]), min(grown[1], r[1]), max(grown[2], r[2]), max(grown[3], r[3])]
        if grown == b:
            break
        b = grown
    return b


def _union(found: list[list[float]]) -> list[list[float]]:
    """互相压着的区域合成一个（截图上叠着的弹窗、收进标签后长到一起的两块）。"""
    out = [list(b) for b in found]
    merged = True
    while merged:
        merged = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                a, c = out[i], out[j]
                if a[0] < c[2] and c[0] < a[2] and a[1] < c[3] and c[1] < a[3]:
                    out[i] = [min(a[0], c[0]), min(a[1], c[1]), max(a[2], c[2]), max(a[3], c[3])]
                    out.pop(j)
                    merged = True
                    break
            if merged:
                break
    return sorted(out, key=lambda b: (b[1], b[0]))


def _crop(rgb, box: list[float], k: float, chars: list[Char]) -> tuple:
    """按区域裁出插图（转正后的彩色图，四周留 2pt），返回 (x0, y0, x1, y1, 替代文字, PNG)。

    导出分辨率和别的图片一样按 144dpi；图里认出的字按阅读顺序拼成替代文字。
    """
    import cv2

    pad = 2 / k
    h, w = rgb.shape[:2]
    x0, y0 = max(int(box[0] - pad), 0), max(int(box[1] - pad), 0)
    x1, y1 = min(int(math.ceil(box[2] + pad)), w), min(int(math.ceil(box[3] + pad)), h)
    part = rgb[y0:y1, x0:x1]
    scale = 144 / DPI
    part = cv2.resize(part, (max(int(part.shape[1] * scale), 1), max(int(part.shape[0] * scale), 1)),
                      interpolation=cv2.INTER_AREA)
    png = cv2.imencode(".png", cv2.cvtColor(part, cv2.COLOR_RGB2BGR))[1].tobytes()
    lines = sorted((ln for ln in make_lines(chars) if ln.text.strip()),
                   key=lambda ln: (round(ln.y0 / 4), ln.x0))
    text = " ".join(ln.text.strip() for ln in lines)
    return x0 * k, y0 * k, x1 * k, y1 * k, text, png


def _recognize(eng, image, **kwargs):
    """可选 OCR 推理失败不应使整份文档中断；提示一次后保留原图。"""
    global _failure_warned
    try:
        return eng(image, **kwargs)
    except Exception as exc:
        if not _failure_warned:
            warnings.warn(f"扫描 OCR 失败，保留原图（{type(exc).__name__}: {exc}）", RuntimeWarning)
            _failure_warned = True
        return None


def _read_results(clean, boxes, word_results, k: float, figs: list[list[float]]):
    """将逐字 OCR 框统一换成页坐标字符，初识别与表头补识共用。"""
    chars: list[Char] = []
    lines: list[_Line] = []
    inside: list[list[Char]] = [[] for _ in figs]
    for box, words in zip(boxes, word_results):
        # 斜放的水印（「版权所有」）转正后仍是斜框：OCR 会把它认成几个横跨整行的巨字，
        # 正文分行碰到这种字会退化成逐字排列。上沿倾角超过 10° 的整个丢掉
        if _slanted(box):
            continue
        # 落在插图里的字只进替代文字
        cx, cy = sum(p[0] for p in box) / len(box), sum(p[1] for p in box) / len(box)
        dest = next((inside[i] for i, f in enumerate(figs) if f[0] <= cx <= f[2] and f[1] <= cy <= f[3]),
                    chars)
        y0, y1 = min(p[1] for p in box) * k, max(p[1] for p in box) * k
        bx0, bx1 = min(p[0] for p in box) * k, max(p[0] for p in box) * k
        glyphs = [g for g in (norm_char(c) for w in words for c in w[0]) if g.strip()]
        if len(glyphs) >= 2 and y1 - y0 > 1.5 * (bx1 - bx0):
            # 竖着写的（窄表头格里一字一行的「序/号」）：OCR 给的是一个竖框，逐字框
            # 都叠在一起。按高度均分，每个字自成一行，表格单元格里再按行拼回来
            size = round((bx1 - bx0) / _BOX_PER_SIZE * 2) / 2
            step = (y1 - y0) / len(glyphs)
            for i, g in enumerate(glyphs):
                cy0 = y0 + i * step
                dest.append(Char(g, bx0, cy0, bx1, cy0 + step, cy0 + 0.85 * step, size, _FONT))
            continue
        size = round((_ink_size(clean, box, words, k) or _size(words, k, y1 - y0)) * 2) / 2
        ratio = _stroke_ratio(clean, box, words, k, size)
        base = y1 - 0.25 * (y1 - y0) / _BOX_PER_SIZE
        top = base - 0.85 * size
        line: list[Char] = []
        marks: list[tuple[Char, float]] = []
        for w in words:
            text, quad = w[0], w[2]
            x0, x1 = min(p[0] for p in quad) * k, max(p[0] for p in quad) * k
            glyphs = [g for g in (norm_char(c) for c in text) if g]
            if line and glyphs:
                p = line[-1]
                # 字间空出半个字以上是原文的空格；否则是 OCR 逐字框之间的缝，补齐，
                # 免得同一行被拆成几段。两个汉字（含全角标点）之间不会有空格，
                # 那是 OCR 逐字框估得不匀
                if (x0 - p.x1 > 0.5 * size and not p.c.isspace()
                        and not (is_cjk(p.c) and is_cjk(glyphs[0]))):
                    line.append(Char(" ", p.x1, top, x0, p.y1, base, size, _FONT))
                else:
                    p.x1 = max(p.x1, x0)
            step = (x1 - x0) / max(len(glyphs), 1)
            for i, g in enumerate(glyphs):
                line.append(Char(g, x0 + i * step, top, x0 + (i + 1) * step, base + 0.15 * size,
                                 base, size, _FONT))
                if not g.isspace():
                    marks.append((line[-1], x0 + (i + 0.5) * step))
        if dest is not chars:
            # 图里的字不参与字号归档（截图里的小字会把正文字号拉偏）
            dest += line
            continue
        if ratio is not None:
            for c in line:
                _stroke[id(c)] = ratio
        if _SECTION.match("".join(c.c for c in line).strip()):
            _numbered.update(id(c) for c in line)
        chars += line
        if marks:
            lines.append(_Line(line, marks, bx0, y0, bx1, y1))
    return chars, lines, inside


def _recover_headers(eng, clean, k: float, segs: list[Seg], chars: list[Char], raw):
    """框线表头有墨迹却没有字时，裁整条表头重检，只补原先空缺的区域。

    斜水印的大框可能吞掉正常表头，直接去掉斜框也就漏了真字。整带裁图改变检测上下文，
    比逐格只识别保留更多文字特征；既有文字、空白格和合并格不按固定词表猜补。
    """
    from .extract import PageRaw
    from .layout import _Grid
    import cv2
    import numpy as np

    if not segs or not chars:
        return [], []
    probe = PageRaw(raw.pno, raw.width, raw.height, chars=chars, segs=segs, scan=True)
    extra: list[Char] = []
    lines: list[_Line] = []
    height, width = clean.shape[:2]
    seen: list[tuple[float, float, float, float]] = []
    for table in _Grid(probe).build():
        if table.header_rows != 1 or table.header_h <= 0:
            continue
        top, bottom = table.y0 - table.header_h, table.y0
        # 只在真框线围出的表头带重检，不用推断出的无框线表头或跨页首行触发补识。
        if not all(any(not s.horiz and abs(s.pos - x) <= 1.2
                       and s.a0 <= top + 1.2 and s.a1 >= bottom - 1.2 for s in segs)
                   for x in (table.x0, table.x1)):
            continue
        if not all(any(s.horiz and abs(s.pos - y) <= 1.2
                       and s.a0 <= table.x0 + 1.2 and s.a1 >= table.x1 - 1.2 for s in segs)
                   for y in (top, bottom)):
            continue
        covered = {c for cell in table.header_cells if any(ln.text.strip() for ln in cell.lines)
                   for c in range(cell.col, cell.col + cell.colspan)}
        gaps = []
        for col, (left, right) in enumerate(zip(table.cols, table.cols[1:])):
            if col in covered:
                continue
            x0, x1 = max(0, int((left + 1) / k)), min(width, int((right - 1) / k))
            y0, y1 = max(0, int((top + 1) / k)), min(height, int((bottom - 1) / k))
            # 表线已抹掉；浅灰水印本身不足以触发重检，真正空格也不用额外跑模型。
            if x1 > x0 and y1 > y0 and np.count_nonzero(clean[y0:y1, x0:x1] < 160) >= 4 / k ** 2:
                gaps.append((left, right))
        if not gaps:
            continue
        x0, y0 = max(0, int((table.x0 - 2) / k)), max(0, int((top - 2) / k))
        x1 = min(width, int(math.ceil((table.x1 + 2) / k)))
        y1 = min(height, int(math.ceil((bottom + 2) / k)))
        result = _recognize(eng, cv2.cvtColor(clean[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR),
                            use_det=True, use_cls=False, use_rec=True,
                            return_word_box=True, return_single_char_box=True)
        if result is None or result.boxes is None or not result.word_results:
            continue
        boxes, word_results = [], []
        for local_box, words in zip(result.boxes, result.word_results):
            scores = [w[1] for w in words if w[0].strip()]
            if not scores or min(scores) < 0.8 or sum(scores) / len(scores) < 0.9 or _slanted(local_box):
                continue
            shifted = [(w[0], w[1], np.asarray(w[2], dtype=float) + (x0, y0)) for w in words]
            # 去线后检测框可能横跨数格，整框中心并不代表缺字所在位置。逐字归入
            # 原空格，分别收紧外框；已有格不会回填，也不会影响补字字号或制造跨格空格。
            for left, right in gaps:
                kept = [w for w in shifted if top < np.mean(w[2], axis=0)[1] * k < bottom
                        and left < np.mean(w[2], axis=0)[0] * k < right]
                if not kept:
                    continue
                points = np.concatenate([w[2] for w in kept])
                ax0, ay0 = np.min(points, axis=0)
                ax1, ay1 = np.max(points, axis=0)
                bx0, by0, bx1, by1 = ax0 * k, ay0 * k, ax1 * k, ay1 * k
                # 同一次重检也可能给出重复框；按位置去重，不能误删不同格里的同名表头。
                area = max((bx1 - bx0) * (by1 - by0), 1e-6)
                if any(max(0, min(bx1, d[2]) - max(bx0, d[0]))
                       * max(0, min(by1, d[3]) - max(by0, d[1]))
                       > 0.6 * min(area, (d[2] - d[0]) * (d[3] - d[1])) for d in seen):
                    continue
                seen.append((bx0, by0, bx1, by1))
                boxes.append(np.array([[ax0, ay0], [ax1, ay0], [ax1, ay1], [ax0, ay1]]))
                word_results.append(kept)
        found, found_lines, _ = _read_results(clean, boxes, word_results, k, [])
        extra += found
        lines += found_lines
    return extra, lines


def ocr_page(page, raw, figures: bool = False) -> bool:
    """识别扫描页，字和框线写进 raw。没装 OCR、没认出字时返回 False。

    figures：同时找页里的插图，裁好的图放进 raw.scan_figs，图里的字只进替代文字、
    不进正文。只在导出图片时打开；不导出图片时插图里的字照旧按正文输出。
    """
    # 初始化和推理同样可能因模型/运行时缺失失败，统一保留原页。
    eng = _recognize(lambda _: _load(), None)
    if eng is None:
        return False
    import cv2

    pix = page.get_pixmap(dpi=DPI, colorspace="gray", alpha=False)
    import numpy as np
    gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w).copy()
    angle = _rule_angle(gray)
    if angle is None:
        det = _recognize(eng, cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), use_det=True, use_rec=False, use_cls=False)
        if det is None:
            return False
        angle = _angle(getattr(det, "boxes", None))
    gray = _rotate(gray, angle)
    k = 72 / DPI
    segs, mask = _lines(gray, k)
    clean = gray.copy()
    clean[mask > 0] = 255
    # 参数会留在引擎里，显式恢复识别；水平页已转正，逐行方向分类会被水印误导成 180°
    res = _recognize(eng, cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR), use_det=True, use_rec=True, use_cls=False,
                     return_word_box=True, return_single_char_box=True)
    if res is None:
        return False
    if res.boxes is None or not len(res.boxes) or not res.word_results:
        return False
    figs: list[list[float]] = []
    if figures:
        cpix = page.get_pixmap(dpi=DPI, alpha=False)
        rgb = _rotate(np.frombuffer(cpix.samples, np.uint8).reshape(cpix.h, cpix.w, cpix.n)[:, :, :3].copy(),
                      angle)
        figs = _figure_boxes(rgb, gray, mask, res.boxes, k)
    chars, lines, inside = _read_results(clean, res.boxes, res.word_results, k, figs)
    if not chars:
        # 整页的字都在插图里（或一个字没认出）：整页按原图导出
        return False
    if figs:
        # 截图里的格线不能当表格：中点落在插图里的线段不要
        boxes = [[v * k for v in f] for f in figs]
        segs = [s for s in segs if not any(
            b[0] <= (s.a0 + s.a1) / 2 <= b[2] and b[1] <= s.pos <= b[3] if s.horiz
            else b[0] <= s.pos <= b[2] and b[1] <= (s.a0 + s.a1) / 2 <= b[3] for b in boxes)]
        raw.scan_figs = [_crop(rgb, f, k, cs) for f, cs in zip(figs, inside)]
    segs += _occluded(segs, chars)
    extra, extra_lines = _recover_headers(eng, clean, k, segs, chars, raw)
    raw.chars = chars + extra
    lines += extra_lines
    raw.segs = segs
    area = raw.width * raw.height
    raw.imgs = [i for i in raw.imgs if (i.x1 - i.x0) * (i.y1 - i.y0) <= 0.6 * area]
    raw.scan = True
    raw.ocr_lines = lines
    return True


def _tiers(weights: dict[float, int]) -> dict[float, float]:
    """标题字号分档：每轮取前后 8% 以内字数最多的字号当一档，档内的都并过去。

    量出的字号按 0.5 取整，同一级标题常散在相邻的两三个数上。从小到大串着并的话，
    档的基准落在最小的那个上，偏大的那头差出 8% 就单成一级。
    """
    left = dict(weights)
    snap: dict[float, float] = {}
    while left:
        dense = {v: sum(n for u, n in left.items() if abs(u / v - 1) < 0.08) for v in left}
        ref = max(left, key=lambda v: (dense[v], left[v], v))
        for u in [u for u in left if abs(u / ref - 1) < 0.08]:
            snap[u] = ref
            del left[u]
    return snap


def snap_sizes(raws) -> None:
    """OCR 量出的字号有一两成的抖动，标题分级前先归档。

    正文字号（字数最多的那档）上下两成以内的：笔画明显粗的是粗体（小标题、加粗的
    说明），字号照量出来的留着；其余都是正文，统一成正文字号。正文附近的小标题和
    比正文大得多的标题一起分档（_tiers）：同一级标题量出来可能一个在两成以内、一个在外面。
    """
    # 代码字号通常更小，篇幅还可能占多数；它不能决定正文档位，也不应被归到正文的字号。
    chars = [c for raw in raws if raw.scan for c in raw.chars if c.font == _FONT and not c.mono]
    if not chars:
        _stroke.clear()
        _numbered.clear()
        return
    count: dict[float, int] = {}
    for c in chars:
        if c.c.strip():
            count[c.size] = count.get(c.size, 0) + 1
    if not count:
        _stroke.clear()
        _numbered.clear()
        return
    body = max(count, key=lambda v: count[v])
    ratios = sorted(_stroke[id(c)] for c in chars if c.size == body and id(c) in _stroke)
    norm = ratios[len(ratios) // 2] if ratios else None
    near = [c for c in chars if 0.8 * body <= c.size <= 1.2 * body]
    for c in near:
        r = _stroke.get(id(c))
        if norm and r is not None and r > 1.2 * norm and c.c.strip():
            c.bold = True
    # 正文附近的粗体：比正文大一点的是小标题，字号照量的留着去分档；不比正文大的是加粗的正文
    # 带「1.2.3.」编号、又比正文大的不加粗小标题也算（字号只比正文大一成，靠编号认）。
    # 不先并成一个字号：加粗的说明、表头字多，会把真正的小标题拉成它的字号
    for c in near:
        if not (c.size > 1.04 * body and (c.bold or id(c) in _numbered)):
            c.size = body
    weights: dict[float, int] = {}
    for c in chars:
        if c.size > 1.04 * body:
            weights[c.size] = weights.get(c.size, 0) + bool(c.c.strip())
    snap = _tiers(weights)
    for c in chars:
        if c.size in snap:
            c.size = snap[c.size]
    _stroke.clear()
    _numbered.clear()


# 等宽字（代码、报文示例）。OCR 不给字体名，逐字框又都按一行的平均字宽画（RapidOCR 只定位
# 字心），量不出 i 和 m 谁宽谁窄。能用的是字心：比例字体里相邻两字的字心距跟着字宽走
# （il 挤、mw 宽），等宽字体每格一样。拿 Helvetica 的字宽当比例字体的参照，看字心距随字宽
# 变化的弹性：比例字体明显为正（CTC 定位会把差别压小，实测 0.4~1.0），等宽字体在 0 上下。
# 宋体、黑体里的西文也是等宽的（半角），所以还要跟正文里夹着的西文比字距：一样的是正文字体。
_widths: dict[str, float] = {}
_helv = None
_PUNCT = set("{}[]()<>/,;:\"'`")


def _width(c: str) -> float:
    """比例字体（Helvetica）里的字宽，单位是字号。"""
    global _helv
    w = _widths.get(c)
    if w is None:
        if _helv is None:
            import pymupdf
            _helv = pymupdf.Font("helv")
        w = _widths[c] = _helv.text_length(c, fontsize=1)
    return w


def _pitch(ln: _Line) -> None:
    """相邻两个西文字的字心距对 Helvetica 字宽回归，填 beta、se、pitch、pairs。

    跨空格的（字心距比中位数大一半以上）、挨着汉字的不算：汉字是另一种字体。
    """
    pairs = []
    for (a, xa), (b, xb) in zip(ln.marks, ln.marks[1:]):
        if not (is_cjk(a.c) or is_cjk(b.c)) and xb > xa:
            pairs.append((xb - xa, (_width(a.c) + _width(b.c)) / 2))
    if len(pairs) < 2:
        return
    med = statistics.median(d for d, _ in pairs)
    pairs = [(d, e) for d, e in pairs if 0.5 * med < d < 1.5 * med]
    n = len(pairs)
    if not n:
        return
    md = sum(d for d, _ in pairs) / n
    me = sum(e for _, e in pairs) / n
    ln.pitch, ln.pairs = md, n
    see = sum((e - me) ** 2 for _, e in pairs)
    # 全是数字（各字一样宽）之类，比例字体也排得一样匀，下不了结论
    if n < 3 or see < 1e-4:
        return
    slope = sum((e - me) * (d - md) for d, e in pairs) / see
    resid = sum((d - md - slope * (e - me)) ** 2 for d, e in pairs) / max(n - 2, 1)
    ln.beta = slope * me / md
    # 字心按 CTC 的列量化，字少时几个字心距可能碰巧一样，残差为 0 不代表有把握
    ln.se = max(math.sqrt(resid / see) * me / md, 0.05)


def _classify(ln: _Line) -> None:
    """fixed：够长、有把握是等宽；prop：有把握是比例字体；break：汉字开头（正文、标题、
    表格说明，代码行不这样起头）；weak：字太少或说不准（括号行、短词、OCR 认乱的行）。"""
    ln.cjk = sum(1 for c, _ in ln.marks if is_cjk(c.c))
    _pitch(ln)
    if is_cjk(ln.marks[0][0].c):
        ln.kind = "break"
    elif ln.beta is not None and ln.pairs >= 10 and ln.beta + 1.5 * ln.se < 0.25:
        ln.kind = "fixed"
    elif ln.beta is not None and ln.pairs >= 6 and ln.beta - 1.5 * ln.se > 0.15:
        ln.kind = "prop"
    else:
        ln.kind = "weak"


def _body_pitch(lines: list[_Line]) -> float | None:
    """正文里夹着的西文的字距；正文西文本身是等宽的（宋体）才有，否则 None。

    只看汉字开头、西文够长的行（「测试环境：https://…」、表格里的「格式：yyyy-MM-dd」），
    代码行不会以汉字起头。按字对数一半以上等宽才算：比例字体正文里偶尔夹一段行内代码的不算。
    """
    steady, uneven = [], 0
    for ln in lines:
        if ln.kind != "break" or ln.beta is None or ln.pairs < 10:
            continue
        if ln.beta + 1.5 * ln.se < 0.25:
            steady.append((ln.pitch, ln.pairs))
        else:
            uneven += ln.pairs
    total = sum(w for _, w in steady)
    if total <= uneven:
        return None
    acc = 0
    for p, w in sorted(steady):
        acc += w
        if acc >= total / 2:
            return p
    return None


def _chains(lines: list[_Line]) -> list[list[_Line]]:
    """上下挨着、左边对得上的候选行连成串。汉字开头的行、明显是比例字体的行截断
    压在它上面（左右有重叠）的串，自己不进串。"""
    done: list[list[_Line]] = []
    live: list[list[_Line]] = []
    for ln in sorted(lines, key=lambda a: (a.y0, a.x0)):
        h = ln.y1 - ln.y0
        stale = [ch for ch in live if ln.y0 - ch[-1].y1 > 3 * h]
        if ln.kind in ("break", "prop"):
            stale += [ch for ch in live if ch not in stale and ln.x0 < max(a.x1 for a in ch)
                      and ln.x1 > min(a.x0 for a in ch)]
        for ch in stale:
            live.remove(ch)
            done.append(ch)
        if ln.kind in ("break", "prop"):
            continue
        # 缩进最多二十来格；收尾的括号可以比串里最左的行再往左一两级
        for ch in live:
            left = min(a.x0 for a in ch)
            if left - 1.5 * h <= ln.x0 <= left + 10 * h:
                ch.append(ln)
                break
        else:
            live.append([ln])
    return done + live


def _split(chain: list[_Line]) -> list[list[_Line]]:
    """串里夹着汉字的行：字符串值是中文的代码行跟上下行贴着；隔开一截的是小标题、
    说明，从那里断开。"""
    steps = [b.y0 - a.y0 for a, b in zip(chain, chain[1:]) if not (a.cjk or b.cjk)]
    step = statistics.median(steps) if steps else 0.0
    pieces, cur = [], []
    for i, ln in enumerate(chain):
        if ln.cjk:
            gaps = ([ln.y0 - chain[i - 1].y0] if i else []) + (
                [chain[i + 1].y0 - ln.y0] if i + 1 < len(chain) else [])
            if not (len(gaps) == 2 and min(gaps) <= 1.4 * step and max(gaps) <= 2.6 * step):
                if cur:
                    pieces.append(cur)
                cur = []
                continue
        cur.append(ln)
    if cur:
        pieces.append(cur)
    return pieces


def _trim(piece: list[_Line], pitch: float) -> list[_Line]:
    """头尾没把握的行去掉；只有括号标点的（{ } ],）、字距和串里一致的西文行留着。"""
    def keep(ln: _Line) -> bool:
        return (ln.kind == "fixed" or all(c.c in _PUNCT for c, _ in ln.marks)
                or (not ln.cjk and ln.pairs >= 3 and abs(ln.pitch / pitch - 1) <= 0.03))
    while piece and not keep(piece[0]):
        piece = piece[1:]
    while piece and not keep(piece[-1]):
        piece = piece[:-1]
    return piece


def _regrid(ln: _Line, pitch: float) -> list[Char]:
    """等宽行的字排回整格：缩进、字间空格的个数按格数算（OCR 会把空格丢掉或并成一个）。
    只排第一个汉字之前的西文，汉字是回退的另一种字体，它和后面的字照 OCR 的框。"""
    head = []
    for c, x in ln.marks:
        if is_cjk(c.c):
            break
        head.append((c, x))
    for c, _ in ln.marks:
        c.mono = not is_cjk(c.c)
    if not head:
        return ln.chars
    cells = [0]
    for (_, a), (_, b) in zip(head, head[1:]):
        cells.append(cells[-1] + max(1, round((b - a) / pitch)))
    # 整行一起定格子的起点，比只看行首一个字稳
    x0 = sum(x - pitch * (i + 0.5) for (_, x), i in zip(head, cells)) / len(head)
    ref = head[0][0]
    out: list[Char] = []
    for k, ((c, _), i) in enumerate(zip(head, cells)):
        for s in range(cells[k - 1] + 1 if k else i, i):
            out.append(Char(" ", x0 + s * pitch, ref.y0, x0 + (s + 1) * pitch, ref.y1,
                            ref.base, ref.size, _FONT, mono=True))
        c.x0, c.x1 = x0 + i * pitch, x0 + (i + 1) * pitch
        out.append(c)
    last = head[-1][0]
    at = next(i for i, c in enumerate(ln.chars) if c is last)
    return out + ln.chars[at + 1:]


def _splice(raw, lines: list[_Line], new: dict[int, list[Char]]) -> None:
    """重排过的行换回 raw.chars，按行首字定位，行序不变。"""
    first = {id(ln.chars[0]): new[id(ln)] for ln in lines if id(ln) in new}
    drop = {id(c) for ln in lines if id(ln) in new for c in ln.chars}
    out: list[Char] = []
    for c in raw.chars:
        if id(c) in first:
            out += first[id(c)]
        elif id(c) not in drop:
            out.append(c)
    raw.chars = out


def mark_code(raws) -> None:
    """扫描页里认等宽字：标 mono（交给 blocks 认代码块），并按字距排回整格。

    逐行按字心距判等宽（_pitch）；上下挨着、左边对得上的连成串，串里等宽的字够多、
    字距又和正文里的西文不同的才算。正文西文的字距按全文统计，所以识别完全部页再做。
    """
    pages = [(raw, raw.ocr_lines) for raw in raws if getattr(raw, "ocr_lines", None)]
    for raw, _ in pages:
        raw.ocr_lines = []
    for _, lines in pages:
        for ln in lines:
            _classify(ln)
    ref = _body_pitch([ln for _, lines in pages for ln in lines])
    from .blocks import _LANGS
    for raw, lines in pages:
        new: dict[int, list[Char]] = {}
        found = []
        for chain in _chains(lines):
            for piece in _split(chain):
                fixed = [ln for ln in piece if ln.kind == "fixed"]
                n = sum(ln.pairs for ln in fixed)
                if n < 12:
                    continue
                pitch = sum(ln.pitch * ln.pairs for ln in fixed) / n
                piece = _trim(piece, pitch)
                # 正文字体本身的西文（宋体的半角）：字距和正文一样
                if (len(piece) == 1 and piece[0].cjk) or (ref and abs(pitch / ref - 1) < 0.035):
                    continue
                found.append(piece)
                for ln in piece:
                    new[id(ln)] = _regrid(ln, pitch)
        # 代码块右上角的语言标签（「JSON」）：字太少判不了等宽，按位置认
        for piece in found:
            top, left, h = piece[0].y0, min(a.x0 for a in piece), piece[0].y1 - piece[0].y0
            for ln in lines:
                text = "".join(c.c for c, _ in ln.marks).lower()
                if (id(ln) not in new and text in _LANGS and ln.x0 > left
                        and top - 1.5 * h <= ln.y0 <= top + 0.5 * h):
                    for c, _ in ln.marks:
                        c.mono = True
        if new:
            _splice(raw, lines, new)
