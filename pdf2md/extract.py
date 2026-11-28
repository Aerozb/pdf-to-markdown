"""从 PDF 页面取出原始元素：字符、线段、色块、项目符号、图片、链接。"""
from __future__ import annotations

from array import array
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field, replace

import pymupdf

from .model import Box, Char, Img, Seg, Shape
from .glyphs import radical_char
from .image_state import trace_images
from .text import norm_char

TEXT_FLAGS = (pymupdf.TEXT_PRESERVE_WHITESPACE | pymupdf.TEXT_INHIBIT_SPACES
              | pymupdf.TEXT_MEDIABOX_CLIP | pymupdf.TEXT_ACCURATE_BBOXES)
_CF_STRIKE, _CF_BOLD, _CF_CLIPPED = 1, 8, 64
_MONO = ("courier", "consola", "menlo", "monaco", "mono", "lucidaconsole", "nsimsun",
         "inconsolata", "firacode", "sourcecode", "jetbrains", "cascadia", "andale",
         "fixedsys", "simsunfixed", "ocra", "ibmplexmono")
_BOLD = ("bold", "heavy", "black", "semibold", "demibold", "extrabold")
_LONG_HALF = 100.0  # 悬空线段超过这个长度就当真的是边框线，见 _prune


@dataclass
class RotLine:
    text: str
    bbox: tuple
    size: float
    chars: list[Char] = field(default_factory=list)
    direction: tuple[float, float] = (0.0, 1.0)
    wmode: int = 0


@dataclass
class PageRaw:
    pno: int
    width: float
    height: float
    chars: list[Char] = field(default_factory=list)
    rotated: list[RotLine] = field(default_factory=list)
    segs: list[Seg] = field(default_factory=list)
    boxes: list[Box] = field(default_factory=list)
    dots: list[Box] = field(default_factory=list)      # 矢量项目符号候选
    vectors: list[tuple] = field(default_factory=list)  # 其他矢量图形的外接框
    imgs: list[Img] = field(default_factory=list)
    shapes: list[Shape] = field(default_factory=list)  # 全部可见绘制路径，找插图用
    clipped: int = 0
    scan: bool = False      # 扫描页：文字来自 OCR（本程序识别的，或 PDF 自带的隐形文字层）
    scan_figs: list[tuple] = field(default_factory=list)
    ocr_lines: list = field(default_factory=list)


def _fontkey(name: str) -> str:
    name = name.split("+", 1)[-1]
    return name.lower().replace(" ", "").replace("-", "").replace("_", "")


def font_style(font: str, flags: int, cflags: int) -> tuple[bool, bool, bool]:
    k = _fontkey(font)
    bold = bool(flags & 16) or bool(cflags & _CF_BOLD) or any(w in k for w in _BOLD)
    italic = bool(flags & 2) or "italic" in k or "oblique" in k
    mono = bool(flags & 8) or any(w in k for w in _MONO)
    return bold, italic, mono


def _white(c) -> bool:
    # 代码块、斑马纹常用 #f8f8f8 一类极浅灰，只有接近纯白才算不可见
    return c is None or all(v > 0.995 for v in c[:3])


def _visible(color, opacity) -> bool:
    return color is not None and not _white(color) and (opacity is None or opacity > 0.05)


# Wingdings 等符号字体用 ASCII 码位画项目符号，按字体名换成真正的符号
_DINGBATS = {"l": "●", "n": "■", "o": "□", "p": "□", "q": "❑", "u": "◆", "v": "❖",
             "§": "▪", "Ø": "➢", "ü": "✓", "Ÿ": "•"}


def _backdrops(page: pymupdf.Page) -> list[pymupdf.Rect]:
    """页面上非白色的填充块和图片：白字只有压在这些上面才看得见。"""
    out = []
    for p in page.get_drawings():
        fill = p.get("fill")
        if fill is not None and not _white(fill) and (p.get("fill_opacity") or 1) > 0.05:
            out.append(p["rect"])
    for info in page.get_image_info():
        out.append(pymupdf.Rect(info["bbox"]))
    return out


def _scan_images(page: pymupdf.Page) -> list[pymupdf.Rect]:
    """盖住大半页的图片：扫描页的页面图像。"""
    area = page.rect.width * page.rect.height
    return [r for r in (pymupdf.Rect(i["bbox"]) & page.rect for i in page.get_image_info())
            if r.width * r.height > 0.6 * area]


def _text(page: pymupdf.Page, raw: PageRaw) -> None:
    pr = page.rect
    d = page.get_text("rawdict", flags=TEXT_FLAGS)
    backs: list | None = None
    scans: list | None = None
    for b in d["blocks"]:
        for ln in b.get("lines", []):
            dx, dy = ln["dir"]
            wmode = ln.get("wmode", 0)
            horiz = wmode == 0 and dx > 0.99 and abs(dy) < 0.02
            # 只保留明确竖排/直角旋转的文字；斜放水印不参与正文或表格识别。
            upright = wmode == 1 or abs(dx) < 0.02 and abs(dy) > 0.99
            if not horiz and not upright:
                continue
            line_start = len(raw.chars)
            for s in ln["spans"]:
                if s.get("alpha", 255) == 0:
                    # 隐形文字：扫描件 OCR 后叠在图片上的文字层要留，别处的是藏起来的，丢掉
                    if scans is None:
                        scans = _scan_images(page)
                    r = pymupdf.Rect(s["bbox"])
                    if not any(r.intersects(q) for q in scans):
                        continue
                    raw.scan = True
                if s.get("char_flags", 0) & _CF_CLIPPED:
                    raw.clipped += sum(1 for ch in s["chars"] if not ch["c"].isspace())
                    continue
                col = s.get("color", 0)
                if s.get("alpha", 255) != 0 and all(((col >> k) & 0xFF) >= 0xF0 for k in (0, 8, 16)):
                    # 白字：底下没有色块、图片垫着就是看不见的（幻灯片里藏在页面外的备注）
                    if backs is None:
                        backs = _backdrops(page)
                    r = pymupdf.Rect(s["bbox"])
                    mid = pymupdf.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)
                    if not any(mid in b for b in backs):
                        continue
                bold, italic, mono = font_style(s["font"], s["flags"], s.get("char_flags", 0))
                strike = bool(s.get("char_flags", 0) & _CF_STRIKE)
                ding = "wingding" in s["font"].lower() or "webding" in s["font"].lower()
                for ch in s["chars"]:
                    c = _DINGBATS.get(ch["c"], ch["c"]) if ding else ch["c"]
                    c = radical_char(page, ch["bbox"], c) if 0x2F00 <= ord(c) <= 0x2FD5 else norm_char(c)
                    if not c:
                        continue
                    x0, y0, x1, y1 = ch["bbox"]
                    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                    if not (pr.x0 - 1 <= cx <= pr.x1 + 1 and pr.y0 - 1 <= cy <= pr.y1 + 1):
                        continue
                    for cc in c:
                        raw.chars.append(Char(cc, x0, y0, x1, y1, ch["origin"][1], s["size"],
                                              s["font"], bold, italic, mono, strike))
            if not horiz and len(raw.chars) > line_start:
                original = raw.chars[line_start:]
                x0 = min(c.x0 for c in original)
                y0 = min(c.y0 for c in original)
                x1 = max(c.x1 for c in original)
                y1 = max(c.y1 for c in original)
                # 表格依赖字心落格：把一条旋转行收拢在原框内，按原文字顺序排开，
                # 原框和真实字号保留，正文阶段再按竖排列序读。页面/图片坐标不旋转。
                step = (x1 - x0) / len(original)
                chars = [replace(c, x0=x0 + i * step, x1=x0 + (i + 1) * step,
                                 y0=y0, y1=y1, base=(y0 + y1) / 2)
                         for i, c in enumerate(original)]
                raw.chars[line_start:] = chars
                raw.rotated.append(RotLine("".join(c.c for c in chars), (x0, y0, x1, y1),
                                           max(c.size for c in chars), chars, (dx, dy), wmode))
    raw.rotated = _join_rotated(raw.rotated)


def _join_rotated(lines: list[RotLine]) -> list[RotLine]:
    """竖排字体（wmode=1）常被 PyMuPDF 拆成一字一行：同方向、同一列、首尾相接的
    几行拼回一列，否则正文阶段每个字各成一行。"""
    out: list[RotLine] = []
    for ln in lines:
        if out:
            p = out[-1]
            px0, py0, px1, py1 = p.bbox
            x0, y0, x1, y1 = ln.bbox
            size = min(p.size, ln.size)
            down = p.direction[1] > 0
            gap = y0 - py1 if down else py0 - y1
            if (p.direction == ln.direction and p.wmode == ln.wmode
                    and abs((px0 + px1) / 2 - (x0 + x1) / 2) < 0.3 * size
                    and -0.3 * size <= gap <= 0.6 * size):
                chars = p.chars + ln.chars
                out[-1] = RotLine(p.text + ln.text, (min(px0, x0), min(py0, y0), max(px1, x1),
                                                     max(py1, y1)), max(p.size, ln.size),
                                  chars, p.direction, p.wmode)
                continue
        out.append(ln)
    return out


def _links(page: pymupdf.Page, raw: PageRaw) -> None:
    for lk in page.get_links():
        # 只保留外部 URI；文档内跳转（目录、脚注）在 Markdown 里没有对应锚点，忽略
        uri = lk.get("uri") if lk.get("kind") == pymupdf.LINK_URI else None
        if not uri:
            continue
        r = lk["from"]
        for ch in raw.chars:
            if r.x0 - 1 <= ch.cx <= r.x1 + 1 and r.y0 - 1 <= ch.cy <= r.y1 + 1:
                ch.link = uri


def _graphic(items) -> bool:
    """路径里有斜线或曲线（圆角矩形的四个角不算）：是图形，不是框线。"""
    diag = any(it[0] == "l" and abs(it[1].x - it[2].x) > 1 and abs(it[1].y - it[2].y) > 1
               for it in items)
    curves = sum(1 for it in items if it[0] == "c")
    return diag or curves > 4 or (curves > 0 and len(items) > 24)


def _rect_item(it):
    return it[1] if it[0] == "re" else it[1].rect


def _clip(r, pr):
    """r & pr（裁到页面内）。Rect 的 & 每次都要构造几个 Rect、过一遍 MuPDF 的单精度求交，
    一次十几微秒，表格密的页上万次。r 严格在页面内、坐标本来就是单精度能精确表示的值
    （路径坐标来自 MuPDF，通常如此）时，求交结果就是 r 自己，直接返回；
    其余情况（贴边、出界、空框、要舍入的坐标）照旧走 &。返回值只读，不会改动 r。
    """
    x0, y0, x1, y1 = r.x0, r.y0, r.x1, r.y1
    if (pr.x0 < x0 < x1 < pr.x1 and pr.y0 < y0 < y1 < pr.y1
            and tuple(array("f", (x0, y0, x1, y1))) == (x0, y0, x1, y1)):
        return r
    return r & pr



def _frame(items, rect) -> bool:
    """识别由短线拼成的矩形轮廓；角标、缺边和穿过框内的连线不算容器。"""
    if min(rect.width, rect.height) <= 10:
        return False
    if len(items) == 1 and items[0][0] == "re":
        return True
    if len(items) < 4 or any(it[0] != "l" for it in items):
        return False
    tol = min(3.0, min(rect.width, rect.height) * 0.1)
    edges = [[], [], [], []]
    for _, a, b in items:
        # 只检查端点会把横穿整个框的对角线也放进来。
        for x, y in ((a.x, a.y), (b.x, b.y), ((a.x+b.x)/2, (a.y+b.y)/2)):
            if min(x-rect.x0, rect.x1-x, y-rect.y0, rect.y1-y) > tol:
                return False
        for i, x in enumerate((rect.x0, rect.x1)):
            if max(abs(a.x-x), abs(b.x-x)) <= tol:
                edges[i].append(sorted((a.y, b.y)))
        for i, y in enumerate((rect.y0, rect.y1), 2):
            if max(abs(a.y-y), abs(b.y-y)) <= tol:
                edges[i].append(sorted((a.x, b.x)))
    for intervals, lo, hi in zip(edges, (rect.y0, rect.y0, rect.x0, rect.x0),
                                (rect.y1, rect.y1, rect.x1, rect.x1)):
        end = lo
        for a, b in sorted(intervals):
            if a > end + 2*tol:
                return False
            end = max(end, b)
        if end < hi - 2*tol:
            return False
    return True


def _drawings(page: pymupdf.Page, raw: PageRaw) -> None:
    """取线条、色块、圆点等矢量元素。

    线不能见线就收：Word 导出 PDF 时会把单元格底纹画成「一个 3pt 宽的竖条 + 一个
    0.8pt 宽的横条」，底纹的窄条和真正的边框线在几何上毫无区别，但底纹线两端都
    悬空、和别处的线不相接。字体自带的表格填充线、删除线同理。先全部收下，最后
    只留「接上了别的线」或「够长到不可能是字形装饰」的。
    """
    # (线段, 是否填充, 所属绘制路径)
    soft: list[tuple[Seg, bool, int]] = []
    # page.rect 每取一次都要重新量一遍页面（fz_bound_page），路径多的页上万次；取一次复用。
    # Rect 的 & 先复制两边再求交，不会改动 pr
    pr = page.rect
    for pno, p in enumerate(page.get_drawings()):
        items = p["items"]
        typ = p.get("type") or ""
        fill = p.get("fill") if "f" in typ else None
        stroke = p.get("color") if "s" in typ else None
        fv = _visible(fill, p.get("fill_opacity"))
        sv = _visible(stroke, p.get("stroke_opacity"))
        if not (fv or sv):
            continue
        kinds = {it[0] for it in items}
        r = p["rect"]
        q = _clip(r, pr)
        if not q.is_empty or q.width > 0 or q.height > 0:
            raw.shapes.append(Shape(q.x0, q.y0, q.x1, q.y1, _graphic(items),
                                    tuple(q) == tuple(r) and _frame(items, r)))
        if kinds <= {"re", "qu"}:
            for it in items:
                q = _clip(_rect_item(it), pr)
                if q.is_empty and not (q.width > 0 or q.height > 0):
                    continue
                if fv:
                    if q.height <= 2.5 and q.width > 3 * q.height:
                        soft.append((Seg(True, q.x0, q.x1, (q.y0 + q.y1) / 2, q.height, pno), True, pno))
                    elif q.width <= 2.5 and q.height > 3 * q.width:
                        soft.append((Seg(False, q.y0, q.y1, (q.x0 + q.x1) / 2, q.width, pno), True, pno))
                    elif q.width > 2 and q.height > 2:
                        raw.boxes.append(Box(q.x0, q.y0, q.x1, q.y1, fill=fill))
                if sv and q.width > 2 and q.height > 2:
                    for sg in (Seg(True, q.x0, q.x1, q.y0, pid=pno), Seg(True, q.x0, q.x1, q.y1, pid=pno),
                               Seg(False, q.y0, q.y1, q.x0, pid=pno),
                               Seg(False, q.y0, q.y1, q.x1, pid=pno)):
                        soft.append((sg, False, pno))
            continue
        if kinds == {"l"} and sv:
            for it in items:
                a, b = it[1], it[2]
                if abs(a.y - b.y) < 1 and abs(a.x - b.x) > 2:
                    soft.append((Seg(True, min(a.x, b.x), max(a.x, b.x), (a.y + b.y) / 2, pid=pno), False, pno))
                elif abs(a.x - b.x) < 1 and abs(a.y - b.y) > 2:
                    soft.append((Seg(False, min(a.y, b.y), max(a.y, b.y), (a.x + b.x) / 2, pid=pno), False, pno))
            continue
        if ((fv or (sv and "c" in kinds)) and 1.5 <= r.width <= 8 and 1.5 <= r.height <= 8
                and 0.6 < r.width / max(r.height, 0.1) < 1.6):
            # 实心圆点，或描边画的空心圆圈（二级列表的 ◦）
            raw.dots.append(Box(r.x0, r.y0, r.x1, r.y1, fill=fill if fv else None))
        elif r.width > 40 and r.height > 12 and len(items) <= 24 and kinds <= {"l", "c"}:
            # 圆角矩形：四条边加四个角的曲线（Typora 代码块即如此）
            q = _clip(r, pr)
            if not q.is_empty:
                raw.boxes.append(Box(q.x0, q.y0, q.x1, q.y1, fill=fill if fv else None,
                                     stroke=stroke if sv else None))
        else:
            for it in items:
                a, b = it[1], it[2]
                if abs(a.y - b.y) < 1 and abs(a.x - b.x) > 2:
                    soft.append((Seg(True, min(a.x, b.x), max(a.x, b.x), (a.y + b.y) / 2, pid=pno), False, pno))
                elif abs(a.x - b.x) < 1 and abs(a.y - b.y) > 2:
                    soft.append((Seg(False, min(a.y, b.y), max(a.y, b.y), (a.x + b.x) / 2, pid=pno), False, pno))
                else:
                    raw.vectors.append((r.x0, r.y0, r.x1, r.y1))
    raw.segs += _prune(soft)


def _prune(soft: list[tuple]) -> list[Seg]:
    """丢掉悬空的短线段（底纹窄条、下划线、删除线之类）。

    判据：两端都接不到别的线、长度又不到 _LONG_HALF，就不算边框。横线要与同一条
    水平位置的别的横线端点对齐，或穿过某条竖线；竖线同理。这样分格填充的表格边框
    仍能留住（每段总能接上邻段或穿过横线），底纹、文字下划线则被清掉。
    """
    segs = [s for (s, _, _) in soft]
    eps = 1.2
    hs = [s for s in segs if s.horiz]
    vs = [s for s in segs if not s.horiz]
    # 逐条线和整页的线比是平方级（表格密的页上千条线）。按端点、按位置排好序，二分只看
    # 附近那几条；窗口放宽一点再用原条件判，结果与逐条比较相同
    wide = eps + 1e-6

    def index(group: list[Seg]) -> tuple:
        by0 = sorted(group, key=lambda o: o.a0)
        by1 = sorted(group, key=lambda o: o.a1)
        bypos = sorted(group, key=lambda o: o.pos)
        return by0, [o.a0 for o in by0], by1, [o.a1 for o in by1], bypos, [o.pos for o in bypos]

    h_idx, v_idx = index(hs), index(vs)

    def joined(s: Seg, idx: tuple) -> bool:
        """同向：端点对齐即视为同一条边的两段。"""
        for order, keys in ((idx[0], idx[1]), (idx[2], idx[3])):
            for x in (s.a0, s.a1):
                for o in order[bisect_left(keys, x - wide):bisect_right(keys, x + wide)]:
                    if o is not s and (abs(o.a0 - s.a0) <= eps or abs(o.a0 - s.a1) <= eps
                                       or abs(o.a1 - s.a0) <= eps or abs(o.a1 - s.a1) <= eps):
                        return True
        return False

    def crossed(s: Seg, idx: tuple) -> bool:
        """异向：位置落在本段跨度内即视为接上。"""
        bypos, keys = idx[4], idx[5]
        return any(o.a0 - eps <= s.pos <= o.a1 + eps and s.a0 - eps <= o.pos <= s.a1 + eps
                   for o in bypos[bisect_left(keys, s.a0 - wide):bisect_right(keys, s.a1 + wide)])

    keep: list[Seg] = []
    for s, filled, _ in soft:
        if s.a1 - s.a0 > _LONG_HALF:
            keep.append(s)
            continue
        same, peer = (h_idx, v_idx) if s.horiz else (v_idx, h_idx)
        if joined(s, same) or crossed(s, peer):
            keep.append(s)
        elif not filled and s.a1 - s.a0 > 8:
            # 描边线（非填充）画出来的边框也会悬空，长度够就留着，交给后面的相接判定
            keep.append(s)
    return keep


def _image_info(page: pymupdf.Page, memo: dict) -> list[dict]:
    """等同 page.get_image_info(xrefs=True, hashes=True)，只是 xref 的摘要按文档记下来。

    PyMuPDF 为了配上 xref，每页都把本页引用的每个图片对象整张解码一遍算 MD5；幻灯片
    每页都有的背景、logo 就一页页重复解码。同一文档里同一 xref 解出来的摘要不变，
    memo（xref → 摘要）在整份文档里共用。RGB 摘要不包含透明蒙版，摘要碰撞且蒙版等
    显示属性不同时不能猜 xref，记 0 让导出器按页面渲染。
    """
    info = page.get_image_info(hashes=True)
    if not page.parent.is_pdf:
        return info
    digests = {}
    signatures = {}
    ambiguous = set()
    for item in page.get_images():
        xref = item[0]
        if xref not in memo:
            pix = pymupdf.Pixmap(page.parent, xref)
            memo[xref] = pix.digest
            del pix
        digest = memo[xref]
        signature = (item[1:6], page.parent.xref_get_key(xref, "Mask"),
                     page.parent.xref_get_key(xref, "Decode"))
        if digest in signatures and signatures[digest] != signature:
            ambiguous.add(digest)
        signatures[digest] = signature
        digests[digest] = xref
    for item in info:
        item["xref"] = 0 if item["digest"] in ambiguous else digests.get(item["digest"], 0)
    return info



def _images(page: pymupdf.Page, raw: PageRaw, memo: dict) -> None:
    pr = page.rect
    infos = _image_info(page, memo)
    paint = [(kind, pymupdf.Rect(bbox)) for kind, bbox in page.get_bboxlog()]
    if not infos and not any(kind == "fill-image" for kind, _ in paint):
        return
    traced = trace_images(page)
    used_info, used_paint = set(), set()

    def same(a, b):
        return len(a) == len(b) and max(abs(x-y) for x,y in zip(a,b)) < 0.1

    def append(info, composite, visible=True, visible_bbox=None):
        original = pymupdf.Rect(info["bbox"])
        # 同位多图各自消耗一个绘制序号，不能总用第一张图的序号推断后绘覆盖。
        order = next((j for j,(kind,box) in enumerate(paint)
                      if j not in used_paint and kind == "fill-image" and same(original,box)), None)
        if order is not None:
            used_paint.add(order)
        if not visible:
            return
        r = pymupdf.Rect(info["bbox"]) & pr
        if r.is_empty or r.width < 4 or r.height < 4:
            return
        if visible_bbox is not None:
            remaining = pymupdf.Rect(visible_bbox) & r
            if remaining.is_empty or min(remaining.width, remaining.height) < 4:
                return
        covered = order is not None and any(kind != "ignore-text" and (box & r).get_area() > 1
                                           for kind,box in paint[order+1:])
        dg = info.get("digest") if info.get("xref") and not composite else None
        if dg and info.get("has-mask"):
            # 同色不同蒙版可能分布在不同页，不能在装饰过滤时也只按 RGB 去重。
            dg = f'{dg.hex() if isinstance(dg, bytes) else dg}:{info["xref"]}'
        raw.imgs.append(Img(r.x0, r.y0, r.x1, r.y1, info.get("xref", 0),
                            dg.hex() if isinstance(dg, bytes) else str(dg or ""),
                            tuple(info.get("transform", ())), info.get("width", 0),
                            info.get("height", 0), composite or covered or r != original))

    for state in traced or []:
        # TextPage 忽略低 alpha 图，且会把渐变矢量伪装成图片；两表只能按放置匹配。
        match = next((i for i,info in enumerate(infos)
                      if i not in used_info and state["alpha"] >= 0.5
                      and info.get("size", 1) != 0
                      and (state["width"],state["height"]) == (info.get("width"),info.get("height"))
                      and same(state["bbox"],info["bbox"])
                      and same(state["transform"],info.get("transform",()))), None)
        if match is not None:
            used_info.add(match)
        append(infos[match] if match is not None else state,
               state["needs_composite"] or match is None, state["visible"], state["visible_bbox"])
    for i,info in enumerate(infos):
        if i not in used_info:
            append(info, True)
    # 设备不支持或解析失败时仍保留 TextPage 漏掉的低透明度绘制，按页面像素回退。
    if traced is None:
        for j,(kind,bbox) in enumerate(paint):
            if kind == "fill-image" and j not in used_paint:
                append({"bbox":tuple(bbox)}, True)


def extract_page(page: pymupdf.Page, pno: int, digests: dict | None = None) -> PageRaw:
    raw = PageRaw(pno, page.rect.width, page.rect.height)
    _text(page, raw)
    _links(page, raw)
    _drawings(page, raw)
    _images(page, raw, {} if digests is None else digests)
    if raw.scan:
        # 页面图像本身就是正文，文字已经有了，不再当插图导出
        area = raw.width * raw.height
        raw.imgs = [i for i in raw.imgs if (i.x1 - i.x0) * (i.y1 - i.y0) <= 0.6 * area]
    return raw
