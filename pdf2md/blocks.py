"""正文行分类、成块：标题、段落、列表项、引用、单栏框（代码 / 单列表格）、目录。"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from .model import Box, Char, Line
from .rows import Row, first_word_width
from .tables_md import Grid, cell_chars
from .text import is_cjk, is_pua

_NUMBERED = re.compile(r"\d+(\.\d+)+\.?\s*\S")
_OL = re.compile(r"(\d{1,3})[.．、](?!\d)\s*")
_UL = re.compile(r"[•●○◦▪▫■□◆◇►▶‣⁃∙➢➤✓✔]\s*")
_TOC_TITLE = {"目录", "目 录", "contents", "tableofcontents"}
_TOC_TAIL = re.compile(r"[\s.·…_\-]{2,}\d+\s*$|\s+\d+\s*$")


@dataclass
class Blk:
    kind: str                 # heading / para / item / quote / code / table / image / toc
    page: int
    y0: float
    y1: float = 0.0
    x0: float = 0.0
    rows: list[Row] = field(default_factory=list)
    breaks: list[bool] = field(default_factory=list)   # rows[i] 与 rows[i+1] 之间是否硬换行
    level: int = 0
    marker: str = ""
    text_x: float = 0.0       # 列表项正文起点
    grid: Grid | None = None
    lang: str = ""
    rank: float = 0.0         # 阅读顺序上的版块序号（分栏时左栏在前）
    md: str = ""              # 现成的 Markdown（图片、代码）
    bar: object = None        # 引用块左侧竖条
    x1: float = 0.0           # 图片、公式及表格的右边界，用于按栏排阅读顺序
    list_indent: int = 0      # 作为前一列表项的续段时，Markdown 所需的缩进


@dataclass
class Ctx:
    """全文统计：正文字号、标题字号到级别、各页右边界。"""
    body: float
    levels: dict[float, int]
    margin: dict[int, float]
    toc_x: list[float] = field(default_factory=list)
    in_toc: bool = False
    mono_body: bool = False   # 正文本身就是等宽字体
    pitch: float = 0.0        # 正文段内行距（相邻两行字顶之差，最常见的那个）


def doc_ctx(pages: list[list[Row]], widths: list[float]) -> Ctx:
    # 正文字号：出现得最多的字号。代码示例常用小一号的等宽字，篇幅大时会压过正文，
    # 所以先不算等宽行；全文几乎都是等宽字时才算上。
    sizes: Counter = Counter()
    plain: Counter = Counter()
    for rows in pages:
        for r in rows:
            sizes[round(r.size, 1)] += len(r.visible())
            if not r.mono:
                plain[round(r.size, 1)] += len(r.visible())
    use = plain if sum(plain.values()) > 0.3 * sum(sizes.values()) else sizes
    body = use.most_common(1)[0][0] if use else 10.0
    cand: Counter = Counter()
    for rows in pages:
        for r in rows:
            # 比正文大一号以上；带章节编号（1.1.1.）的大一点点也算
            big = r.size >= body * 1.12 or (r.size >= body * 1.04 and _NUMBERED.match(r.text))
            if (big and len(r.visible()) <= 60 and _wordy(r)
                    and r.text.replace(" ", "").lower() not in _TOC_TITLE):
                cand[round(r.size, 1)] += 1
    # 只出现一次的字号（封面上的小标题）不单占一级，并到字号最接近的那一级；
    # 最大的那个字号是文档标题，一次也算一级
    order = sorted(cand, reverse=True)
    main = [s for i, s in enumerate(order) if cand[s] > 1 or i == 0][:6]
    levels = {s: i + 1 for i, s in enumerate(main)}
    for s in order:
        if s not in levels and main:
            levels[s] = levels[min(main, key=lambda m: abs(m - s))]
    # 右边界按全文统计：版心各页一样，单页统计会被目录、短行多的页面拉低。
    # 页宽不同的页（横排插页）各算各的。
    by_w: dict[int, list[float]] = {}
    for rows, w in zip(pages, widths):
        by_w.setdefault(round(w), []).extend(r.x1 for r in rows if abs(r.size - body) < 0.6)
    margin: dict[int, float] = {}
    for rows, w in zip(pages, widths):
        xs = sorted(by_w[round(w)])
        # 取接近最右的那批行：正文两端对齐，写满的行都顶到版心右边；
        # 中位数之类会落到没写满的行上，把它们误当成写满了
        m = xs[int(0.97 * (len(xs) - 1))] if len(xs) >= 4 else w - 72
        if rows:
            margin[rows[0].page] = m
    vis = [c for rows in pages for r in rows if abs(r.size - body) < 0.6 for c in r.visible()]
    mono = use is sizes and len(vis) > 0 and sum(c.mono for c in vis) > 0.6 * len(vis)
    steps: Counter = Counter()
    for rows in pages:
        b = [r for r in rows if abs(r.size - body) < 0.6]
        for a, c in zip(b, b[1:]):
            d = c.y0 - a.y0
            if 0.9 * body < d < 3.5 * body:
                steps[round(d)] += 1
    pitch = steps.most_common(1)[0][0] if steps else 0.0
    return Ctx(body, levels, margin, mono_body=mono, pitch=pitch)


def _wordy(r: Row) -> bool:
    """至少两个真正的字（不是私有区图标、不是纯符号），才可能是标题。"""
    return sum(1 for c in r.visible() if c.c.isalnum() and not is_pua(c.c)) >= 2


def frames(segs, tables) -> list[tuple[float, float, float, float, list[float]]]:
    """单栏边框：左右各一条竖线、中间横线隔成几格，没有内部竖线（多栏的已经是表格）。"""
    hs = sorted((s for s in segs if s.horiz and s.a1 - s.a0 > 100), key=lambda s: s.pos)
    vs = [s for s in segs if not s.horiz]
    out = []
    used: set[int] = set()
    for i, h in enumerate(hs):
        if i in used:
            continue
        L, R = h.a0, h.a1

        def side(x: float, y0: float, y1: float) -> bool:
            return any(abs(v.pos - x) <= 2 and v.a0 <= y0 + 1.5 and v.a1 >= y1 - 1.5 for v in vs)
        ys = [h.pos]
        for j in range(i + 1, len(hs)):
            o = hs[j]
            if abs(o.a0 - L) > 1.5 or abs(o.a1 - R) > 1.5:
                continue
            if o.pos - ys[-1] < 1:
                used.add(j)
                continue
            if not (side(L, ys[-1], o.pos) and side(R, ys[-1], o.pos)):
                break
            ys.append(o.pos)
            used.add(j)
        if len(ys) < 2:
            continue
        if any(t.x0 - 2 <= L + 2 and R - 2 <= t.x1 + 2 and t.y0 - t.header_h - 2 <= ys[0] + 2
               and ys[-1] - 2 <= t.y1 + 2 for t in tables):
            continue
        if any(L + 3 < v.pos < R - 3 and v.a0 < ys[-1] - 2 and v.a1 > ys[0] + 2 for v in vs):
            continue
        out.append((L, ys[0], R, ys[-1], ys))
    return out


def bars(boxes: list[Box]) -> list[Box]:
    """引用块左侧的竖条：窄、高、浅灰。"""
    return [b for b in boxes if b.w <= 4.5 and b.h >= 8 and b.fill is not None
            and all(0.6 < v < 0.97 for v in b.fill[:3])]


def _as_line(r: Row) -> Line:
    return Line(r.chars, r.x0, r.y0, r.x1, r.y1, r.chars[0].base, r.size)


def _strip(chars: list[Char], n: int) -> list[Char]:
    """去掉行首 n 个可见字（列表标记）及其后的空白。"""
    out = list(chars)
    k = 0
    while out and k < n:
        if not out[0].c.isspace():
            k += 1
        out.pop(0)
    while out and out[0].c.isspace():
        out.pop(0)
    return out


def _mono_runs(rows: list[Row]) -> list[list[Row]]:
    """连着几行全是等宽字体的：代码 / 报文示例。正文本身就是等宽字体的文档不走这里。"""
    runs: list[list[Row]] = []
    cur: list[Row] = []
    def latin_mono(r: Row) -> bool:
        """汉字回退到宋体等非等宽字体，只看西文字符。"""
        lat = [c for c in r.visible() if not is_cjk(c.c)]
        return bool(lat) and all(c.mono for c in lat)
    for i, r in enumerate(rows):
        # 续页第一行也可能含回退字体的汉字；后续等宽行提供代码语境。
        start = r.mono or (latin_mono(r) and i + 1 < len(rows) and rows[i + 1].mono
                           and rows[i + 1].y0 - r.y1 < 4.5 * r.size)
        ok = start or (cur and latin_mono(r))
        # 代码里空一两行很常见，隔得再远才算另一段代码
        if ok and (not cur or r.y0 - cur[-1].y1 < 4.5 * r.size):
            cur.append(r)
            continue
        if cur:
            runs.append(cur)
        cur = [r] if start else []
    if cur:
        runs.append(cur)
    return [run for run in runs
            if len(run) >= 2 or run[0].text.strip()[:1] in "{[<"]


_LANGS = {"json", "xml", "html", "java", "javascript", "js", "python", "shell", "bash", "sql",
          "yaml", "http", "text", "c", "c++", "go", "php", "kotlin", "swift"}


def _code_block(run: list[Row], pno: int) -> Blk:
    lang = ""
    body = list(run)
    # 代码块右上角的语言标签（Asciidoc 导出的「JSON」）
    left = min(r.x0 for r in run)
    for r in run[:2]:
        if r.text.strip().lower() in _LANGS and r.x0 > left + 200 and len(run) > 1:
            lang = r.text.strip().lower()
            body.remove(r)
            break
    vis = [c for r in body for c in r.visible()]
    unit = sorted(c.x1 - c.x0 for c in vis)[len(vis) // 2] if vis else 5.0
    # 左边距：行首空格字形也算进去（第一行就缩进的代码，左边距在空格之前）
    left = min(r.x0 - r.lead * unit for r in body)
    b = Blk("code", pno, run[0].y0, run[-1].y1, left, rows=body, lang=lang)
    b.md = _indented(body, left, unit)
    return b


def _indented(body: list[Row], left: float, unit: float) -> str:
    """代码缩进：PDF 里画了空格字形的照原样数；没画的按字宽从左边距推。"""
    steps = sorted(b.y0 - a.y0 for a, b in zip(body, body[1:]))
    pitch = steps[len(steps) // 2] if steps else 0.0
    out = []
    for i, r in enumerate(body):
        if i and pitch > 0:
            out += [""] * max(0, round((r.y0 - body[i - 1].y0) / pitch) - 1)   # 原有的空行
        out.append(" " * max(r.lead, round((r.x0 - left) / unit)) + r.text)
    return "\n".join(out)


def _frame_blocks(rows: list[Row], fr, pno: int) -> list[Blk]:
    """单栏框：首格空着（Typora 代码块的灰色标题条）是代码；首格有字是单列表格。"""
    L, top, R, bot, ys = fr
    cells: list[list[Row]] = [[] for _ in ys[:-1]]
    for r in rows:
        k = max(i for i, y in enumerate(ys[:-1]) if y <= r.cy + 0.5)
        cells[k].append(r)
    if not any(cells):
        return []
    if len(ys) == 2 and not all(r.mono for r in rows):
        return []                # 只框了一句话（「格式：JSON」这类说明）：当正文
    if not cells[0] or len(ys) == 2:
        body = [r for c in cells for r in c]
        unit = max(1.0, min(c.x1 - c.x0 for r in body for c in r.visible()))
        left = min(r.x0 for r in body)
        b = Blk("code", pno, top, bot, L, rows=body)
        b.md = _indented(body, left, unit)
        return [b]
    if not any(cells[1:]):
        return []                # 只有一格有字：框住的一句说明，当正文
    g = Grid(1)
    g.header = [(0, 1, cell_chars([_as_line(r) for r in cells[0]], R - 4))]
    for i, c in enumerate(cells[1:]):
        if c:
            g.body.append((i, 0, 1, 1, cell_chars([_as_line(r) for r in c], R - 4)))
    return [Blk("table", pno, top, bot, L, grid=g)]


def _kind(r: Row, ctx: Ctx, qbars: list[Box], dots: list[Box]) -> tuple[str, dict]:
    t = r.text.strip()
    key = t.replace(" ", "").lower()
    if key in _TOC_TITLE:
        if ctx.in_toc:
            return "toc", {}         # 目录里列出的「目录」这一条（Word 目录会把自己也编进去）
        ctx.in_toc, ctx.toc_x = True, []
        return "heading", {"level": 2}
    lvl = ctx.levels.get(round(r.size, 1))
    if ctx.in_toc:
        if lvl and not _TOC_TAIL.search(t):
            ctx.in_toc = False
        else:
            return "toc", {}
    if lvl and _wordy(r) and not t.endswith(("。", "；", "，", ";", ",")):
        return "heading", {"level": lvl}
    if any(q.x1 <= r.x0 and r.x0 - q.x1 < 20 and q.y0 - 3 <= r.cy <= q.y1 + 3 for q in qbars):
        return "quote", {"bar": next(q for q in qbars if q.x1 <= r.x0 and r.x0 - q.x1 < 20
                                     and q.y0 - 3 <= r.cy <= q.y1 + 3)}
    m = _OL.match(t)
    if m and len(t) > m.end():
        return "item", {"marker": m.group(1) + ".", "n": len(m.group(0).replace(" ", ""))}
    m = _UL.match(t)
    if m and len(t) > m.end():
        return "item", {"marker": "-", "n": 1}
    if any(d.x1 < r.x0 and r.x0 - d.x1 < 1.8 * r.size and d.y0 - 2 <= r.cy <= d.y1 + 2 for d in dots):
        return "item", {"marker": "-", "n": 0}
    return "para", {}


_LITERAL = re.compile(r"[a-zA-Z][)）]|[（(][\da-zA-Z一二三四五六七八九十]+[)）]|[一二三四五六七八九十]+[、.．]")
_LEGEND = re.compile(r"[√✓✔×✕/□■○●]\s*[：:]")


def _first_word(r: Row) -> float:
    """下一行第一个词的宽度：上一行剩下的地方放得下它，就说明上一行是主动换行。"""
    return first_word_width(r.chars)


def _soft(prev: Row, r: Row, margin: float, vs=()) -> bool:
    if _LEGEND.match(prev.text.strip()) and _LEGEND.match(r.text.strip()):
        return False
    # 行写在框里（表格上方切下来的说明格）：右边界是框的右墙，不是页面右边界
    walls = [v.pos for v in vs if prev.x1 - 1 <= v.pos < margin and v.a0 - 2 <= prev.cy <= v.a1 + 2]
    right = min(walls, default=margin)
    # 句号收尾、右边还空着半个字以上：是写完一句主动换的行
    token_punct = (re.search(r"[A-Za-z0-9][!?]$", prev.text.rstrip())
                   and re.match(r"[A-Za-z0-9]", r.text.lstrip()))
    if (not token_punct and prev.text.rstrip()[-1:] in "。！？!?"
            and prev.x1 < right - 0.5 * prev.size):
        return False
    return prev.x1 + _first_word(r) + 0.3 * prev.size > right


def _near_pitch(prev: Row, r: Row, pitch: float = 0.0) -> bool:
    """两行挨得够近，是同一段里的上下两行。行距宽的文档（1.5、2 倍行距）按全文的
    典型行距算，段与段之间再多空出的那一截才算分段。"""
    lim = 1.85 * max(prev.size, r.size)
    if pitch and abs(prev.size - r.size) < 0.6:
        lim = max(lim, pitch + 0.35 * r.size)
    return abs(prev.size - r.size) < 0.6 and r.cy > prev.cy and r.cy - prev.cy <= lim


def page_blocks(rows: list[Row], raw, tables, ctx: Ctx) -> list[Blk]:
    pno = raw.pno
    out: list[Blk] = []
    taken: set[int] = set()
    for fr in frames(raw.segs, tables):
        inside = [r for r in rows if fr[0] - 1 <= r.x0 and r.x1 <= fr[2] + 1 and fr[1] - 1 <= r.cy <= fr[3] + 1]
        got = _frame_blocks(inside, fr, pno) if inside else []
        if got:
            out += got
            taken |= {id(r) for r in inside}
    if not ctx.mono_body:
        for run in _mono_runs([r for r in rows if id(r) not in taken]):
            out.append(_code_block(run, pno))
            taken |= {id(r) for r in run}
    qbars = bars(raw.boxes)
    vsegs = [s for s in raw.segs if not s.horiz]
    margin = ctx.margin.get(pno, raw.width - 72)
    stack: list[float] = []
    cur: Blk | None = None
    owner: Blk | None = None
    owner_marker = child_x = 0.0
    for r in rows:
        if id(r) in taken:
            continue
        # 混排行中的等宽片段是行内代码；整行代码已由前面的代码块识别消费。
        if not ctx.mono_body and any(c.mono for c in r.visible()) and not r.mono:
            for c in r.chars:
                if c.mono:
                    c.code = True
        kind, info = _kind(r, ctx, qbars, raw.dots)
        lit = bool(_LITERAL.match(r.text.strip()))
        # 列表层级按缩进算，只在同一栏里比：右栏的列表不是左栏列表的下一级。
        # 同一栏上下切开的几个版块（中间夹着代码块）横向是重叠的，层级接着算
        prev_region = cur.rows[-1].region if cur and cur.rows else None
        if kind == "heading" or (prev_region and r.region and (r.region[0] >= prev_region[2]
                                                               or r.region[2] <= prev_region[0])):
            stack = []
        if kind == "item":
            while stack and stack[-1] > r.x0 + 3:
                stack.pop()
            if not stack or r.x0 > stack[-1] + 3:
                stack.append(r.x0)
            chars = _strip(r.chars, info["n"])
            if chars:
                vis = [c for c in chars if not c.c.isspace()]
                r = Row(chars, r.page, vis[0].x0, r.y0, r.x1, r.y1, r.size, r.lead, r.rank, r.region)
        if cur and cur.rows and not lit and cur.rows[-1].rank == r.rank:
            prev = cur.rows[-1]
            cont = False
            if cur.kind == "toc" and kind == "toc":
                cont = False
            elif kind == "heading" and cur.kind == "heading" and info["level"] == cur.level:
                # 标题太长折成两行：第二行不以编号开头
                cont = _near_pitch(prev, r, ctx.pitch) and not re.match(r"[\d一二三四五六七八九十]", r.text)
            elif kind == "para" and cur.kind == "para":
                # 首行缩进：第一行比后面靠右（字距排出来的，或前面打了几个空格），
                # 后面的行重新顶格；某一行又缩进了就是下一段的开头
                first = len(cur.rows) == 1 and r.x0 < prev.x0 <= r.x0 + 4.5 * r.size
                cont = (_near_pitch(prev, r, ctx.pitch) and not r.lead
                        and (abs(r.x0 - prev.x0) <= 2 or first))
            elif kind == "para" and cur.kind == "item":
                cont = (_near_pitch(prev, r, ctx.pitch) and not r.lead
                        and abs(r.x0 - cur.text_x) <= 3)
            elif kind == "quote" and cur.kind == "quote":
                cont = info["bar"] is cur.bar or abs(r.cy - prev.cy) <= 2.6 * r.size
            if cont:
                right = margin
                if prev.region and prev.region == r.region and prev.region[2] - prev.region[0] >= 10 * r.size:
                    right = min(right, prev.region[2])
                hard = not _soft(prev, r, right, vsegs)
                if cur.kind == "quote" and not _near_pitch(prev, r, ctx.pitch):
                    hard = None          # 引用里分段
                cur.breaks.append(hard)
                cur.rows.append(r)
                cur.y1 = r.y1
                continue
        if kind == "toc":
            if cur and cur.kind == "toc":
                cur.rows.append(r)
                cur.y1 = r.y1
                continue
        cur = Blk(kind, pno, r.y0, r.y1, r.x0, rows=[r], rank=r.rank)
        if kind == "heading":
            cur.level = info["level"]
        elif kind == "item":
            cur.marker, cur.level, cur.text_x = info["marker"], len(stack) - 1, r.x0
            owner, owner_marker, child_x = cur, stack[-1], 0.0
        elif kind == "quote":
            cur.bar = info["bar"]
        elif (kind == "para" and owner and owner.rows[-1].rank == r.rank and (r.lead or lit)
              and abs(owner.rows[-1].size - r.size) < 0.6
              and r.x0 > owner_marker + 0.5 * r.size
              and out and r.y0 - out[-1].y1 < 3 * r.size):
            # 括号编号及显式缩进说明属于前一列表项；保留原标记，不把它提升为并列项。
            if lit:
                child_x = r.x0
            cur.list_indent = 3 * owner.level + len(owner.marker) + 1
            if child_x and r.x0 > child_x + 0.5 * r.size:
                cur.list_indent += 2
        out.append(cur)
    for b in out:
        if b.rows:
            b.rank = b.rows[0].rank
        if b.kind in ("para", "item") and len(b.rows) >= 2:
            widest = max(r.x1 - r.x0 for r in b.rows)
            if widest >= 12 * b.rows[0].size:
                # 幻灯片同一栏仍可能有不同宽度的文本框；本段写满的行提供更近的右界。
                right = min(margin, max(r.x1 for r in b.rows))
                b.breaks = [not _soft(a, c, right, vsegs) for a, c in zip(b.rows, b.rows[1:])]
    out.sort(key=lambda b: (b.rank, b.y0))
    return out
