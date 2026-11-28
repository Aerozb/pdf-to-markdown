"""表格输出：无合并格用 GFM 管道表格，有合并格用 HTML 表格保留跨行跨列。"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

from .inline import render, render_html
from .model import Cell, Char, Line, Table
from .rows import first_word_width, hyphen_join, space_after
from .text import display_width, is_cjk


@dataclass
class Grid:
    """渲染用的规整网格：header 一行，body 若干行；格子是 (rowspan, colspan, 字串)。"""
    ncols: int
    xs: list[float] = field(default_factory=list)   # 各列左边界（跨页续表按位置对列）
    caption: list[Char] = field(default_factory=list)  # 表格上方的说明格，输出成正文
    lines: list[float] = field(default_factory=list)   # 原表的全部竖线（含并掉的空列）
    header: list[tuple[int, int, list[Char]]] = field(default_factory=list)  # (col, colspan, chars)
    body: list[tuple[int, int, int, int, list[Char]]] = field(default_factory=list)  # (row, col, rs, cs, chars)


def cell_chars(lines: list[Line], right: float, preserve_indent: bool = False) -> list[Char]:
    """格内几行接成一串：写到格子右边的是自动折行，直接接上；没写满的是硬换行（\\n 字）。"""
    out: list[Char] = []
    enum = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b")
    enumerated = sum(bool(enum.match(ln.text.strip())) for ln in lines) >= 2
    for i, ln in enumerate(lines):
        chars = [c for c in ln.chars]
        while chars and chars[-1].c.isspace():
            chars.pop()
        lead = []
        while chars and chars[0].c.isspace():
            lead.append(chars.pop(0))
        if not chars:
            continue
        if out:
            prev = lines[i - 1]
            room = right - prev.x1 if right else 0
            a, b = out[-1], chars[0]
            first = first_word_width(chars)
            if (a.image or b.image or (enumerated and enum.match(ln.text.strip()))
                    or (right and room > first + 0.5 * prev.size and room > 1.5 * prev.size)):
                out.append(Char("\n", a.x1, a.y0, a.x1, a.y1, a.base, a.size, a.font, synthetic=True))
            elif not hyphen_join(prev.text, ln.text) and not (is_cjk(a.c) or is_cjk(b.c)) and (room > 0.6 * prev.size
                                                      or " " in prev.text.strip()):
                # 一整串不断的（哈希、Base64）是在词中间折的，不加空格；本来就是几个词的加
                out.append(space_after(a))
        if not out and preserve_indent:
            out.extend(replace(c, c="\u00a0") for c in lead if not c.synthetic)
        out.extend(chars)
    return out


def to_grid(t: Table) -> Grid:
    W = len(t.cols) - 1

    def inner(c: Cell) -> float:
        """格内文字的右界：格子左右留白一样宽，用首行左侧留白估右侧留白。"""
        if not c.lines or not c.right:
            return c.right
        pad = min(ln.x0 for ln in c.lines) - t.cols[min(c.col, W)]
        return c.right - max(0.0, min(pad, 0.3 * (c.right - t.cols[min(c.col, W)])))
    head = [(c.col, c.colspan, cell_chars(c.lines, inner(c))) for c in t.header_cells if c.lines]
    body = [(c.row, c.col, c.rowspan, c.colspan,
             cell_chars(c.lines, inner(c), preserve_indent=c.col == 0)) for c in t.cells]
    body = [b for b in body if b[4]]
    # Word 方格之间的窄缝会多出一列谁也不从这里起头的空列：并进左边那列
    starts = {c for c, _, _ in head} | {c for _, c, _, _, _ in body}
    # 例外：跨页落下来的一两行续表（没有表头），某栏整列空着（没填备注）也是一栏，
    # 并掉的话旁边那格会被拉宽，接回上一页那张表时对不上列
    frag = not head and len({b[0] for b in body}) <= 2
    keep = [c for c in range(W) if c in starts or (frag and t.cols[c + 1] - t.cols[c] > 12)]
    if not keep:
        return Grid(0)
    newcol = {}
    for c in range(W):
        newcol[c] = max(i for i, k in enumerate(keep) if k <= c) if c >= keep[0] else 0

    def remap(c: int, cs: int) -> tuple[int, int]:
        a, b = newcol[c], newcol[min(c + cs - 1, W - 1)]
        return a, b - a + 1

    g = Grid(len(keep), [t.cols[k] for k in keep] + [t.cols[-1]])
    g.lines = list(t.cols)
    g.header = [(*remap(c, cs), ch) for c, cs, ch in head]
    # 表头栏一直管到下一个表头栏之前：「参数名称」底下分「参数名 / 子参数名」两栏
    hs = sorted(g.header, key=lambda h: h[0])
    if hs and len({h[0] for h in hs}) == len(hs):
        g.header = [(c, (hs[i + 1][0] if i + 1 < len(hs) else g.ncols) - c, ch)
                    for i, (c, _, ch) in enumerate(hs)]
    for r, c, rs, cs, ch in body:
        nc, ncs = remap(c, cs)
        g.body.append((r, nc, rs, ncs, ch))
    _caption(g)
    return g


def _caption(g: Grid) -> None:
    """表头只有一格横跨整表（「格式：JSON」），下一行才是各栏：那一格是表格说明。"""
    if g.ncols >= 2 and not g.header and g.body:
        # 没认出表头、第一行就是那一格说明：说明拿出来，下一行当表头
        r0 = min(b[0] for b in g.body)
        first = [b for b in g.body if b[0] == r0]
        if len(first) == 1 and first[0][1] == 0 and first[0][3] >= g.ncols - 1:
            g.caption = first[0][4]
            g.body = [b for b in g.body if b[0] != r0]
            r1 = min((b[0] for b in g.body), default=None)
            second = [b for b in g.body if b[0] == r1]
            if len(second) >= 2 and all(b[2] == 1 for b in second):
                g.header = [(c, cs, ch) for _, c, _, cs, ch in second]
                g.body = [b for b in g.body if b[0] != r1]
        return
    if g.ncols < 2 or len(g.header) != 1 or not g.body:
        return
    if g.header[0][0] != 0 or g.header[0][1] < g.ncols - 1:
        return
    r0 = min(b[0] for b in g.body)
    first = [b for b in g.body if b[0] == r0]
    if len(first) < 2 or any(b[2] > 1 for b in first):
        return
    g.caption = g.header[0][2]
    g.header = [(c, cs, ch) for _, c, _, cs, ch in first]
    g.body = [(r - 1, c, rs, cs, ch) for r, c, rs, cs, ch in g.body if r != r0]


def col_map(a: Grid, b: Grid) -> dict[int, int] | None:
    """续表 b 的每一列对到 a 的哪一列（按左边界就近）；对不上返回 None。

    只比左右外框：续表某一页恰好没有嵌套子参数时，少一条子栏竖线，列数差一列，
    合并时按两张表的列界并集重新排列。
    """
    if not a.xs or not b.xs:
        return {c: c for c in range(b.ncols)} if a.ncols == b.ncols else None
    if abs(a.xs[0] - b.xs[0]) > 6 or abs(a.xs[-1] - b.xs[-1]) > 6:
        return None
    m = {}
    for c in range(b.ncols):
        m[c] = min(range(a.ncols), key=lambda i: abs(a.xs[i] - b.xs[c]))
    return m


def _union(a: Grid, b: Grid) -> list[float]:
    # 续表只有一两行时整列空着的栏会被当成窄缝并掉，拿上一张表的列界补回来：
    # b 原有的竖线里，a 也有的才算
    extra = [x for x in b.lines if any(abs(x - y) <= 6 for y in a.xs)]
    xs = sorted(a.xs + b.xs + extra)
    out: list[float] = []
    for x in xs:
        if not out or x - out[-1] > 6:
            out.append(x)
    return out


def _regrid(g: Grid, xs: list[float]) -> None:
    """把 g 的格子换到更细的列界 xs 上（列号、跨列数按左右边界重算）。"""
    if not g.xs:
        return

    def at(x: float) -> int:
        return min(range(len(xs)), key=lambda i: abs(xs[i] - x))

    def span(c: int, cs: int) -> tuple[int, int]:
        lo, hi = at(g.xs[c]), at(g.xs[min(c + cs, g.ncols)])
        return lo, max(1, hi - lo)
    g.header = [(*span(c, cs), ch) for c, cs, ch in g.header]
    g.body = [(r, span(c, cs)[0], rs, span(c, cs)[1], ch) for r, c, rs, cs, ch in g.body]
    g.ncols, g.xs = len(xs) - 1, list(xs)


def merge_grids(a: Grid, b: Grid, skip_header: bool) -> Grid:
    """跨页续表接到上一页那张表后面；续表重复画了表头的，表头不再输出。"""
    if a.xs and b.xs and (a.ncols != b.ncols or any(abs(x - y) > 6 for x, y in zip(a.xs, b.xs))):
        xs = _union(a, b)
        _regrid(a, xs)
        _regrid(b, xs)
    off = max((r + rs for r, _, rs, _, _ in a.body), default=0)
    if not skip_header and b.header:
        # 续表表头与上一张不同（其实是被误认成表头的第一行正文）：当作一行正文接上
        for c, cs, ch in b.header:
            a.body.append((off, c, 1, cs, ch))
        off += 1
    a.body.extend((r + off, c, rs, cs, ch) for r, c, rs, cs, ch in b.body)
    return a


def cell_signature(chars: list[Char]) -> str:
    """仅供表头去重比较：同样的替代文字不代表同一张图，图片 URL 也必须相同。"""
    # 保持既有正文空格归一化；图片标记只进入比较键，不参与 Markdown/HTML 渲染。
    return "".join(c.c.replace(" ", "") + (f"\x00image:{len(c.image)}:{c.image}\x00" if c.image else "")
                   for c in chars)


def header_text(g: Grid) -> list[str]:
    return [cell_signature(ch) for _, _, ch in sorted(g.header, key=lambda h: h[0])]


def _md_cell(chars: list[Char], head: bool = False) -> str:
    """head：表头行本来就显示成粗体，不再加 **。"""
    parts, cur = [], []
    for c in chars + [None]:
        if c is None or c.c == "\n":
            parts.append(render(cur, plain_bold=head, cell=True).replace("\u00a0", "&nbsp;").strip())
            cur = []
        else:
            cur.append(c)
    return "<br>".join(p for p in parts if p)


def _html_cell(chars: list[Char]) -> str:
    parts, cur = [], []
    for c in chars + [None]:
        if c is None or c.c == "\n":
            parts.append(render_html(cur).replace("\u00a0", "&nbsp;").strip())
            cur = []
        else:
            cur.append(c)
    return "<br>".join(p for p in parts if p)


def _spans(g: Grid) -> bool:
    return any(cs > 1 for _, cs, _ in g.header) or any(rs > 1 or cs > 1 for _, _, rs, cs, _ in g.body)


def _split_repeats(g: Grid) -> list[Grid]:
    """正文里冒出一行和表头一字不差的：那是紧挨着的下一张表（列宽一样被并到一起了）。"""
    if not g.header:
        return [g]
    head = header_text(g)
    rows: dict[int, list] = {}
    for b in g.body:
        rows.setdefault(b[0], []).append(b)
    cuts = [r for r in sorted(rows) if len(rows[r]) == len(g.header)
            and [cell_signature(b[4]) for b in sorted(rows[r], key=lambda b: b[1])] == head]
    if not cuts:
        return [g]
    out, start = [], None
    bounds = [None] + cuts + [None]
    for a, b in zip(bounds, bounds[1:]):
        part = Grid(g.ncols, g.xs, header=g.header if a is None else
                    [(c, cs, ch) for _, c, _, cs, ch in sorted(rows[a], key=lambda b: b[1])])
        part.body = [x for x in g.body if (a is None or x[0] > a) and (b is None or x[0] < b)]
        if a is None:
            part.caption = g.caption
        out.append(part)
    return out


def render_table(g: Grid) -> str:
    if not g.ncols:
        return ""
    parts = _split_repeats(g)
    if len(parts) > 1:
        return "\n\n".join(render_table(p) for p in parts)
    if not g.header and g.body:
        # 没认出表头：第一行正文当表头（管道表格必须有表头行）
        r0 = min(r for r, *_ in g.body)
        g.header = [(c, cs, ch) for r, c, rs, cs, ch in g.body if r == r0 and rs == 1]
        if len(g.header) == len([b for b in g.body if b[0] == r0]):
            g.body = [b for b in g.body if b[0] != r0]
        else:
            g.header = []
    table = _html(g) if _spans(g) else _pipe(g)
    if g.caption:
        cap = render([c for c in g.caption if c.c != "\n"]).strip()
        return f"{cap}\n\n{table}" if cap else table
    return table


def _pipe(g: Grid) -> str:
    rows: list[list[str]] = []
    head = [""] * g.ncols
    for c, _, ch in g.header:
        head[c] = _md_cell(ch, head=True)
    nrows = max((r + 1 for r, *_ in g.body), default=0)
    body = [[""] * g.ncols for _ in range(nrows)]
    for r, c, _, _, ch in g.body:
        body[r][c] = (body[r][c] + "<br>" if body[r][c] else "") + _md_cell(ch)
    rows = [head] + [b for b in body if any(b)]
    # 列宽按显示宽度对齐，源码里也读得顺；特别长的列不补齐，免得每行拖一大串空格
    width = [max(display_width(r[c]) for r in rows) for c in range(g.ncols)]
    # 列里个别格特别长时按其余格的宽度对齐，长的那几格超出去，不拖着整列补空格
    for c in range(g.ncols):
        ws = sorted(display_width(r[c]) for r in rows)
        if ws[-1] > 40:
            short = [w for w in ws if w <= 40]
            width[c] = max(short, default=3)
    width = [max(3, w) for w in width]

    def line(cells: list[str]) -> str:
        return "| " + " | ".join(t + " " * max(0, width[i] - display_width(t))
                                 for i, t in enumerate(cells)) + " |"
    out = [line(rows[0]), "| " + " | ".join("-" * w for w in width) + " |"]
    out += [line(r) for r in rows[1:]]
    return "\n".join(out)


def _html(g: Grid) -> str:
    out = ["<table>"]
    if g.header:
        out.append("<thead>")
        out.append("<tr>" + "".join(
            f"<th{_attr(1, cs)}>{_html_cell(ch)}</th>" for c, cs, ch in sorted(g.header, key=lambda h: h[0])) + "</tr>")
        out.append("</thead>")
    out.append("<tbody>")
    rows: dict[int, list] = {}
    for b in g.body:
        rows.setdefault(b[0], []).append(b)
    # 被上面跨行格占住的位置不输出；其余没有字的位置补空格子，列才对得齐
    taken: set[tuple[int, int]] = set()
    for r, c, rs, cs, _ in g.body:
        taken |= {(rr, cc) for rr in range(r, r + rs) for cc in range(c, c + cs)} - {(r, c)}
    for r in sorted(rows):
        at = {b[1]: b for b in rows[r]}
        tds, c = [], 0
        while c < g.ncols:
            if c in at:
                _, _, rs, cs, ch = at[c]
                tds.append(f"<td{_attr(rs, cs)}>{_html_cell(ch)}</td>")
                c += cs
            else:
                if (r, c) not in taken:
                    tds.append("<td></td>")
                c += 1
        out.append("<tr>" + "".join(tds) + "</tr>")
    out.append("</tbody>")
    out.append("</table>")
    return "\n".join(out)


def _attr(rs: int, cs: int) -> str:
    return (f' rowspan="{rs}"' if rs > 1 else "") + (f' colspan="{cs}"' if cs > 1 else "")
