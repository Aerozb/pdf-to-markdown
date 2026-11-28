"""正文行：去掉表格、页眉页脚后的文字按视觉行聚合。"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from .layout import make_lines
from .model import Char, Table
from .text import is_cjk


@dataclass
class Row:
    """一条视觉行。同一基线上隔得远的几段（目录标题与页码、标签与取值）合成一行。"""
    chars: list[Char]
    page: int
    x0: float
    y0: float
    x1: float
    y1: float
    size: float
    lead: int = 0        # 行首原有的空格字形个数（代码缩进）
    rank: int = 0        # 阅读顺序：所在版块的序号（分栏时左栏在前）
    region: tuple | None = None   # 所在版块的范围

    @property
    def text(self) -> str:
        return "".join(c.c for c in self.chars)

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    def visible(self) -> list[Char]:
        return [c for c in self.chars if not c.c.isspace()]

    @property
    def bold(self) -> bool:
        v = self.visible()
        return bool(v) and sum(c.bold for c in v) >= 0.9 * len(v)

    @property
    def mono(self) -> bool:
        v = self.visible()
        return bool(v) and all(c.mono for c in v)


def space_after(a: Char) -> Char:
    """在 a 后面补一个空格（synthetic，渲染时照常输出）。"""
    return Char(" ", a.x1, a.y0, a.x1, a.y1, a.base, a.size, a.font,
                bold=a.bold, italic=a.italic, link=a.link, synthetic=True)


_NO_START = set("，。、；：！？）」』】》〉”’,.;:!?)]}…%·")


def first_word_width(chars: list[Char]) -> float:
    """首词连同不能放在行首的标点，正文和单元格使用相同的折行规则。"""
    seq = list(chars)
    while seq and seq[0].c.isspace():
        seq.pop(0)
    if not seq:
        return 0.0
    end = seq[0].x1
    if is_cjk(seq[0].c):
        for c in seq[1:]:
            if c.c not in _NO_START:
                break
            end = c.x1
    else:
        for c in seq[1:]:
            if c.c.isspace() or is_cjk(c.c):
                break
            end = c.x1
    return end - seq[0].x0


def hyphen_join(a: str, b: str) -> bool:
    """域名、范围和复合词在连字符后折行，不引入原文没有的空格。"""
    return bool(re.search(r"[A-Za-z0-9]-$", a.rstrip()) and re.match(r"[A-Za-z0-9]", b.lstrip()))


def _spaced(chars: list[Char]) -> list[Char]:
    """PDF 里西文词之间常不画空格、只留间距：间距超过约 1/4 字宽就补一个。

    汉字之间的间距是排版的字距调整，不补。
    """
    out: list[Char] = []
    for ch in chars:
        if out:
            p = out[-1]
            # 上下标紧贴主字排，和主字之间的距离不是词间距
            if (not p.c.isspace() and not ch.c.isspace() and not (p.script or ch.script)
                    and ch.x0 - p.x1 > 0.22 * min(p.size, ch.size)
                    and not (is_cjk(p.c) or is_cjk(ch.c))):
                out.append(space_after(p))
        out.append(ch)
    return out


def _column_split(lines: list, size: float) -> tuple[list, list] | None:
    """找贯穿整段的栏间空白；窄字段、页码与列表标签仍随视觉行阅读。"""
    if len(lines) < 6:
        return None
    xs = sorted(lines, key=lambda ln: ln.x0)
    full = max(ln.x1 for ln in xs) - xs[0].x0
    right = xs[0].x1
    for i, ln in enumerate(xs[1:], 1):
        if ln.x0 - right > 1.5 * size:
            left, rest = xs[:i], xs[i:]
            wl = max(a.x1 for a in left) - min(a.x0 for a in left)
            wr = max(a.x1 for a in rest) - min(a.x0 for a in rest)
            ly0, ly1 = min(a.y0 for a in left), max(a.y1 for a in left)
            ry0, ry1 = min(a.y0 for a in rest), max(a.y1 for a in rest)
            overlap = min(ly1, ry1) - max(ly0, ry0)
            # 四栏中的单栏只占全宽约 1/5；同时保留绝对字宽门槛，避免把字段列表
            # 当成报纸分栏。每次只切一条空白，子区域继续递归分栏。
            if (len(left) >= 3 and len(rest) >= 3 and min(wl, wr) > max(5 * size, 0.14 * full)
                    and overlap > 0.5 * min(ly1 - ly0, ry1 - ry0)):
                return left, rest
        right = max(right, ln.x1)
    return None


def _cut(lines: list, depth: int = 0) -> list[list]:
    """XY-cut 分栏；通栏标题先隔开上下区域，再逐栏从左往右阅读。"""
    if len(lines) < 4 or depth > 16:
        return [lines]
    size = sorted(ln.size for ln in lines)[len(lines) // 2]
    ys = sorted(lines, key=lambda ln: ln.y0)
    bands, cur, bottom = [], [ys[0]], ys[0].y1
    for ln in ys[1:]:
        if ln.y0 - bottom > 2.2 * size:
            bands.append(cur)
            cur = []
        cur.append(ln)
        bottom = max(bottom, ln.y1)
    bands.append(cur)
    if len(bands) > 1:
        return [blk for band in bands for blk in _cut(band, depth + 1)]
    # 通栏标题往往紧贴正文，行距不够触发水平空带切分。只有标题上下确有分栏，
    # 且标题高度范围没有别的正文穿过时，才用这条标题作为横向隔断。
    full = max(ln.x1 for ln in lines) - min(ln.x0 for ln in lines)
    for ln in ys:
        if ln.size < 1.15 * size and ln.x1 - ln.x0 < 0.45 * full:
            continue
        band = [a for a in lines if a.y0 < ln.y1 and a.y1 > ln.y0]
        if len(band) != 1:
            continue
        top, bottom = min(a.y0 for a in band), max(a.y1 for a in band)
        before = [a for a in lines if a.y1 <= top]
        after = [a for a in lines if a.y0 >= bottom]
        if len(before) + len(band) + len(after) != len(lines):
            continue
        if _column_split(before, size) or _column_split(after, size):
            return [blk for part in (before, band, after) if part
                    for blk in _cut(part, depth + 1)]
    split = _column_split(lines, size)
    if split:
        return [blk for part in split for blk in _cut(part, depth + 1)]
    return [lines]


def _upright_columns(lines: list, total: int) -> list[list[Char]]:
    """识别逐字绘制的中文竖排正文；单个窄栏或几行字段不足以改变页面方向。"""
    single = [ln.chars[0] for ln in lines if len(ln.chars) == 1 and is_cjk(ln.chars[0].c)]
    columns: list[list[Char]] = []
    for ch in sorted(single, key=lambda c: c.cx):
        if columns and abs(ch.cx - columns[-1][0].cx) < 0.3 * min(ch.size, columns[-1][0].size):
            columns[-1].append(ch)
        else:
            columns.append([ch])
    runs = []
    for column in columns:
        run = []
        for ch in sorted(column, key=lambda c: c.cy):
            if run and not 0.65 * min(ch.size, run[-1].size) <= ch.cy - run[-1].cy <= 2.2 * max(ch.size, run[-1].size):
                if len(run) >= 6:
                    runs.append(run)
                run = []
            run.append(ch)
        if len(run) >= 6:
            runs.append(run)
    return runs if sum(map(len, runs)) >= 0.65 * total else []


def _vertical_row(chars: list[Char], pno: int) -> Row:
    return Row(chars, pno, min(c.x0 for c in chars), min(c.y0 for c in chars),
               max(c.x1 for c in chars), max(c.y1 for c in chars),
               Counter(round(c.size, 1) for c in chars).most_common(1)[0][0])


def _vertical_groups(rows: list[tuple[Row, bool]]) -> list[list[Row]]:
    """相互重叠的竖列归为同一区域，区域内按文字方向读，区域间仍从上往下。"""
    groups: list[list[tuple[Row, bool]]] = []
    for row, rtl in sorted(rows, key=lambda pair: pair[0].y0):
        if groups and row.y0 < max(r.y1 for r, _ in groups[-1]) - row.size:
            groups[-1].append((row, rtl))
        else:
            groups.append([(row, rtl)])
    out = []
    for group in groups:
        rtl = sum(len(r.chars) for r, right in group if right) >= sum(len(r.chars) for r, _ in group) / 2
        out.append([r for r, _ in sorted(group, key=lambda pair: (-pair[0].x0 if rtl else pair[0].x0,
                                                                 pair[0].y0))])
    return out


def page_rows(chars: list[Char], pno: int, tables: list[Table], rotated=()) -> list[Row]:
    def in_table(ch: Char) -> bool:
        return any(t.x0 - 1 <= ch.cx <= t.x1 + 1 and t.y0 - t.header_h - 1 <= ch.cy <= t.y1 + 1
                   for t in tables)

    body = [c for c in chars if not in_table(c)]
    present = {id(c) for c in body}
    vertical: list[tuple[Row, bool]] = []
    used: set[int] = set()
    for ln in rotated:
        seq = [c for c in ln.chars if id(c) in present]
        while seq and seq[0].c.isspace():
            seq.pop(0)
        while seq and seq[-1].c.isspace():
            seq.pop()
        if not seq:
            continue
        used.update(id(c) for c in ln.chars)
        # 原 PDF 的字符序列已经是列内顺序；90° 的整页旋转对应从左向右换列。
        vertical.append((_vertical_row(seq, pno), ln.wmode == 1 or ln.direction[1] > 0))
    lines = [ln for ln in make_lines([c for c in body if id(c) not in used]) if ln.text.strip()]
    inferred = _upright_columns(lines, sum(len(ln.chars) for ln in lines)) if lines else []
    if inferred:
        used.update(id(c) for run in inferred for c in run)
        lines = [ln for ln in lines if not any(id(c) in used for c in ln.chars)]
        vertical += [(_vertical_row(run, pno), True) for run in inferred]
    chunks = [_group(region, pno) for region in _cut(lines)] if lines else []
    vertical_groups = _vertical_groups(vertical)
    if vertical_groups:
        # 普通正文按 _cut 给出的顺序保留；只在相邻区域间插入竖排区，避免把多栏
        # 已排好的顺序再次按 y 打散。
        for group in sorted(vertical_groups, key=lambda g: min(r.y0 for r in g)):
            top = min(r.y0 for r in group)
            pos = next((i for i, chunk in enumerate(chunks) if chunk and min(r.y0 for r in chunk) > top), len(chunks))
            chunks[pos:pos] = [[row] for row in group]
    out: list[Row] = []
    for rank, rows in enumerate(chunks):
        box = (min(r.x0 for r in rows), min(r.y0 for r in rows),
               max(r.x1 for r in rows), max(r.y1 for r in rows)) if rows else None
        for row in rows:
            row.rank, row.region = rank, box
        out += rows
    return out


def _group(lines: list, pno: int) -> list[Row]:
    """同一基线上的几段合成一行。"""
    lines = sorted(lines, key=lambda ln: (ln.base, ln.x0))
    groups: list[list] = []
    for ln in lines:
        for grp in groups[-3:]:
            ref = grp[0]
            if (abs(ln.base - ref.base) < 0.4 * min(ln.size, ref.size)
                    and all(ln.x0 >= o.x1 - 1 or ln.x1 <= o.x0 + 1 for o in grp)):
                grp.append(ln)
                break
        else:
            groups.append([ln])
    out: list[Row] = []
    for grp in groups:
        grp.sort(key=lambda ln: ln.x0)
        seq: list[Char] = []
        for ln in grp:
            if seq and not seq[-1].c.isspace() and not ln.chars[0].c.isspace():
                seq.append(space_after(seq[-1]))
            seq.extend(ln.chars)
        seq = _spaced(seq)
        lead = 0
        while seq and seq[0].c.isspace():
            lead += 0 if seq[0].synthetic else 1
            seq.pop(0)
        while seq and seq[-1].c.isspace():
            seq.pop()
        vis = [c for c in seq if not c.c.isspace()]
        if not vis:
            continue
        size = Counter(round(c.size, 1) for c in vis).most_common(1)[0][0]
        out.append(Row(seq, pno, min(c.x0 for c in vis), min(c.y0 for c in vis),
                       max(c.x1 for c in vis), max(c.y1 for c in vis), size, lead))
    out.sort(key=lambda r: (round(r.y0, 1), r.x0))
    return out


_DIGITS = re.compile(r"\d+")


def _edge_key(r: Row) -> tuple:
    return _DIGITS.sub("#", r.text.replace(" ", "")), round(r.y0 / 8)


def drop_edges(pages: list[list[Row]], heights: list[float]) -> None:
    """去掉页眉页脚：页面上下边缘、在多数页面同一位置重复出现的行（页码数字不计）。"""
    n = len(pages)
    cnt: Counter = Counter()
    for rows, h in zip(pages, heights):
        cnt.update({_edge_key(r) for r in rows if r.y1 < 0.09 * h or r.y0 > 0.91 * h})
    edges = {k for k, v in cnt.items() if n >= 3 and v >= max(3, 0.4 * n)}
    for i, (rows, h) in enumerate(zip(pages, heights)):
        pages[i] = [r for r in rows
                    if not ((r.y1 < 0.09 * h or r.y0 > 0.91 * h)
                            and (_edge_key(r) in edges or r.text.strip() == str(r.page)))]
