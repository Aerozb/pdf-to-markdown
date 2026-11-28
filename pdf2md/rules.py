"""只画横线的表格（网页导出常见）：横线按格分段画，段与段的接缝就是列界，补出竖线。"""
from __future__ import annotations

from .model import Char, Seg

_TOL = 2.0


def _joints(segs: list[Seg]) -> tuple[float, float, list[float]]:
    ss = sorted(segs, key=lambda s: s.a0)
    pts: list[float] = []
    for a, b in zip(ss, ss[1:]):
        x = (a.a1 + b.a0) / 2
        if abs(a.a1 - b.a0) <= _TOL and (not pts or x - pts[-1] > _TOL):
            pts.append(x)
    return ss[0].a0, max(s.a1 for s in ss), pts


def _same(a: list[float], b: list[float]) -> bool:
    return len(a) == len(b) and all(abs(x - y) <= _TOL for x, y in zip(a, b))


def _rows(chars: list[Char], x0: float, x1: float) -> list[list[Char]]:
    """表格横向范围里的字按字心聚成视觉行。"""
    out: list[list[Char]] = []
    for c in sorted((c for c in chars if x0 <= c.cx <= x1 and not c.c.isspace()), key=lambda c: c.cy):
        if out and abs(c.cy - out[-1][0].cy) < 0.5 * c.size:
            out[-1].append(c)
        else:
            out.append([c])
    return out


def _fits(row: list[Char], cols: list[float]) -> bool:
    """这一行像表格里的一行：每个词都落在某一栏里，没有跨过列界。"""
    row = sorted(row, key=lambda c: c.x0)
    words: list[list[Char]] = []
    for c in row:
        if words and c.x0 - words[-1][-1].x1 <= 0.6 * c.size:
            words[-1].append(c)
        else:
            words.append([c])
    for w in words:
        a, b = w[0].x0, max(c.x1 for c in w)
        if any(a + 1 < x < b - 1 for x in cols[1:-1]):
            return False
    if len(words) >= 2:
        return True
    # 竖排的窄栏表头一行只有一个字（「最 / 大 / 长 / 度」），落在中间某一栏里；
    # 顶着表格左边的一个词多半是表格上方的小标题
    return words[0][0].x0 > cols[1] - 1


def rule_tables(segs: list[Seg], chars: list[Char]) -> list[Seg]:
    """给只有横线的表补出竖线和缺的上下边。页面上已经画了竖线的不动。"""
    if any(not s.horiz for s in segs):
        return []
    by_y: dict[float, list[Seg]] = {}
    for s in segs:
        if s.horiz:
            by_y.setdefault(round(s.pos, 1), []).append(s)
    lines = []
    for y in sorted(by_y):
        x0, x1, pts = _joints(by_y[y])
        if len(pts) >= 2:
            lines.append((y, x0, x1, pts))
    # 列界一样、上下挨着的几条横线是同一张表
    groups: list[list[tuple]] = []
    for ln in lines:
        g = groups[-1] if groups else None
        if g and _same(g[-1][3], ln[3]) and abs(g[-1][1] - ln[1]) <= 4 and ln[0] - g[-1][0] < 150:
            g.append(ln)
        else:
            groups.append([ln])
    out: list[Seg] = []
    for g in groups:
        x0, x1 = min(l[1] for l in g), min(l[2] for l in g)
        cols = [x0] + g[0][3] + [x1]
        rows = _rows(chars, x0, x1)
        top, bot = g[0][0], g[-1][0]
        size = max((c.size for r in rows for c in r), default=8.0)
        # 表头在第一条横线上面（表头上沿不画线）：紧挨着、像表格行的那几行收进来
        above = [r for r in rows if max(c.y1 for c in r) <= top + 1]
        edge = top
        for r in reversed(above):
            if edge - max(c.y1 for c in r) > 1.6 * size or not _fits(r, cols):
                break
            edge = min(c.y0 for c in r)
        if edge < top:
            top = edge - 3
            out.append(Seg(True, x0, x1, top, pid=-2))
        # 最后一条横线下面紧跟着的一行也是表格里的（底边不画线）
        below = [r for r in rows if min(c.y0 for c in r) >= bot - 1]
        edge = bot
        for r in below:
            if min(c.y0 for c in r) - edge > 1.6 * size or not _fits(r, cols):
                break
            edge = max(c.y1 for c in r)
        if edge > bot:
            bot = edge + 3
            out.append(Seg(True, x0, x1, bot, pid=-2))
        if len(g) < 2 and top == g[0][0] and bot == g[0][0]:
            continue
        for x in cols:
            out.append(Seg(False, top, bot, x, pid=-2))
    return out
