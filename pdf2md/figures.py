"""矢量插图：流程图、示意图这类由线条、箭头、图标和零散标签拼成的区域，整块渲染成图片。

这种区域按文字逐行输出只剩一堆零碎标签，箭头和框的关系全丢了。判据：
- 由绘制路径和嵌入图片聚成一簇（彼此相距不到 _GAP）；
- 簇里至少有两个「图形」元素：图片，或含斜线、曲线的路径（箭头、图标、连线）。
  只有横竖线的簇是表格、分隔线、代码框，不算；
- 不是装正文的外框：框里的字大多是写满框宽的整行文字，那是正文加了个边框；
- 不切断正文：同一行字一部分在框里、一部分在框外，说明它只是夹在文字里的小图标。

多数页面同一位置都有的（页眉 logo、侧边装饰）、铺满整页的背景不参与聚簇。
"""
from __future__ import annotations

from collections import Counter

from .layout import make_lines
from .model import Char, Table
from .text import is_cjk

_GAP = 6.0          # 元素相距不到这么远算同一簇
_JOIN = 24.0        # 两个图形簇相距不到这么远，合成同一张图（图标、箭头、虚线框）
_MIN_SIDE = 40.0    # 插图最小边长


def _key(x0, y0, x1, y1) -> tuple:
    return round(x0 / 3), round(y0 / 3), round(x1 / 3), round(y1 / 3)


def repeated(raws) -> set:
    """多数页面上同一位置都有的绘制路径、图片：页眉页脚的装饰，不是插图。"""
    n = len(raws)
    if n < 4:
        return set()
    cnt: Counter = Counter()
    for raw in raws:
        keys = {_key(s.x0, s.y0, s.x1, s.y1) for s in raw.shapes}
        keys |= {_key(i.x0, i.y0, i.x1, i.y1) for i in raw.imgs}
        cnt.update(keys)
    return {k for k, v in cnt.items() if v >= 0.4 * n}


def _clusters(items: list[list], gap: float) -> list[list]:
    """按外接框相距不到 gap 聚簇。items 元素为 [x0, y0, x1, y1, ...]，返回各簇的成员。"""
    parent = list(range(len(items)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = sorted(range(len(items)), key=lambda i: items[i][0])
    active: list[int] = []
    for i in order:
        a = items[i]
        active = [j for j in active if items[j][2] + gap >= a[0]]
        for j in active:
            b = items[j]
            if b[1] - gap <= a[3] and a[1] - gap <= b[3]:
                parent[find(i)] = find(j)
        active.append(i)
    groups: dict[int, list] = {}
    for i in range(len(items)):
        groups.setdefault(find(i), []).append(items[i])
    return list(groups.values())


def _box(members) -> list:
    return [min(m[0] for m in members), min(m[1] for m in members),
            max(m[2] for m in members), max(m[3] for m in members)]


def _inside(c: Char, b, pad: float = 1.0) -> bool:
    return b[0] - pad <= c.cx <= b[2] + pad and b[1] - pad <= c.cy <= b[3] + pad


def _textual(b, chars: list[Char]) -> bool:
    """框里装的是正文：大多数字落在写到接近框宽的长行上。"""
    lines = [ln for ln in make_lines([c for c in chars if _inside(c, b)]) if ln.text.strip()]
    vis = sum(len(ln.text.strip()) for ln in lines)
    if not vis:
        return False
    wide = sum(len(ln.text.strip()) for ln in lines if ln.x1 - ln.x0 > 0.5 * (b[2] - b[0]))
    return wide > 0.5 * vis


def _absorb(b, chars: list[Char]) -> list | None:
    """把一半落在框里的标签整行收进来；收进来的是一长行正文就说明认错了，返回 None。"""
    for _ in range(4):
        grown = b
        # 按行带取整行（不按横向截断），标签才不会被切成两半
        for ln in make_lines([c for c in chars if b[1] - 20 <= c.cy <= b[3] + 20]):
            vis = [c for c in ln.chars if not c.c.isspace()]
            inn = [c for c in vis if _inside(c, b)]
            if not inn:
                continue
            if len(vis) - len(inn) > max(4, len(inn)):
                return None
            # 整行都在框里的也要按字形外沿扩：字的中心在框里，笔画可能伸出框外
            grown = [min(grown[0], ln.x0), min(grown[1], ln.y0),
                     max(grown[2], ln.x1), max(grown[3], ln.y1)]
        if grown == b:
            break
        b = grown
    return b


def _labels(raw, box) -> str:
    """先按标签所在的小框拼行，再排框，避免并列竖框被逐行横扫成碎词。"""
    groups: dict[tuple | None, list[Char]] = {}
    frames = [b for b in [*raw.boxes, *(s for s in raw.shapes if s.frame)]
              if box[0] - 1 <= b.x0 and b.x1 <= box[2] + 1
              and box[1] - 1 <= b.y0 and b.y1 <= box[3] + 1]
    for c in raw.chars:
        if not _inside(c, box):
            continue
        containers = [b for b in frames if b.x0 <= c.cx <= b.x1 and b.y0 <= c.cy <= b.y1]
        b = min(containers, key=lambda b: (b.x1-b.x0)*(b.y1-b.y0)) if containers else None
        key = (b.x0, b.y0, b.x1, b.y1) if b else None
        groups.setdefault(key, []).append(c)
    parts = []
    for box_key, chars in groups.items():
        lines = sorted((ln for ln in make_lines(chars) if ln.text.strip()), key=lambda ln: (ln.y0, ln.x0))
        if box_key is None:
            parts.extend((ln.y0, ln.x0, ln.text.strip()) for ln in lines)
            continue
        text = ""
        for ln in lines:
            tail = ln.text.strip()
            text += (" " if text and not is_cjk(text[-1]) and not is_cjk(tail[0]) else "") + tail
        parts.append((box_key[1], box_key[0], text))
    return " ".join(text for _, _, text in sorted(parts, key=lambda p: (round(p[0] / 4), p[1])))


def find_figures(raw, tables: list[Table], skip: set) -> list[tuple]:
    """本页的矢量插图，返回 [(x0, y0, x1, y1, 图内文字)]。"""
    area = raw.width * raw.height

    def in_table(x0, y0, x1, y1) -> bool:
        return any(t.x0 - 2 <= x0 and x1 <= t.x1 + 2 and t.y0 - t.header_h - 2 <= y0
                   and y1 <= t.y1 + 2 for t in tables)

    # 元素：[x0, y0, x1, y1, 是否实质图形, 是否含斜线曲线, 是否图片]
    items: list[list] = []
    seen: set = set()
    for kind, objs in (("shape", raw.shapes), ("img", raw.imgs)):
        for o in objs:
            k = _key(o.x0, o.y0, o.x1, o.y1)
            if k in skip or (k, kind) in seen:
                continue
            seen.add((k, kind))
            w, h = o.x1 - o.x0, o.y1 - o.y0
            if w * h > 0.6 * area or in_table(o.x0, o.y0, o.x1, o.y1):
                continue
            img = kind == "img"
            curvy = not img and o.graphic
            items.append([o.x0, o.y0, o.x1, o.y1, img or (curvy and max(w, h) > 8), curvy, img])
    if not any(it[4] for it in items):
        return []
    # 先按小间距聚成簇（箭头杆和箭头、图标的各个零件），再把相距不远的簇合成一张图。
    # 只有横竖线的簇（表格、分隔线）不参与，免得把图和旁边的表连成一片
    groups = [g for g in _clusters(items, _GAP) if any(m[4] or m[5] for m in g)]
    boxes = []
    for g in groups:
        b = _box(g)
        imgs = [m for m in g if m[6]]
        # 截图上叠着标注框、箭头：图片和压在它上面的矢量一起算图形
        marked = any(not m[6] and any(i[0] - 1 <= m[0] and m[2] <= i[2] + 1 and i[1] - 1 <= m[1]
                                      and m[3] <= i[3] + 1 for i in imgs) for m in g)
        boxes.append(b + [sum(m[4] for m in g), any(m[5] for m in g) or marked, marked])
    out = []
    for g in _clusters(boxes, _JOIN):
        b = _box(g)
        # 只有图片、没有矢量的，按普通图片一张张导出
        if not any(m[5] for m in g):
            continue
        need = 1 if any(m[6] for m in g) else 2
        if sum(m[4] for m in g) < need or min(b[2] - b[0], b[3] - b[1]) < _MIN_SIDE:
            continue
        if _textual(b, raw.chars):
            continue
        b = _absorb(b, raw.chars)
        if b is None:
            continue
        out.append((b[0], b[1], b[2], b[3], _labels(raw, b)))
    return out


def strip(raw, figs: list[tuple]) -> None:
    """图里的字、线、图片已经画进插图，不再参与表格、正文识别。"""
    if not figs:
        return

    def gone(x0, y0, x1, y1) -> bool:
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        return any(f[0] - 1 <= cx <= f[2] + 1 and f[1] - 1 <= cy <= f[3] + 1 for f in figs)

    raw.chars = [c for c in raw.chars if not gone(c.x0, c.y0, c.x1, c.y1)]
    raw.imgs = [i for i in raw.imgs if not gone(i.x0, i.y0, i.x1, i.y1)]
    raw.dots = [d for d in raw.dots if not gone(d.x0, d.y0, d.x1, d.y1)]
    raw.boxes = [d for d in raw.boxes if not gone(d.x0, d.y0, d.x1, d.y1)]
    raw.segs = [s for s in raw.segs
                if not (gone(s.a0, s.pos, s.a1, s.pos) if s.horiz else gone(s.pos, s.a0, s.pos, s.a1))]
