"""对部首 ToUnicode 的相邻码位误映射做保守字形核验。

少数字体的 ToUnicode 比实际字形偏移一位。只在可见字形明显更接近相邻
部首时修正；普通汉字、低置信度和真正的部首均保留规范化结果。
"""
from __future__ import annotations

from functools import lru_cache

import pymupdf

from .text import norm_char

_SIDE = 32


def _mask(pix):
    data = pix.samples
    points = [(x, y) for y in range(pix.height) for x in range(pix.width)
              if data[y * pix.stride + x * pix.n] < 150]
    if not points:
        return frozenset()
    x0, y0 = min(x for x, _ in points), min(y for _, y in points)
    w = max(x for x, _ in points) - x0 + 1
    h = max(y for _, y in points) - y0 + 1
    # 重采样前先取墨迹外框，避免不同字体的字面留白左右匹配结果。
    return frozenset((min(_SIDE - 1, (x - x0) * _SIDE // w),
                      min(_SIDE - 1, (y - y0) * _SIDE // h)) for x, y in points)


@lru_cache(maxsize=256)
def _template(char):
    with pymupdf.open() as doc:
        p = doc.new_page(width=80, height=80)
        p.insert_text((8, 65), char, fontname="china-s", fontsize=60)
        return _mask(p.get_pixmap(colorspace=pymupdf.csGRAY, alpha=False))


def _similarity(a, b):
    if not a or not b:
        return 0.0
    def covered(src, dst):
        return sum(any((x + dx, y + dy) in dst for dx in (-1, 0, 1) for dy in (-1, 0, 1))
                   for x, y in src) / len(src)
    return (covered(a, b) + covered(b, a)) / 2


def _holes(mask):
    """封闭留白数量可区分口/日/目；单靠笔画重叠会把多横线字误认成口。"""
    empty = {(x, y) for x in range(_SIDE) for y in range(_SIDE)} - mask
    holes = 0
    while empty:
        todo = [empty.pop()]
        size = 0
        edge = False
        while todo:
            x, y = todo.pop()
            size += 1
            edge |= x in (0, _SIDE - 1) or y in (0, _SIDE - 1)
            for p in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if p in empty:
                    empty.remove(p)
                    todo.append(p)
        holes += int(not edge and size >= 8)
    return holes


def radical_char(page, bbox, char):
    """拓扑一致、字形匹配 >=0.82 且比原映射高至少 0.15 才更正。"""
    original = norm_char(char)
    value = ord(char)
    if not 0x2F00 <= value <= 0x2FD5:
        return original
    rect = pymupdf.Rect(bbox)
    if min(rect.width, rect.height) < 2:
        return original
    # 仅裁单字，不外扩，避免旁边字的笔画改变判据。
    pix = page.get_pixmap(matrix=pymupdf.Matrix(4, 4), clip=rect,
                          colorspace=pymupdf.csGRAY, alpha=False)
    shape = _mask(pix)
    score = _similarity(shape, _template(original))
    if score >= 0.9:
        return original
    candidates = [(score, original)]
    for offset in (-1, 1):
        if 0x2F00 <= value + offset <= 0x2FD5:
            text = norm_char(chr(value + offset))
            template = _template(text)
            if _holes(shape) == _holes(template):
                candidates.append((_similarity(shape, template), text))
    best, text = max(candidates)
    return text if best >= 0.82 and best - score >= 0.15 else original
