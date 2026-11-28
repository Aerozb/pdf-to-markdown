"""整份 PDF 转 Markdown：逐页取元素、识别表格与正文块、跨页续接、输出。"""
from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import pymupdf

from .blocks import Blk, _soft, doc_ctx, page_blocks
from .extract import extract_page
from .figures import find_figures, repeated, strip
from .formulas import find_formulas
from .inline import asset_url, escape_md
from .images import export_images
from .layout import _Grid
from .ocr import mark_code, needs_ocr, ocr_page, snap_sizes
from .render import to_markdown
from .rows import drop_edges, page_rows
from .tables_md import cell_signature, col_map, header_text, merge_grids, to_grid


def _figures(doc, raw, figs, asset_dir: Path, rel: str, kind: str = "fig") -> list[Blk]:
    """矢量插图、公式连同压在上面的文字整块渲染；图里的字放进替代文字，搜得到。"""
    out = []
    for k, (x0, y0, x1, y1, text) in enumerate(figs, 1):
        asset_dir.mkdir(parents=True, exist_ok=True)
        name = f"p{raw.pno:03d}-{kind}{k}.png"
        clip = pymupdf.Rect(x0 - 2, y0 - 2, x1 + 2, y1 + 2) & doc[raw.pno - 1].rect
        doc[raw.pno - 1].get_pixmap(dpi=144, clip=clip).save(asset_dir / name)
        alt = escape_md(text[:120] + ("…" if len(text) > 120 else ""))
        b = Blk("image", raw.pno, y0, y1, x0)
        b.x1 = x1
        b.md = f"![{alt}]({asset_url(rel, name)})"
        out.append(b)
    return out


def _scanned_figures(raw, asset_dir: Path | None, rel: str) -> list[Blk]:
    """扫描图来自纠偏后的彩色图像，不能按纠偏坐标再裁原 PDF。"""
    if asset_dir is None:
        return []
    out = []
    for k, (x0, y0, x1, y1, text, png) in enumerate(raw.scan_figs, 1):
        asset_dir.mkdir(parents=True, exist_ok=True)
        name = f"p{raw.pno:03d}-scan{k}.png"
        (asset_dir / name).write_bytes(png)
        b = Blk("image", raw.pno, y0, y1, x0, x1=x1)
        b.md = f"![{escape_md(text)}]({asset_url(rel, name)})"
        out.append(b)
    return out


def _place(page: list[Blk], rows) -> None:
    """表格、图片排进阅读顺序：落在哪个版块里就跟着那个版块；夹在版块之间的，
    排在它下面那个版块前面。"""
    regions: dict[int, tuple] = {}
    for r in rows:
        if r.region:
            regions.setdefault(r.rank, r.region)
    for b in page:
        if b.rows or not regions:
            continue
        cy = (b.y0 + b.y1) / 2 if b.y1 > b.y0 else b.y0
        if b.kind != "image":
            inside = [k for k, (x0, y0, x1, y1) in regions.items()
                      if x0 - 2 <= b.x0 + 1 <= x1 + 2 and y0 - 2 <= cy <= y1 + 2]
            below = [k for k, (_, y0, _, _) in regions.items() if y0 >= b.y0 - 2]
            b.rank = min(inside) if inside else min(below) - 0.5 if below else max(regions) + 0.5
            continue
        width = max(1, b.x1 - b.x0)
        inside = [k for k, (x0, y0, x1, y1) in regions.items()
                  if min(b.x1, x1) - max(b.x0, x0) >= 0.5 * min(width, x1 - x0)
                  and (x0 <= (b.x0 + b.x1) / 2 <= x1 or abs(b.x0 - x0) <= 4)
                  and y0 - 2 <= cy <= y1 + 2]
        if inside:
            b.rank = min(inside)
            continue
        # 按上沿比：表格比它右边那段说明更高时，说明的上沿落在表格中间
        # 图标在标题左侧时归入相邻标题；另一栏的图不能切进本栏列表。
        beside = [k for k, (x0, y0, x1, y1) in regions.items()
                  if b.kind == "image" and 0 <= x0 - b.x1 <= 24
                  and b.y0 - 4 <= y0 <= b.y1 + 4]
        if beside:
            b.rank = min(beside) - 0.1
            continue
        below = [k for k, (x0, y0, x1, y1) in regions.items()
                 if y0 >= b.y0 - 2 and min(b.x1, x1) > max(b.x0, x0)]
        b.rank = min(below) - 0.5 if below else max(regions) + 0.5


def _order_images(page: list[Blk]) -> None:
    """同一排图片按左到右，微小的上下错位不颠倒阅读顺序。"""
    for i in range(len(page)):
        if page[i].kind != "image":
            continue
        j = i + 1
        while j < len(page) and page[j].kind == "image" and page[j].rank == page[i].rank:
            a, b = page[i], page[j]
            overlap = min(a.y1, b.y1) - max(a.y0, b.y0)
            if overlap < 0.7 * min(a.y1 - a.y0, b.y1 - b.y0):
                break
            j += 1
        if j > i + 1:
            page[i:j] = sorted(page[i:j], key=lambda b: b.x0)


def _drop_orphan_headers(raws, tables, rows) -> None:
    """页底只剩表头底线时，次页重复表头已完整保留，删除散落的重复碎字。"""
    for i in range(len(raws) - 1):
        raw = raws[i]
        if not tables[i + 1]:
            continue
        first = min(tables[i + 1], key=lambda t: t.y0 - t.header_h)
        if first.y0 - first.header_h > 0.2 * raws[i + 1].height:
            continue
        head = "".join(header_text(to_grid(first)))
        head = "".join(c for c in head if not c.isspace())
        candidates = [r for r in rows[i] if r.y0 > 0.85 * raw.height]
        text = "".join(c.c for r in candidates for c in r.chars if not c.c.isspace())
        if (not head or not candidates or len(text) > 80 or Counter(head) != Counter(text)
                or not all(r.bold for r in candidates)):
            continue
        top, bottom = min(r.y0 for r in candidates), max(r.y1 for r in candidates)
        if not any(s.horiz and bottom - 3 <= s.pos <= bottom + 10
                   and s.a0 <= first.x0 + 4 and s.a1 >= first.x1 - 4 for s in raw.segs):
            continue
        if any(t.y1 >= top for t in tables[i]):
            continue
        rows[i] = [r for r in rows[i] if r not in candidates]


def _continued_top(praw, ptabs, prows, raw, tabs, rws) -> float | None:
    """这一页开头的表是不是上一页那张表的续表（续表没有重复表头）。

    上一页以表格收尾、这一页一上来就是表格、两张表列数相同，而这一页「表头」和上一页
    表头不同：那个「表头」其实是续表的第一行正文，要按没有表头重算。是续表就返回
    这张表的顶边。
    """
    if not ptabs or not tabs:
        return None
    last = max(ptabs, key=lambda t: t.y1)
    if any(last.y1 < r.cy and r.y0 < 0.91 * praw.height for r in prows):
        return None
    first = min(tabs, key=lambda t: t.y0)
    top = first.y0 - first.header_h
    if any(r.cy < top and r.y1 > 0.09 * raw.height for r in rws):
        return None
    a, b = to_grid(last), to_grid(first)
    if not first.header_cells or col_map(a, b) is None or _head_of(a) == header_text(b):
        return None
    return top


def _head_of(g) -> list[str]:
    """表头内容签名；没认出表头的，拿第一行正文当表头（渲染时也是这么处理的）。"""
    if g.header or not g.body:
        return header_text(g)
    r0 = min(x[0] for x in g.body)
    return [cell_signature(x[4])
            for x in sorted((x for x in g.body if x[0] == r0), key=lambda x: x[1])]


def _continues(prev: Blk, nxt: Blk, ctx) -> bool:
    """上一页最后一块和这一页第一块是不是同一段（同一张表）被分页切开了。"""
    if prev.kind == "table" and nxt.kind == "table":
        a, b = prev.grid, nxt.grid
        if col_map(a, b) is None:
            return False
        if not a.header and b.header and _head_of(a) == header_text(b):
            # 上一张只有一行（就是表头，在页底），下一页接着正文：同一张表
            if len({x[0] for x in a.body}) == 1:
                return True
            return False       # 上一张的表头在它第一行，和这张一样：是另一张表
        return not b.header or header_text(b) == header_text(a) or not a.header
    if prev.kind == nxt.kind == "code" and not nxt.lang:
        return abs(prev.x0 - nxt.x0) <= 3 or prev.md.count("{") > prev.md.count("}")
    if nxt.kind == "para" and prev.kind in ("para", "item") and nxt.rows and prev.rows:
        last, first = prev.rows[-1], nxt.rows[0]
        x = prev.text_x if prev.kind == "item" else prev.rows[0].x0
        margin = ctx.margin.get(last.page, 0)
        return (abs(first.size - last.size) < 0.6 and abs(first.x0 - x) <= 3
                and _soft(last, first, margin)
                and not last.text.rstrip().endswith(("。", "：", ":", "！", "？")))
    return False


def convert(pdf: str | os.PathLike, asset_dir: str | os.PathLike | None = None,
            rel: str = "", ocr: bool = True, screenshot_ocr: bool = False) -> str:
    doc = pymupdf.open(pdf)
    try:
        # /Rotate 只改变 page.rect，提取坐标仍是未旋转坐标；先在内存里统一视觉坐标。
        for page in doc:
            if page.rotation:
                page.remove_rotation()
        digests: dict = {}  # 文档内相同图片资源只计算一次摘要。
        raws = [extract_page(doc[i], i + 1, digests) for i in range(len(doc))]
        if ocr:
            for raw in raws:
                if needs_ocr(raw):
                    ocr_page(doc[raw.pno - 1], raw, figures=bool(asset_dir))
            mark_code(raws)
            snap_sizes(raws)
        assets = Path(asset_dir) if asset_dir else None
        skip = repeated(raws) if assets else set()
        tables: list[list] = []
        rows: list[list] = []
        figures: dict[int, list[Blk]] = {}
        for i, raw in enumerate(raws):
            figures[raw.pno] = _scanned_figures(raw, assets, rel)
            tabs = _Grid(raw).build()
            figs = find_figures(raw, tabs, skip) if assets else []
            if figs:
                figures[raw.pno].extend(_figures(doc, raw, figs, assets, rel))
                strip(raw, figs)
                tabs = _Grid(raw).build()
            # 可确认结构的公式输出 LaTeX；其余保留图像或原始文字，避免猜写公式。
            forms = find_formulas(raw, tabs)
            consumed = []
            for k, form in enumerate(forms, 1):
                x0, y0, x1, y1, text, latex = form
                if latex:
                    b = Blk("math", raw.pno, y0, y1, x0, md=latex, x1=x1)
                    figures.setdefault(raw.pno, []).append(b)
                elif assets:
                    figures.setdefault(raw.pno, []).extend(
                        _figures(doc, raw, [form[:5]], assets, rel, f"formula{k}-"))
                else:
                    continue
                consumed.append(form)
            if consumed:
                strip(raw, consumed)
                tabs = _Grid(raw).build()
            rws = page_rows(raw.chars, raw.pno, tabs, raw.rotated)
            top = _continued_top(raws[i - 1], tables[-1], rows[-1], raw, tabs, rws) if i else None
            if top is not None:
                g = _Grid(raw)
                g.cont_top = top + 1
                tabs = g.build()
                rws = page_rows(raw.chars, raw.pno, tabs, raw.rotated)
            tables.append(tabs)
            rows.append(rws)
        drop_edges(rows, [raw.height for raw in raws])
        _drop_orphan_headers(raws, tables, rows)
        ctx = doc_ctx(rows, [raw.width for raw in raws])
        imgs = export_images(doc, raws, tables, assets, rel, screenshot_ocr and ocr)
        blocks: list[Blk] = []
        for raw, tabs, rws in zip(raws, tables, rows):
            page = page_blocks(rws, raw, tabs, ctx)
            for t in tabs:
                g = to_grid(t)
                if g.ncols:
                    page.append(Blk("table", raw.pno, t.y0 - t.header_h, t.y1, t.x0, grid=g, x1=t.x1))
            page += imgs.get(raw.pno, []) + figures.get(raw.pno, [])
            _place(page, rws)
            page.sort(key=lambda b: (b.rank, b.y0, b.x0))
            _order_images(page)
            if blocks and page and _continues(blocks[-1], page[0], ctx):
                a, b = blocks[-1], page.pop(0)
                if a.kind == "table":
                    skip = bool(b.grid.header) and header_text(b.grid) == header_text(a.grid)
                    merge_grids(a.grid, b.grid, skip)
                elif a.kind == "code":
                    a.md += "\n" + b.md
                else:
                    a.breaks.append(False)
                    a.rows += b.rows
                    a.breaks += b.breaks
            blocks += page
        return to_markdown(blocks)
    finally:
        doc.close()
