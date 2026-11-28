"""嵌入图导出：原图保真、遮挡合成、过滤版面背景。"""
from __future__ import annotations

from collections import Counter
from bisect import bisect_right
import math
from pathlib import Path

import pymupdf

from .blocks import Blk
from .inline import asset_url, escape_md
from .model import Cell, Char, Img, Line


def _rect(im):
    return pymupdf.Rect(im.x0, im.y0, im.x1, im.y1)


def _position(im):
    return (im.digest, *(round(v / 3) for v in (im.x0, im.y0, im.x1, im.y1)))


def _margin(raw, im):
    """重复不是装饰的充分条件；只过滤完整落在页边的小图。"""
    cx, cy = (im.x0+im.x1)/2, (im.y0+im.y1)/2
    corner = ((cx <= 0.1*raw.width or cx >= 0.9*raw.width)
              and (cy <= 0.15*raw.height or cy >= 0.85*raw.height))
    return ((im.x1-im.x0)*(im.y1-im.y0) < 0.03*raw.width*raw.height
            and (im.y1 <= 0.12*raw.height or im.y0 >= 0.88*raw.height
                 or im.x1 <= 0.1*raw.width or im.x0 >= 0.9*raw.width or corner))


def _groups(images):
    """只合并实际重叠的图片；同一行并排的图片仍独立。"""
    groups = []
    for im in sorted(images, key=lambda i: (round(i.y0 / 3), i.x0)):
        group = [im]
        remaining = list(groups)
        while True:
            hit = next((j for j, prev in enumerate(remaining)
                        if any((_rect(a) & _rect(b)).get_area() >
                               0.02 * min(_rect(a).get_area(), _rect(b).get_area())
                               for a in group for b in prev)), None)
            if hit is None:
                break
            group.extend(remaining.pop(hit))
        groups = remaining + [group]
    return sorted(groups, key=lambda g: (round(min(i.y0 for i in g) / 3), min(i.x0 for i in g)))


def _original(doc, im):
    """未旋转、未裁切的单图保留源像素；软蒙版合成后保存透明 PNG。"""
    if not im.xref or im.clipped or len(im.transform) != 6:
        return None
    a, b, c, d, _, _ = im.transform
    if a <= 0 or d <= 0 or abs(b) > 0.01 or abs(c) > 0.01:
        return None
    data = doc.extract_image(im.xref)
    if not data:
        return None
    if data.get("smask"):
        pix = pymupdf.Pixmap(doc, im.xref)
        mask = pymupdf.Pixmap(doc, data["smask"])
        if pix.n - pix.alpha > 3:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        if pix.alpha:
            return pix.tobytes("png"), "png"
        return pymupdf.Pixmap(pix, mask).tobytes("png"), "png"
    return data["image"], data["ext"]


def _render_scale(group, box):
    """按源图密度合成，避免细小裁剪让高清截图被固定 DPI 降采样。"""
    scale = 2.0  # 叠加的文字/矢量至少按 144 dpi 绘制。
    for im in group:
        if len(im.transform) == 6:
            a,b,c,d,_,_ = im.transform
            width,height = math.hypot(a,b),math.hypot(c,d)
        else:
            width,height = im.x1-im.x0,im.y1-im.y0
        scale = max(scale,im.pixel_width/max(width,1),im.pixel_height/max(height,1))
    # 留两像素应对 clip 的整像素向外取整；长边和总像素都受限，超高密度图不会撑爆内存。
    side,pixels = 8192,16_000_000
    return min(scale,(side-2)/max(box.width,box.height,1),
               math.sqrt((pixels-4*side)/max(box.width*box.height,1)))


def _caption(raw, im):
    """紧邻图下的居中短行可作替代文字，避免用不相关段落命名。"""
    from .layout import make_lines
    lines = make_lines([c for c in raw.chars if im.y1 <= c.cy <= im.y1 + 24])
    for line in lines:
        text = line.text.strip()
        if (0 < len(text) <= 40 and line.x0 >= im.x0 - 4 and line.x1 <= im.x1 + 4
                and abs((line.x0 + line.x1 - im.x0 - im.x1) / 2) < 0.2 * (im.x1 - im.x0)):
            return text
    return ""


def _empty_cell(raw, table, cells, ys, im):
    """只有图片的格没有文字锚点；只在完整实线外框内按缺失内边界恢复跨度。"""
    xs = table.cols
    height, width = len(ys)-1, len(xs)-1
    row = min(max(bisect_right(ys, (im.y0+im.y1)/2)-1, 0), height-1)
    col = min(max(bisect_right(xs, (im.x0+im.x1)/2)-1, 0), width-1)
    if min(row, col) < 0:
        return None

    def stroke(horizontal, pos, lo, hi):
        spans = sorted((max(lo,s.a0),min(hi,s.a1)) for s in raw.segs
                       if s.horiz == horizontal and abs(s.pos-pos) <= 1.2
                       and min(hi,s.a1)-max(lo,s.a0) > 0.5)
        length, end = 0.0, lo
        for a,b in spans:
            length += max(0,b-max(a,end))
            end = max(end,b)
        return length

    seen, pending = {(row,col)}, [(row,col)]
    while pending:
        r,c = pending.pop()
        neighbors = [(r,c-1,False,xs[c],ys[r],ys[r+1]),
                     (r,c+1,False,xs[c+1],ys[r],ys[r+1]),
                     (r-1,c,True,ys[r],xs[c],xs[c+1]),
                     (r+1,c,True,ys[r+1],xs[c],xs[c+1])]
        for rr,cc,h,p,a,b in neighbors:
            if (0 <= rr < height and 0 <= cc < width and (rr,cc) not in seen
                    and stroke(h,p,a,b) == 0):
                seen.add((rr,cc))
                pending.append((rr,cc))
    r0,r1 = min(r for r,c in seen),max(r for r,c in seen)+1
    c0,c1 = min(c for r,c in seen),max(c for r,c in seen)+1
    bounds = pymupdf.Rect(xs[c0],ys[r0],xs[c1],ys[r1])
    if len(seen) != (r1-r0)*(c1-c0) or not bounds.contains(_rect(im)):
        return None
    # 连通区域可绕过一段残留内边线后填满整个矩形；格数相等不代表内部全空。
    if (any(stroke(False,xs[c],ys[r0],ys[r1]) > 0 for c in range(c0+1,c1))
            or any(stroke(True,ys[r],xs[c0],xs[c1]) > 0 for r in range(r0+1,r1))):
        return None
    if any(cell.row < r1 and cell.row+cell.rowspan > r0
           and cell.col < c1 and cell.col+cell.colspan > c0 for cell in cells):
        return None
    borders = [(False,xs[c0],ys[r0],ys[r1]),(False,xs[c1],ys[r0],ys[r1]),
               (True,ys[r0],xs[c0],xs[c1]),(True,ys[r1],xs[c0],xs[c1])]
    if any(stroke(h,p,a,b) < b-a-2.4 for h,p,a,b in borders):
        return None
    return Cell(r0,c0,rowspan=r1-r0,colspan=c1-c0,right=xs[c1])


def _insert_image_line(owner, char):
    # 同一视觉行的并排图按 x 排。1pt 的顶部误差不应改变左右次序或强制换行。
    for line in owner.lines:
        overlap = min(line.y1,char.y1)-max(line.y0,char.y0)
        if (all(c.image for c in line.chars)
                and overlap > 0.5*min(line.y1-line.y0,char.y1-char.y0)
                and all(char.x1 <= c.x0 or char.x0 >= c.x1 for c in line.chars)):
            line.chars.append(char)
            line.chars.sort(key=lambda c:c.x0)
            line.x0,line.x1 = min(line.x0,char.x0),max(line.x1,char.x1)
            line.y0,line.y1 = min(line.y0,char.y0),max(line.y1,char.y1)
            break
    else:
        owner.lines.append(Line([char],char.x0,char.y0,char.x1,char.y1,char.y1,10))
    owner.lines.sort(key=lambda line:(line.y0,line.x0))


def _cell_image(raw, tables, im, url: str, alt: str, quote: str = "") -> bool:
    """已完成版面识别后把图放回所属格；无法确定所属格时仍作为普通图片保留。"""
    rect = _rect(im)
    for table in tables:
        outer = pymupdf.Rect(table.x0, table.y0-table.header_h, table.x1, table.y1)
        if not outer.contains(rect):
            continue
        header = im.y1 <= table.y0 and table.header_h > 0
        cells = table.header_cells if header else table.cells
        ys = [table.y0-table.header_h, table.y0] if header else table.rows
        owner = None
        for cell in cells:
            row = 0 if header else cell.row
            bottom = 1 if header else min(row+cell.rowspan, len(ys)-1)
            bounds = pymupdf.Rect(table.cols[cell.col], ys[row],
                                  table.cols[min(cell.col+cell.colspan,len(table.cols)-1)], ys[bottom])
            if bounds.contains(rect):
                owner = cell
                break
        if owner is None:
            owner = _empty_cell(raw,table,cells,ys,im)
            if owner is None:
                continue
            cells.append(owner)
        char = Char(alt, im.x0, im.y0, im.x1, im.y1, im.y1, 10, "image",
                    image=url, image_text=quote)
        _insert_image_line(owner,char)
        return True
    return False


def export_images(doc, raws, tables, asset_dir: Path | None, rel: str,
                  screenshot_ocr: bool = False) -> dict[int, list[Blk]]:
    out: dict[int, list[Blk]] = {}
    if asset_dir is None:
        return out
    seen = Counter(i.digest for raw in raws for i in {i.digest: i for i in raw.imgs}.values())
    positions = Counter(key for raw in raws for key in {_position(i) for i in raw.imgs})
    names = {}
    ocr_engine = None
    ocr_loaded = False
    serial = 0
    for raw, tabs in zip(raws, tables):
        images = []
        for im in raw.imgs:
            rect = _rect(im)
            area = rect.get_area()
            if min(rect.width, rect.height) < 24:
                continue
            if (im.digest and seen[im.digest] >= 2
                    and im.x0 <= 0.02*raw.width and im.x1 >= 0.98*raw.width
                    and im.y0 <= 0.02*raw.height and im.y1 >= 0.98*raw.height
                    and any(im.x0 <= c.cx <= im.x1 and im.y0 <= c.cy <= im.y1
                            for c in raw.chars if not c.c.isspace())):
                continue
            if im.digest and _margin(raw, im) and positions[_position(im)] >= 3:
                continue
            images.append(im)
        for group in _groups(images):
            box = _rect(group[0])
            for im in group[1:]:
                box |= _rect(im)
            im = group[0] if len(group) == 1 else Img(*box, 0)
            original = _original(doc, im) if len(group) == 1 else None
            # 页面裁图含本页叠放内容，不能按嵌入资源摘要跨页复用。
            key = ("source", im.xref) if original else ("page", raw.pno, tuple(box))
            if key not in names:
                serial += 1
                if original:
                    data, ext = original
                else:
                    scale = _render_scale(group,box)
                    data = doc[raw.pno - 1].get_pixmap(matrix=pymupdf.Matrix(scale,scale),clip=box).tobytes("png")
                    ext = "png"
                asset_dir.mkdir(parents=True, exist_ok=True)
                name = f"p{raw.pno:03d}-{serial:03d}.{ext}"
                (asset_dir / name).write_bytes(data)
                names[key] = name
            alt, quote = _caption(raw, im), ""
            if screenshot_ocr and not raw.scan:
                from . import shots
                if not ocr_loaded:
                    ocr_engine = shots.engine()
                    ocr_loaded = True
                if ocr_engine is not None:
                    recognized, quote = shots.read(ocr_engine, doc, raw, im, plain_quote=True)
                    alt = recognized or alt
            b = Blk("image", raw.pno, box.y0, box.y1, box.x0)
            b.x1 = box.x1
            url = asset_url(rel, names[key])
            if _cell_image(raw, tabs, im, url, alt, quote):
                continue
            b.md = f"![{escape_md(alt)}]({url})"
            if quote:
                b.md += "\n\n> " + "\\\n> ".join(escape_md(line) for line in quote.splitlines())
            out.setdefault(raw.pno, []).append(b)
    return out
