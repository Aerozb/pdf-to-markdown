"""提速改写的等价回归：二分 / 缓存版和逐条比较的写法在合成数据上逐项一致。

参照实现照抄改写前的逐条比较写法，只用来对拍；数据全部现场随机生成（固定种子），
专门造出端点重合、位置相同、贴着页边、单精度表示不了的坐标这类边界。
"""
from __future__ import annotations

import importlib.util
import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pdf2md import extract, layout, ocr  # noqa: E402
from pdf2md.extract import PageRaw  # noqa: E402
from pdf2md.model import Char, Seg  # noqa: E402

HAS_CV = importlib.util.find_spec("cv2") is not None and importlib.util.find_spec("numpy") is not None


def _touch_score(s, hs, vs, tol=1.2):
    lo, hi = s.a0, s.a1
    n = 0
    for o in hs if s.horiz else vs:
        if o is not s and (abs(o.a0 - lo) <= tol or abs(o.a1 - hi) <= tol
                           or abs(o.a0 - hi) <= tol or abs(o.a1 - lo) <= tol):
            n += 1
    for o in vs if s.horiz else hs:
        if lo - tol <= o.pos <= hi + tol:
            n += 1
    return n


def _merge_twins(vals, vs, near=6.0):
    out = list(vals)
    for p in list(vals):
        if p not in out:
            continue
        span_p = max((s.a1 - s.a0 for s in vs if abs(s.pos - p) <= 0.3), default=0.0)
        for q in sorted(out):
            if not 0.5 < q - p <= near:
                continue
            span_q = max((s.a1 - s.a0 for s in vs if abs(s.pos - q) <= 0.3), default=0.0)
            if span_q <= 0:
                continue
            if not any(abs(a.pos - p) <= 0.3 and abs(b.pos - q) <= 0.3
                       and a.a0 <= b.a1 + 3 and b.a0 <= a.a1 + 3 for a in vs for b in vs):
                continue
            if span_p < span_q * 0.9:
                out.remove(p)
            else:
                out.remove(q)
            break
    return out


def _rows_of(chars, gap=4.0):
    rows = []
    for ch in sorted(chars, key=lambda c: c.cy):
        for row in rows:
            if abs(ch.cy - row[0].cy) < gap:
                row.append(ch)
                break
        else:
            rows.append([ch])
    return [sorted(row, key=lambda c: c.x0) for row in rows]


def _prune(soft, long_half=100.0):
    segs = [s for (s, _, _) in soft]
    eps = 1.2
    hs = [s for s in segs if s.horiz]
    vs = [s for s in segs if not s.horiz]
    keep = []
    for s, filled, _ in soft:
        if s.a1 - s.a0 > long_half:
            keep.append(s)
            continue
        peer = vs if s.horiz else hs
        same = hs if s.horiz else vs
        joined = any(o is not s and (abs(o.a0 - s.a0) <= eps or abs(o.a0 - s.a1) <= eps
                                     or abs(o.a1 - s.a0) <= eps or abs(o.a1 - s.a1) <= eps)
                     for o in same)
        crossed = any(o.a0 - eps <= s.pos <= o.a1 + eps and s.a0 - eps <= o.pos <= s.a1 + eps
                      for o in peer)
        if joined or crossed:
            keep.append(s)
        elif not filled and s.a1 - s.a0 > 8:
            keep.append(s)
    return keep


def _segments(rng: random.Random) -> list[Seg]:
    """几张随机网格表（横线整条或分段画、竖线按行分段）+ 列界旁的短双线 + 零散短线。
    坐标舍到 0.05，制造大量完全相同的端点和位置。"""
    q = lambda v: round(v * 20) / 20  # noqa: E731
    segs: list[Seg] = []
    for _ in range(rng.randint(2, 4)):
        x0, y0 = rng.uniform(20, 200), rng.uniform(20, 600)
        xs = [x0]
        for _ in range(rng.randint(2, 6)):
            xs.append(xs[-1] + rng.uniform(25, 90))
        ys = [y0]
        for _ in range(rng.randint(2, 8)):
            ys.append(ys[-1] + rng.uniform(12, 30))
        for y in ys:
            if rng.random() < 0.5:
                segs.append(Seg(True, q(xs[0]), q(xs[-1]), q(y + rng.uniform(-0.2, 0.2))))
            else:
                for a, b in zip(xs, xs[1:]):
                    segs.append(Seg(True, q(a + rng.uniform(-1, 1)), q(b + rng.uniform(-1, 1)), q(y)))
        for x in xs:
            for a, b in zip(ys, ys[1:]):
                if rng.random() < 0.9:
                    segs.append(Seg(False, q(a), q(b), q(x + rng.uniform(-0.1, 0.1))))
        # 栏宽微调留下的双线：贴着某条列界、只管半张表
        x = rng.choice(xs[1:-1])
        mid = ys[len(ys) // 2]
        segs.append(Seg(False, q(ys[0]), q(mid), q(x)))
        segs.append(Seg(False, q(mid), q(ys[-1]), q(x + rng.uniform(1, 3))))
    for _ in range(rng.randint(5, 30)):
        horiz = rng.random() < 0.5
        a = rng.uniform(0, 500)
        segs.append(Seg(horiz, q(a), q(a + rng.uniform(1, 150)), q(rng.uniform(0, 800))))
    rng.shuffle(segs)
    return segs


class SpeedEquivalenceTest(unittest.TestCase):
    def test_touching_matches_pairwise_score(self):
        rng = random.Random(20251105)
        checked = joined = 0
        for _ in range(60):
            segs = _segments(rng)
            hs = [s for s in segs if s.horiz]
            vs = [s for s in segs if not s.horiz]
            f = layout._touching(hs, vs)
            for s in segs:
                self.assertEqual(f(s), _touch_score(s, hs, vs) >= 2, s)
                checked += 1
                joined += f(s)
        self.assertGreater(joined, 0)
        self.assertGreater(checked - joined, 0)

    def test_merge_twins_matches_pairwise(self):
        rng = random.Random(7)
        removed = 0
        for _ in range(60):
            segs = _segments(rng)
            hs = [s for s in segs if s.horiz]
            vs = [s for s in segs if not s.horiz]
            vals = [s.pos for s in vs if layout._long(s) or _touch_score(s, hs, vs) >= 2]
            got = layout._merge_twins(list(vals), vs)
            self.assertEqual(got, _merge_twins(list(vals), vs))
            removed += len(vals) - len(got)
        self.assertGreater(removed, 0)      # 并掉双线的分支确实走到了

    def test_rows_of_matches_linear_scan(self):
        rng = random.Random(3)
        for _ in range(80):
            chars = []
            for _ in range(rng.randint(0, 120)):
                y = round(rng.choice([rng.uniform(0, 400), rng.randint(0, 40) * 9.5]), 2)
                x = rng.uniform(0, 500)
                h = rng.choice([8, 9, 10.5])
                chars.append(Char("字", x, y, x + h, y + h, y + h * 0.85, h, "f"))
            for gap in (None, 2.0, 6.5):
                got = layout._rows_of(list(chars), gap)
                want = _rows_of(list(chars), 4.0 if gap is None else gap)
                self.assertEqual([[id(c) for c in r] for r in got], [[id(c) for c in r] for r in want])

    def test_chars_in_matches_full_scan(self):
        rng = random.Random(11)
        chars = [Char("字", x, y, x + 9, y + rng.choice([0, 9, 12]), y + 8, 9, "f")
                 for x, y in ((rng.uniform(0, 500), round(rng.uniform(0, 700), 1)) for _ in range(400))]
        grid = layout._Grid(PageRaw(1, 600, 800, chars=chars))
        for _ in range(300):
            a, b = sorted(round(rng.uniform(-10, 720), 1) for _ in range(2))
            want = [c for c in chars if a <= c.cy <= b]
            self.assertEqual([id(c) for c in grid._chars_in(a, b)], [id(c) for c in want])
        self.assertEqual(grid._chars_in(5, 1), [])

    def test_clip_matches_rect_intersection(self):
        rng = random.Random(5)
        page = pymupdf.Rect(0, 0, 595.5, 842)
        vals = [0, 595.5, 842, -3, 900]
        fast = 0
        for _ in range(3000):
            # 四分之一点的坐标单精度能精确表示；0.1 的倍数不能，必须走 &
            step = rng.choice([0.25, 0.1])
            pick = lambda hi: rng.choice(vals) if rng.random() < 0.1 else round(  # noqa: E731
                rng.uniform(-20, hi) / step) * step
            r = pymupdf.Rect(pick(620), pick(860), pick(620), pick(860))
            got, want = extract._clip(r, page), r & page
            self.assertEqual((got.x0, got.y0, got.x1, got.y1, got.is_empty, got.width, got.height),
                             (want.x0, want.y0, want.x1, want.y1, want.is_empty, want.width, want.height))
            fast += got is r
        self.assertGreater(fast, 0)

    def test_prune_matches_pairwise(self):
        rng = random.Random(13)
        dropped = 0
        for _ in range(60):
            soft = [(s, rng.random() < 0.5, i) for i, s in enumerate(_segments(rng))]
            for s, _, _ in soft[:5]:      # 同一对象重复出现：只排除自己这一个
                soft.append((s, True, -1))
            # 只靠 1.2pt 容差才接得上的短填充线：竖线停在横线上方 1pt、横线停在竖线左边 1pt
            x, y = rng.uniform(100, 400), rng.uniform(100, 600)
            soft.append((Seg(True, x, x + 5, y), True, -3))
            soft.append((Seg(False, y - 40, y - 1, x + 6), True, -3))
            soft.append((Seg(True, x, x + 5, y + 300), True, -3))     # 什么都接不上：丢掉
            got = extract._prune(soft)
            want = _prune(soft)
            self.assertEqual([id(s) for s in got], [id(s) for s in want])
            dropped += len(soft) - len(got)
        self.assertGreater(dropped, 0)

    def test_image_info_matches_pymupdf_and_decodes_each_xref_once(self):
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 30), False)
        pix.set_rect(pix.irect, (200, 30, 30))
        logo = pix.tobytes("png")
        pix.set_rect(pix.irect, (30, 30, 200))
        other = pix.tobytes("png")
        doc = pymupdf.open()
        xref = 0
        for i in range(3):
            page = doc.new_page(width=300, height=300)
            if xref:
                page.insert_image((20, 20, 80, 65), xref=xref)
            else:
                xref = page.insert_image((20, 20, 80, 65), stream=logo)
            if i == 1:
                page.insert_image((100, 100, 180, 160), stream=other)
            if i == 2:
                # 同一张图复制成另一个 xref：摘要相同，PyMuPDF 取后出现的那个
                dup = doc.get_new_xref()
                doc.update_object(dup, "<<>>")
                doc.xref_copy(xref, dup)
                page.insert_image((100, 100, 160, 145), xref=dup)
        data = doc.tobytes()
        doc.close()
        mine = pymupdf.open(stream=data, filetype="pdf")
        ref = pymupdf.open(stream=data, filetype="pdf")
        memo: dict = {}
        for a, b in zip(mine, ref):
            self.assertEqual(extract._image_info(a, memo), b.get_image_info(xrefs=True, hashes=True))
        self.assertEqual(len(memo), 3)       # 三页共用的图只解码一次
        mine.close()
        ref.close()

    @unittest.skipUnless(HAS_CV, "需要可选 OpenCV/numpy")
    def test_deskew_asks_for_text_boxes_only_without_rules(self):
        import numpy as np
        grid = np.full((600, 800), 255, dtype=np.uint8)
        for y in (100, 200, 300, 400):
            grid[y:y + 2, 100:700] = 0
        for x in (100, 300, 500, 700):
            grid[100:402, x:x + 2] = 0
        boxes = Mock(return_value=None)
        ocr._deskew(grid, boxes)
        boxes.assert_not_called()
        blank = np.full((600, 800), 255, dtype=np.uint8)
        out = ocr._deskew(blank, boxes)
        boxes.assert_called_once_with()
        self.assertIs(out, blank)
        # 直接传现成的文字框（含 None）照旧可用
        self.assertIs(ocr._deskew(blank, None), blank)

    @unittest.skipUnless(HAS_CV, "需要可选 OpenCV/numpy")
    def test_ruled_scan_skips_detection_only_pass(self):
        engine = Mock(return_value=SimpleNamespace(boxes=None, word_results=None))

        def scan(draw):
            src = pymupdf.open()
            page = src.new_page(width=420, height=420)
            draw(page)
            pix = page.get_pixmap(dpi=150)
            doc = pymupdf.open()
            doc.new_page(width=420, height=420).insert_image(page.rect, stream=pix.tobytes("png"))
            src.close()
            return doc

        def ruled(p):
            xs, ys = [40, 150, 270, 380], [130, 170, 210, 250]
            for y in ys:
                p.draw_line((xs[0], y), (xs[-1], y), width=0.6)
            for x in xs:
                p.draw_line((x, ys[0]), (x, ys[-1]), width=0.6)

        for draw, calls in ((ruled, [True]), (lambda p: None, [False, True])):
            engine.reset_mock()
            with scan(draw) as doc, patch.object(ocr, "_load", return_value=engine):
                raw = extract.extract_page(doc[0], 1)
                self.assertFalse(ocr.ocr_page(doc[0], raw))
            self.assertEqual([c.kwargs["use_rec"] for c in engine.call_args_list], calls)


if __name__ == "__main__":
    unittest.main()
