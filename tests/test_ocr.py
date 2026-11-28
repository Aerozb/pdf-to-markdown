"""扫描页回归：合成图像、可选依赖、识别失败和表格边界，不依赖真实文档。"""
from __future__ import annotations

import contextlib
import importlib.util
import io
from pathlib import Path
import re
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pdf2md import convert
from pdf2md import ocr
from pdf2md.extract import PageRaw, extract_page
from pdf2md.layout import _Grid
from pdf2md.model import Char, Img, Seg
from pdf2md.text import is_cjk

HAS_CV = importlib.util.find_spec("cv2") is not None and importlib.util.find_spec("numpy") is not None
HAS_OCR = HAS_CV and importlib.util.find_spec("rapidocr") is not None


def _scan_line(text: str, size: float, narrow: float = 1.0, above: float = 1.0, below: float = 0.2):
    """把一行字按 OCR 的分辨率渲染成灰度图，仿 RapidOCR 给出文字框和逐字框。

    文字框从基线往上 above、往下 below 个字号（实测汉字行的框高约是字号的 1.0~1.4 倍）；
    逐字框按 narrow 收窄到字身中间，RapidOCR 的逐字框是按识别时序估的，常比字窄。
    """
    import numpy as np

    k = ocr.DPI / 72
    src = pymupdf.open()
    page = src.new_page(width=300, height=80)
    page.insert_text((20, 50), text, fontname="china-s", fontsize=size)
    pix = page.get_pixmap(dpi=ocr.DPI, colorspace="gray", alpha=False)
    gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w).copy()
    words = []
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                for ch in span["chars"]:
                    x0, _, x1, _ = ch["bbox"]
                    cx, half = (x0 + x1) / 2 * k, (x1 - x0) / 2 * k * narrow
                    words.append((ch["c"], 0.9, [[cx - half, 0], [cx + half, 0],
                                                 [cx + half, 0], [cx - half, 0]]))
    src.close()
    y0, y1 = (50 - above * size) * k, (50 + below * size) * k
    box = [[words[0][2][0][0] - 5, y0], [words[-1][2][1][0] + 5, y0],
           [words[-1][2][1][0] + 5, y1], [words[0][2][0][0] - 5, y1]]
    return gray, box, words


class OcrTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="pdf2md-ocr-"))

    def tearDown(self):
        shutil.rmtree(self.dir)

    def scan(self, draw=None, width=420, height=420):
        source = pymupdf.open()
        page = source.new_page(width=width, height=height)
        if draw:
            draw(page)
        pix = page.get_pixmap(dpi=150)
        doc = pymupdf.open()
        doc.new_page(width=width, height=height).insert_image(page.rect, stream=pix.tobytes("png"))
        source.close()
        return doc

    def test_scan_detection_preserves_text_pages(self):
        raw = PageRaw(1, 420, 420, imgs=[Img(0, 0, 420, 420, 1)])
        self.assertTrue(ocr.needs_ocr(raw))
        raw.chars = [Char("标题", 20, 20, 50, 40, 36, 12, "helv")]
        self.assertFalse(ocr.needs_ocr(raw))
        self.assertFalse(ocr.needs_ocr(PageRaw(1, 420, 420)))
        self.assertFalse(ocr.needs_ocr(PageRaw(1, 420, 420, imgs=[Img(20, 20, 60, 60, 1)])))

    def test_missing_dependency_warns_once_and_keeps_image(self):
        with self.scan() as doc:
            raw = extract_page(doc[0], 1)
            images = list(raw.imgs)
            stderr = io.StringIO()
            with patch.object(ocr, "_engine", None), patch.object(ocr, "_warned", False), \
                    patch.dict(sys.modules, {"rapidocr": None}), contextlib.redirect_stderr(stderr):
                self.assertFalse(ocr.ocr_page(doc[0], raw))
                self.assertFalse(ocr.ocr_page(doc[0], raw))
            self.assertEqual(stderr.getvalue().count("提示："), 1)
            self.assertEqual(raw.imgs, images)
            self.assertFalse(raw.scan)

    def test_disabled_ocr_exports_original_image(self):
        with self.scan(lambda p: p.draw_circle((200, 200), 70)) as doc:
            path = self.dir / "scan.pdf"
            doc.save(path)
        with patch("pdf2md.convert.ocr_page") as recognize:
            md = convert(path, self.dir / "assets", "assets", ocr=False)
        recognize.assert_not_called()
        self.assertIn("![](assets/", md)
        self.assertEqual(len(list((self.dir / "assets").glob("*.png"))), 1)

    @unittest.skipUnless(HAS_CV, "需要可选 OpenCV/numpy")
    def test_empty_ocr_keeps_image_and_original_elements(self):
        engine = Mock(return_value=SimpleNamespace(boxes=None, word_results=None))
        with self.scan() as doc:
            raw = extract_page(doc[0], 1)
            images = list(raw.imgs)
            with patch.object(ocr, "_load", return_value=engine):
                self.assertFalse(ocr.ocr_page(doc[0], raw))
            self.assertEqual(raw.imgs, images)
            self.assertEqual(raw.chars, [])
            self.assertFalse(raw.scan)
            self.assertTrue(engine.call_args.kwargs["use_rec"])
            self.assertFalse(engine.call_args.kwargs["use_cls"])

    @unittest.skipUnless(HAS_CV, "需要可选 OpenCV/numpy")
    def test_failed_engine_preserves_original_scan(self):
        engine = Mock(side_effect=RuntimeError("inference unavailable"))
        with self.scan() as doc:
            raw = extract_page(doc[0], 1)
            images = list(raw.imgs)
            with patch.object(ocr, "_load", return_value=engine), contextlib.redirect_stderr(io.StringIO()):
                self.assertFalse(ocr.ocr_page(doc[0], raw, figures=True))
            self.assertEqual(raw.imgs, images)
            self.assertEqual(raw.chars, [])
            self.assertFalse(raw.scan)

    @unittest.skipUnless(HAS_CV, "需要可选 OpenCV/numpy")
    def test_scan_figure_ignores_text_backdrops_and_watermark(self):
        import cv2
        import numpy as np
        rgb = np.full((900, 900, 3), 255, dtype=np.uint8)
        # 带标签的两块彩色图形；下方灰底代码、旁边浅灰斜线不应成为插图。
        cv2.rectangle(rgb, (100, 100), (240, 240), (30, 100, 210), -1)
        cv2.rectangle(rgb, (260, 100), (400, 240), (30, 160, 80), -1)
        cv2.line(rgb, (240, 170), (260, 170), (0, 0, 0), 4)
        cv2.rectangle(rgb, (100, 400), (450, 580), (235, 235, 235), -1)
        cv2.line(rgb, (600, 600), (830, 350), (212, 212, 212), 18)
        boxes = [[[110, y], [440, y], [440, y + 24], [110, y + 24]] for y in (410, 445, 480, 515, 550)]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        found = ocr._figure_boxes(rgb, gray, np.zeros(gray.shape, np.uint8), boxes, 72 / ocr.DPI)
        self.assertEqual(len(found), 1, found)
        self.assertLess(found[0][0], 110)
        self.assertGreater(found[0][2], 390)
        self.assertLess(found[0][3], 300)

    @unittest.skipUnless(HAS_OCR, "需要可选 RapidOCR/OpenCV")
    def test_real_ocr_scan_figure_exports_color_and_alt(self):
        def draw(p):
            p.insert_text((40, 45), "扫描插图示例", fontname="china-s", fontsize=16)
            p.insert_text((40, 75), "这里是正文，图中标签仅供理解流程。", fontname="china-s", fontsize=11)
            p.draw_rect((60, 110, 170, 200), fill=(0.2, 0.6, 0.9), color=None)
            p.draw_rect((220, 110, 330, 200), fill=(0.3, 0.7, 0.4), color=None)
            p.draw_line((170, 155), (220, 155), width=3)
            p.insert_text((85, 160), "SOURCE", fontsize=12)
            p.insert_text((245, 160), "TARGET", fontsize=12)
            p.insert_text((40, 245), "图后的普通段落应保留。", fontname="china-s", fontsize=11)
        with self.scan(draw) as doc:
            raw = extract_page(doc[0], 1)
            self.assertTrue(ocr.ocr_page(doc[0], raw, figures=True))
            self.assertEqual(len(raw.scan_figs), 1)
            x0, y0, x1, y1, alt, png = raw.scan_figs[0]
            self.assertIn("SOURCE", alt)
            self.assertIn("TARGET", alt)
            self.assertNotIn("SOURCE", "".join(c.c for c in raw.chars))
            self.assertIn("普通段落", "".join(c.c for c in raw.chars))
            self.assertLess(x0, 62)
            self.assertLess(y0, 112)
            self.assertGreater(x1, 328)
            self.assertGreater(y1, 198)
            self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
            # 不导出图片时保留图中文字，避免 no-images 悄悄丢内容。
            raw = extract_page(doc[0], 1)
            self.assertTrue(ocr.ocr_page(doc[0], raw))
            self.assertIn("SOURCE", "".join(c.c for c in raw.chars))

    @unittest.skipUnless(HAS_CV, "需要可选 OpenCV/numpy")
    def test_faint_broken_grid_preserves_merged_cells(self):
        import cv2
        import numpy as np
        # 中间列线只缺一整行，另外加入扫描噪点造成的两像素断口。
        gray = np.full((1000, 1200), 255, dtype=np.uint8)
        xs, ys = [100, 400, 700, 1100], [200, 300, 400, 500]
        for y in ys:
            cv2.line(gray, (xs[0], y), (xs[-1], y), 244, 1)
            gray[y, 800:802] = 255
        for x in xs:
            for y0, y1 in zip(ys, ys[1:]):
                if x == 400 and y0 == 300:
                    continue
                cv2.line(gray, (x, y0), (x, y1), 244, 1)
        # 正文笔画应完整保留，避免先闭运算把逐字笔画连成长横线。
        cv2.putText(gray, "Sample text: abcdef 123", (100, 650), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
        segs, mask = ocr._lines(gray, 72 / ocr.DPI)
        raw = PageRaw(1, 1200 * 72 / ocr.DPI, 1000 * 72 / ocr.DPI, segs=segs)
        raw.chars = [Char(str(r) + str(c), (x + 20) * .36, (y + 20) * .36,
                          (x + 40) * .36, (y + 40) * .36, (y + 40) * .36, 8, "ocr")
                     for r, y in enumerate(ys[:-1]) for c, x in enumerate(xs[:-1])]
        tables = _Grid(raw).build()
        self.assertEqual(len(tables), 1)
        self.assertEqual((len(tables[0].cols), len(tables[0].rows)), (4, 4))
        self.assertTrue(any(c.colspan == 2 for c in tables[0].cells))
        self.assertFalse(mask[600:680].any())

    @unittest.skipUnless(HAS_CV, "需要可选 OpenCV/numpy")
    def test_skewed_grid_is_rectified_even_without_long_text(self):
        import cv2
        import numpy as np
        gray = np.full((1000, 1200), 255, dtype=np.uint8)
        for y in [200, 300, 400, 500]:
            cv2.line(gray, (100, y), (1100, y), 224, 2)
        for x in [100, 400, 700, 1100]:
            cv2.line(gray, (x, 200), (x, 500), 224, 2)
        for angle in [-1.2, 0.8]:
            with self.subTest(angle=angle):
                rotated = cv2.warpAffine(gray, cv2.getRotationMatrix2D((600, 500), angle, 1),
                                         (1200, 1000), borderValue=255)
                rectified = ocr._deskew(rotated, None)
                segs, _ = ocr._lines(rectified, 72 / ocr.DPI)
                raw = PageRaw(1, 432, 360, segs=segs)
                raw.chars = [Char(str(r) + str(c), x, y, x + 8, y + 8, y + 8, 8, "ocr")
                             for r, y in enumerate([80, 116, 152])
                             for c, x in enumerate([45, 152, 260])]
                tables = _Grid(raw).build()
                self.assertEqual([(len(t.cols), len(t.rows)) for t in tables], [(4, 4)])

    @unittest.skipUnless(HAS_OCR, "需要可选 RapidOCR/OpenCV")
    def test_real_ocr_scanned_heading_body_and_table(self):
        def draw(p):
            p.insert_text((40, 55), "扫描识别测试", fontname="china-s", fontsize=20)
            p.insert_text((40, 95), "这是一段普通正文。", fontname="china-s", fontsize=12)
            xs, ys = [40, 150, 270, 380], [130, 170, 210, 250]
            for y in ys:
                p.draw_line((xs[0], y), (xs[-1], y), width=0.6)
            for x in xs:
                p.draw_line((x, ys[0]), (x, ys[-1]), width=0.6)
            for r, row in enumerate([["名称", "类型", "说明"], ["用户", "文本", "客户姓名"],
                                     ["金额", "数字", "订单金额"]]):
                for c, value in enumerate(row):
                    p.insert_text((xs[c] + 10, ys[r] + 25), value, fontname="china-s", fontsize=12)
        with self.scan(draw) as doc:
            path = self.dir / "scan.pdf"
            doc.save(path)
        md = convert(path)
        self.assertIn("扫描识别测试", md)
        self.assertIn("普通正文", md)
        self.assertRegex(md, r"\| 名称\s+\| 类型\s+\| 说明\s+\|")
        self.assertRegex(md, r"\| 金额\s+\| 数字\s+\| 订单金额\s+\|")

    @unittest.skipUnless(HAS_CV, "需要可选 OpenCV/numpy")
    def test_ink_size_ignores_narrow_char_boxes_and_stray_strokes(self):
        k = 72 / ocr.DPI
        # 编号后面只有两个汉字：逐字框窄到字身的四成，以前按字宽校验被拒，退回字宽估小了三成
        gray, box, words = _scan_line("1.1.1请求", 14.5, narrow=0.4)
        self.assertAlmostEqual(ocr._ink_size(gray, box, words, k), 14.5, delta=1.2)
        # 折行标题的第二行只有一个汉字，也按墨迹量
        gray, box, words = _scan_line("中/ABC", 14.5, narrow=0.4)
        self.assertAlmostEqual(ocr._ink_size(gray, box, words, k), 14.5, delta=1.2)
        # 框顶混进上一行的笔画，隔着空白，不算进字高
        gray, box, words = _scan_line("报文格式", 12, above=1.4, below=0.3)
        clean = ocr._ink_size(gray, box, words, k)
        top = int(box[0][1])
        gray[top:top + 2, int(box[0][0]):int(box[1][0])] = 0
        self.assertAlmostEqual(ocr._ink_size(gray, box, words, k), clean, delta=0.2)
        # 扁字量不出字高，交给字宽 / 框高估
        gray, box, words = _scan_line("一", 12)
        self.assertIsNone(ocr._ink_size(gray, box, words, k))

    def test_snap_sizes_keeps_one_level_per_heading_size(self):
        def line(size, n, ratio, numbered=False):
            out = [Char("字", 10 * i, 0, 10 * i + 9, 9, 8, size, ocr._FONT) for i in range(n)]
            for c in out:
                ocr._stroke[id(c)] = ratio
                if numbered:
                    ocr._numbered.add(id(c))
            return out

        self.addCleanup(ocr._stroke.clear)
        self.addCleanup(ocr._numbered.clear)
        body = line(10.0, 200, 0.07)
        strong = line(10.5, 30, 0.09)            # 加粗的说明，比正文量大了一点
        h4 = [line(12.0, 6, 0.09), line(12.5, 6, 0.09), line(12.5, 6, 0.09)]   # 同一级小标题
        h3 = [line(14.5, 8, 0.08, True), line(15.5, 8, 0.08, True), line(15.5, 8, 0.08, True)]
        ocr.snap_sizes([PageRaw(1, 400, 400, chars=body + strong + sum(h4 + h3, []), scan=True)])
        self.assertEqual({c.size for c in body}, {10.0})
        self.assertTrue(all(c.bold for c in strong))
        sizes4 = {c.size for ln in h4 for c in ln}
        sizes3 = {c.size for ln in h3 for c in ln}
        self.assertEqual(len(sizes4), 1)
        self.assertEqual(len(sizes3), 1)
        self.assertNotEqual(sizes4, {c.size for c in strong})
        self.assertNotEqual(sizes4, sizes3)

    def test_scan_code_does_not_shrink_body_size(self):
        # 代码节选很长而且字号小，不能把整段中文正文相对代码的字号误判成标题。
        body = [Char("文", i * 10, 20, i * 10 + 9, 30, 28, 9.5, "ocr") for i in range(100)]
        jitter = [Char("文", i * 10, 40, i * 10 + 9, 50, 48, 10, "ocr") for i in range(25)]
        code = [Char("a", i * 5, 60, i * 5 + 5, 68, 66, 8, "ocr", mono=True) for i in range(500)]
        ocr.snap_sizes([PageRaw(1, 600, 800, chars=body + jitter + code, scan=True)])
        self.assertEqual({c.size for c in body + jitter}, {9.5})
        self.assertEqual({c.size for c in code}, {8})

    def test_all_code_scan_clears_document_style_state(self):
        code = Char('a', 0, 0, 5, 8, 6, 8, 'ocr', mono=True)
        ocr._stroke[id(code)] = .12
        ocr._numbered.add(id(code))
        self.addCleanup(ocr._stroke.clear)
        self.addCleanup(ocr._numbered.clear)
        ocr.snap_sizes([PageRaw(1, 100, 100, chars=[code], scan=True)])
        self.assertEqual(ocr._stroke, {})
        self.assertEqual(ocr._numbered, set())

    @unittest.skipUnless(HAS_CV, "需要可选 OpenCV/numpy")
    def test_retry_missing_header_uses_global_coordinates_and_deduplicates(self):
        import numpy as np
        xs, ys = [20, 100, 180, 260, 340], [40, 70, 100]
        segs = [Seg(True, xs[0], xs[-1], y, .5) for y in ys]
        segs += [Seg(False, ys[0], ys[-1], x, .5) for x in xs]
        chars = []
        for col, text in enumerate(['名称', '', '说明', '备注']):
            for j, c in enumerate(text):
                chars.append(Char(c, xs[col] + 8 + j * 9, 48, xs[col] + 17 + j * 9,
                                  58, 56, 9, 'ocr'))
        for col in range(4):
            chars.append(Char('a', xs[col] + 8, 80, xs[col] + 16, 90, 88, 9, 'ocr'))
        raw = PageRaw(1, 360, 140, chars=chars, segs=segs, scan=True)
        clean = np.full((140, 360), 255, np.uint8)
        clean[49:58, 120:148] = 0  # 原检测漏掉了这格，但图像里仍有真实深色墨迹
        # 全页检测把缺字格并进了斜水印大框；过滤水印后，该格仍为空。
        watermark = np.array([[100, 20], [160, 80], [145, 95], [85, 35]], dtype=float)
        dropped, _, _ = ocr._read_results(clean, [watermark], [[('商', .99, watermark)]], 1.0, [])
        self.assertEqual(dropped, [])
        # 重检裁图含 2pt 留白；两个相同的检测框只能补一次。
        box = np.array([[102, 10], [134, 10], [134, 22], [102, 22]], dtype=float)
        words = [('类', .99, [[102, 10], [118, 10], [118, 22], [102, 22]]),
                 ('型', .99, [[118, 10], [134, 10], [134, 22], [118, 22]])]
        engine = Mock(return_value=SimpleNamespace(boxes=np.array([box, box]),
                       word_results=[words, words], scores=[.99, .99]))
        extra, _ = ocr._recover_headers(engine, clean, 1.0, segs, chars, raw)
        self.assertEqual(''.join(c.c for c in extra), '类型')
        self.assertAlmostEqual(extra[0].x0, 120)
        self.assertTrue(all(40 < c.cy < 70 for c in extra))
        self.assertEqual(engine.call_count, 1)
        self.assertTrue(engine.call_args.kwargs['use_det'])
        self.assertFalse(engine.call_args.kwargs['use_cls'])
        # OCR 像素与页面点数不一致时，检测框和逐字框都必须还原，不能只平移整行框。
        scaled_words = [(w[0], w[1], np.asarray(w[2]) * 2) for w in words]
        engine.return_value = SimpleNamespace(boxes=np.array([box * 2]), word_results=[scaled_words])
        scaled_clean = np.repeat(np.repeat(clean, 2, axis=0), 2, axis=1)
        scaled, _ = ocr._recover_headers(engine, scaled_clean, .5, segs, chars, raw)
        self.assertEqual(''.join(c.c for c in scaled), '类型')
        self.assertAlmostEqual(scaled[0].x0, 120)
        self.assertAlmostEqual(scaled[-1].x1, 152)
        self.assertTrue(all(40 < c.cy < 70 for c in scaled))
        # 去线后的整带检测可能把缺字与右侧已有格一起圈住；整框中心不在空格里，
        # 也应仅保留空格里的逐字框，且不让右侧较高的字框改变补字字号。
        merged_box = np.array([[102, 10], [290, 10], [290, 30], [102, 30]], dtype=float)
        merged_words = words + [('说', .99, [[190, 10], [198, 10], [198, 30], [190, 30]]),
                                ('备', .99, [[280, 10], [290, 10], [290, 30], [280, 30]])]
        engine.return_value = SimpleNamespace(boxes=np.array([merged_box, merged_box]),
                                              word_results=[merged_words, merged_words])
        merged, _ = ocr._recover_headers(engine, clean, 1.0, segs, chars, raw)
        self.assertEqual(''.join(c.c for c in merged), '类型')
        self.assertEqual([(c.x0, c.x1, c.size) for c in merged],
                         [(c.x0, c.x1, c.size) for c in extra])
        # 同一框覆盖两个不相邻的缺格时，各格独立收字；同名表头也不能按内容去重。
        two_gaps = [c for c in chars if c.cy > 70 or c.cx < 260]
        two_gap_image = clean.copy()
        two_gap_image[49:58, 280:308] = 0
        two_gap_words = words + [(w[0], w[1], np.asarray(w[2]) + (160, 0)) for w in words]
        engine.return_value = SimpleNamespace(boxes=np.array([merged_box, merged_box]),
                                              word_results=[two_gap_words, two_gap_words])
        separated, _ = ocr._recover_headers(engine, two_gap_image, 1.0, segs, two_gaps, raw)
        self.assertEqual(''.join(c.c for c in separated), '类型类型')
        self.assertEqual([(c.x0, c.x1) for c in separated],
                         [(c.x0 + dx, c.x1 + dx) for dx in (0, 160) for c in extra])
        # 空格已经有字、或图上本来就是空白时，不再调用 OCR。
        for complete, image in ((chars + extra, clean), (chars, np.full_like(clean, 255))):
            engine.reset_mock()
            self.assertEqual(ocr._recover_headers(engine, image, 1.0, segs, complete, raw), ([], []))
            engine.assert_not_called()
        # 低置信度、斜水印、落在已识别格内的结果都不能回填，空结果也保留原文字。
        slanted = np.array([[102, 10], [134, 40], [124, 52], [92, 22]], dtype=float)
        for result in (None, SimpleNamespace(boxes=None, word_results=None),
                       SimpleNamespace(boxes=[box], word_results=[[(w[0], .6, w[2]) for w in words]]),
                       SimpleNamespace(boxes=[slanted], word_results=[words]),
                       SimpleNamespace(boxes=[box - (80, 0)],
                                       word_results=[[(w[0], w[1], np.asarray(w[2]) - (80, 0)) for w in words]])):
            engine.return_value = result
            self.assertEqual(ocr._recover_headers(engine, clean, 1.0, segs, chars, raw), ([], []))
        engine.side_effect = TimeoutError('local inference unavailable')
        with patch.object(ocr, '_failure_warned', True):
            self.assertEqual(ocr._recover_headers(engine, clean, 1.0, segs, chars, raw), ([], []))

    @unittest.skipUnless(HAS_OCR, "需要可选 RapidOCR/OpenCV")
    def test_real_ocr_heading_levels_follow_ink_size(self):
        def bold(p, y, text, size):
            # 内置中文字体没有粗体，用描边加粗
            p.insert_text((40, y), text, fontname="china-s", fontsize=size, render_mode=2,
                          color=(0, 0, 0), fill=(0, 0, 0), border_width=0.04)

        def plain(p, y, text):
            p.insert_text((40, y), text, fontname="china-s", fontsize=10)

        def draw(p):
            bold(p, 50, "示例接口说明文档", 24)
            bold(p, 90, "1.1概述", 18)
            plain(p, 116, "这是一段普通的正文内容，用来确定正文的字号和笔画粗细。")
            plain(p, 132, "第二行正文，同样是常规字重，写在同一段里。")
            bold(p, 162, "1.1.1请求", 15)
            plain(p, 186, "请求参数按下表填写，没有的字段可以不传。")
            bold(p, 214, "参数说明", 12.5)
            bold(p, 236, "格式：文本", 10)
            plain(p, 254, "11.MM 月份，01至12")
            bold(p, 286, "1.1.2查询接口的返回字段说明以及处理方式：自助", 15)
            bold(p, 306, "办/ABC/DEF", 15)
            plain(p, 332, "接口返回后按状态码判断处理结果，失败时重试。")
            bold(p, 364, "1.2示例", 18)
            bold(p, 392, "返回说明", 12.5)
            plain(p, 416, "返回内容与请求一一对应，字段含义见上文。")

        with self.scan(draw, 480, 460) as doc:
            path = self.dir / "scan.pdf"
            doc.save(path)
        md = convert(path)
        heads = re.findall(r"(?m)^(#+) (.*)$", md)
        self.assertEqual([len(h) for h, _ in heads], [1, 2, 3, 4, 3, 2, 4], md)
        # 折行的标题接回一行；加粗的正文、普通的编号列表不当标题
        self.assertRegex(heads[4][1], r"自助办/ABC/ ?DEF$")
        self.assertIn("格式", md)
        self.assertNotRegex(md, r"(?m)^#+ .*格式")
        self.assertRegex(md, r"(?m)^11\. MM ?月份")


    @unittest.skipUnless(HAS_CV, "需要可选 OpenCV/numpy")
    def test_thick_watermark_stroke_keeps_faint_grid(self):
        import numpy as np
        # 细浅框线 3×3 表格上压一笔 8pt 粗的半透明斜笔画（大号水印的一笔），斜穿两条内竖线
        # 和两条内横线：笔画和竖线连成一块时不能被当成粗笔画整条丢掉
        xs, ys = [40, 150, 260, 380], [100, 160, 220, 280]
        doc = pymupdf.open()
        page = doc.new_page(width=420, height=420)
        for y in ys:
            page.draw_line((xs[0], y), (xs[-1], y), color=(0.85,) * 3, width=0.6)
        for x in xs:
            page.draw_line((x, ys[0]), (x, ys[-1]), color=(0.85,) * 3, width=0.6)
        page.draw_line((70, 330), (330, 70), color=(0, 0, 0), width=8, stroke_opacity=0.17)
        pix = page.get_pixmap(dpi=ocr.DPI, colorspace="gray", alpha=False)
        gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w).copy()
        doc.close()
        segs, _ = ocr._lines(gray, 72 / ocr.DPI)
        raw = PageRaw(1, 420, 420, segs=segs)
        raw.chars = [Char(str(r) + str(c), x + 10, y + 20, x + 30, y + 32, y + 30, 10, "ocr")
                     for r, y in enumerate(ys[:-1]) for c, x in enumerate(xs[:-1])]
        raw.segs = segs + ocr._occluded(segs, raw.chars)
        tables = _Grid(raw).build()
        self.assertEqual([(len(t.cols), len(t.rows)) for t in tables], [(4, 4)])
        self.assertEqual(len(tables[0].cells), 9)
        self.assertTrue(all(c.rowspan == c.colspan == 1 for c in tables[0].cells))


    def test_occluded_rule_not_added_through_merged_sentence(self):
        # 中间列界 x=150 在第 3 行断开。一句话连着写过列界、两个逐字框的分界离列界不到
        # 1pt 时是合并格，不补；左右两格的字隔着内边距时是被水印盖住的竖线，要补
        ys = [100, 160, 220, 280, 340]
        segs = [Seg(True, 40, 260, y, 0.5) for y in ys]
        segs += [Seg(False, ys[0], ys[-1], x, 0.5) for x in (40, 260)]
        segs += [Seg(False, a, b, 150, 0.5) for a, b in zip(ys, ys[1:]) if a != 220]

        def row(spans):
            return [Char("字", x0, 236, x1, 248, 246, 10, "ocr") for x0, x1 in spans]

        merged = row([(120, 130), (130, 140.9), (140.9, 150.9), (150.9, 160)])
        self.assertEqual(ocr._occluded(segs, merged), [])
        split = row([(120, 130), (130, 140), (156, 166)])
        self.assertEqual([(s.pos, s.a0, s.a1) for s in ocr._occluded(segs, split)], [(150, 220, 280)])


    def test_mono_lines_found_by_glyph_pitch(self):
        """不靠字体名：字心等距、字距又和正文里的西文不同的连续几行才是代码；排回整格后
        OCR 丢掉的空格、缩进按格数补回。"""
        def line(text, x, y, pitch=4.8, prop=False):
            # 像 OCR 一样只给可见字、不给空格；空格照样占位置
            chars, marks, pos = [], [], x
            for g in text:
                w = 10 if is_cjk(g) else (10 * ocr._width(g) if prop else pitch)
                if g.strip():
                    c = Char(g, pos, y, pos + w, y + 9, y + 7.5, 9.0, "ocr")
                    chars.append(c)
                    marks.append((c, pos + w / 2))
                pos += w
            return ocr._Line(chars, marks, x, y, pos, y + 10)

        lines = [
            # 正文（宋体那样西文半角等宽，字距 4.4）
            line("测试环境：https://example.com/api/v1/orders/query", 40, 10, 4.4),
            line("生产环境：https://example.com/api/v2/orders/query", 40, 24, 4.4),
            # 表格外的两行纯西文字段名，正文字体：字距和正文一样，不是代码
            line("requestTimestamp", 40, 60, 4.4),
            line("merchantOrderId", 40, 74, 4.4),
            line("以下为返回报文示例。", 40, 100),
            # 代码：右上角语言标签、字距 4.8
            line("JSON", 300, 116),
            line("{", 40, 120),
            line('  "code": "0000",', 40, 132),
            line('  "msg": "success",', 40, 144),
            line('  "data": "A20240101"', 40, 156),
            line("}", 40, 168),
            line("Amounts are integers in cents.", 40, 190, prop=True),
        ]
        raw = PageRaw(1, 420, 420, chars=[c for ln in lines for c in ln.chars], scan=True)
        raw.ocr_lines = lines
        ocr.mark_code([raw])
        self.assertEqual(raw.ocr_lines, [])
        self.assertEqual(lines[-1].kind, "prop")
        mono = {"".join(c.c for c, _ in ln.marks): all(c.mono for c, _ in ln.marks) for ln in lines}
        self.assertEqual([t for t, m in mono.items() if m],
                         ["JSON", "{", '"code":"0000",', '"msg":"success",', '"data":"A20240101"', "}"])
        rows: dict[float, list[Char]] = {}
        for c in raw.chars:
            rows.setdefault(c.y0, []).append(c)
        self.assertEqual("".join(c.c for c in rows[144]), '"msg": "success",')
        # 缩进：键所在的格比花括号多两格
        self.assertAlmostEqual((rows[132][0].x0 - rows[120][0].x0) / 4.8, 2, delta=0.05)


    @unittest.skipUnless(HAS_OCR, "需要可选 RapidOCR/OpenCV")
    def test_real_ocr_scanned_code_block(self):
        code = ["def check(order, limit):", "    if order.amount > limit:", "        return False",
                "    total = order.amount + order.fee", "    return total <= limit"]

        def draw(p):
            p.insert_text((40, 50), "接口返回的报文示例如下：", fontname="china-s", fontsize=11)
            for i, ln in enumerate(code):
                p.insert_text((40, 78 + 13 * i), ln, fontname="cour", fontsize=10)
            p.insert_text((40, 163), "Note: the amount is in cents and must be positive.",
                          fontname="helv", fontsize=10)
            p.insert_text((40, 177), "Fields not listed above are reserved for future use.",
                          fontname="helv", fontsize=10)
            p.insert_text((40, 203), "字段含义见上表，金额单位为分。", fontname="china-s", fontsize=11)
        with self.scan(draw) as doc:
            path = self.dir / "scan.pdf"
            doc.save(path)
        md = convert(path)
        m = re.search(r"```\w*\n(.*?)\n```", md, re.S)
        self.assertIsNotNone(m, md)
        body = m.group(1).split("\n")
        # 缩进按格数还原；OCR 认错个别字母不影响这里的断言
        self.assertEqual([len(s) - len(s.lstrip()) for s in body], [0, 4, 8, 4, 4], md)
        self.assertTrue(body[0].startswith("def check("), md)
        self.assertEqual(body[2].strip(), "return False", md)
        self.assertNotIn("\\", m.group(1))
        # 英文比例字体的说明、中文正文不进代码块
        self.assertLess(m.end(), md.index("Note"))
        self.assertLess(md.index("报文示例"), m.start())
        self.assertIn("金额单位为分", md[m.end():])


if __name__ == "__main__":
    unittest.main()
