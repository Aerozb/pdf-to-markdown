"""截图 OCR 的合成回归：去重、明确开关、异常回退和真实引擎，不依赖真实资料。"""
from __future__ import annotations

import contextlib
import importlib.util
import io
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pdf2md import convert, shots
from pdf2md.__main__ import main
from pdf2md.extract import PageRaw, extract_page
from pdf2md.model import Char, Img

HAS_NP = importlib.util.find_spec("numpy") is not None
HAS_OCR = HAS_NP and all(importlib.util.find_spec(x) is not None for x in ("rapidocr", "cv2", "onnxruntime"))


def box(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def result(text="示例截图"):
    return SimpleNamespace(boxes=[box(30, 30, 300, 70)], txts=(text,), scores=(0.99,))


def picture(draw, width=300, height=160):
    with pymupdf.open() as doc:
        page = doc.new_page(width=width, height=height)
        draw(page)
        return page.get_pixmap(matrix=pymupdf.Matrix(3, 3)).tobytes("png")


class ShotTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="pdf2md-shots-test-"))
        self.addCleanup(shutil.rmtree, self.dir)
        self.warned = shots._warned.copy()
        shots._warned.clear()
        self.addCleanup(self.restore_warnings)

    def restore_warnings(self):
        shots._warned.clear()
        shots._warned.update(self.warned)

    def pdf(self, draw=None, overlay=None, pages=1):
        draw = draw or (lambda p: p.insert_text((10, 40), "Example screenshot", fontsize=16))
        png = picture(draw)
        path = self.dir / "sample.pdf"
        with pymupdf.open() as doc:
            for _ in range(pages):
                page = doc.new_page(width=420, height=420)
                page.insert_text((40, 50), "Document body.", fontsize=12)
                page.insert_image(pymupdf.Rect(40, 80, 340, 240), stream=png)
                if overlay:
                    overlay(page)
            doc.save(path)
        return path

    def test_lines_remove_full_overlay_but_keep_partial_overlap(self):
        im = Img(100, 100, 300, 200, 0)
        res = SimpleNamespace(boxes=[box(20, 20, 120, 40), box(20, 60, 160, 80)],
                              txts=("Title", "Title extra text"), scores=(0.99, 0.99))
        own = [Char(c, 110 + i * 9, 110, 118 + i * 9, 120, 119, 10, "helv")
               for i, c in enumerate("Title")]
        own += [Char(c, 110 + i * 9, 130, 118 + i * 9, 140, 139, 10, "helv")
                for i, c in enumerate("Title")]
        lines = shots._lines(res, im, 0.5, own)
        self.assertEqual([t for t, _ in lines], ["Title extra text"])

    def test_noise_empty_invalid_and_duplicate_boxes_are_filtered(self):
        im = Img(0, 0, 300, 160, 0)
        res = SimpleNamespace(boxes=[box(10, 10, 80, 25), box(10, 10, 80, 25), box(10, 40, 80, 55),
                                     box(10, 70, 20, 120), box(20, 20, 40, 40), [[1, 2]]],
                              txts=("Valid text", "Valid text", "Noise", "Vertical", "NaN", "Malformed"),
                              scores=(0.99, 0.99, 0.2, 0.99, float("nan"), 0.99))
        self.assertEqual([t for t, _ in shots._lines(res, im, 1, [])], ["Valid text"])
        self.assertEqual(shots._lines(SimpleNamespace(boxes=None, txts=None, scores=None), im, 1, []), [])
        self.assertEqual(shots._lines(SimpleNamespace(boxes=[], txts=[], scores=[]), im, 1, []), [])

    def test_alt_stays_plain_deduplicates_and_truncates(self):
        self.assertEqual(shots._alt([("a]b c*d", None), ("a]b c*d", None)]), "a]b c*d")
        self.assertEqual(shots._alt([("字" * 130, None)]), "字" * 120 + "…")

    def test_quote_preserves_paragraph_lines_without_guessing_table(self):
        im = Img(0, 0, 300, 160, 0)
        lines = [(f"This is a complete example sentence {i}.", (10, 10 + i * 20, 290, 25 + i * 20))
                 for i in range(3)]
        quote = shots._quote(lines, im)
        self.assertEqual(quote.count("> "), 3)
        self.assertIn("\\\n> ", quote)
        self.assertNotIn("|", quote)
        columns = [("Account name", (10, 10, 100, 25)), ("Example label", (140, 10, 280, 25)),
                   ("Another field", (10, 40, 100, 55))]
        self.assertEqual(shots._quote(columns, im), "")

    def test_scale_cap_applies_even_to_oversized_composite_region(self):
        self.assertEqual(shots._scale(None, Img(0, 0, 3000, 1000, 0)), 2000 / 3000)
        self.assertEqual(shots._scale(None, Img(0, 0, 100, 50, 0)), 2)
        doc = Mock()
        doc.xref_get_key.side_effect = [("int", "1200"), ("int", "600")]
        self.assertEqual(shots._scale(doc, Img(0, 0, 300, 150, 3)), 4)

    def test_scan_and_existing_ocr_layer_do_not_call_engine(self):
        eng = Mock()
        raw = PageRaw(1, 300, 160)
        im = Img(0, 0, 300, 160, 0)
        raw.imgs = [im]
        self.assertEqual(shots.read(eng, None, raw, im), ("", ""))
        raw.chars = [Char("x", 1, 1, 10, 10, 9, 10, "ocr")]
        raw.scan = True
        self.assertEqual(shots.read(eng, None, raw, im), ("", ""))
        eng.assert_not_called()

    @unittest.skipUnless(HAS_NP, "需要可选 numpy")
    def test_composite_read_once_and_empty_or_error_keeps_fallback(self):
        path = self.pdf()
        with pymupdf.open(path) as doc:
            raw = extract_page(doc[0], 1)
            im = Img(40, 80, 340, 240, 0)
            eng = Mock(return_value=result())
            self.assertEqual(shots.read(eng, doc, raw, im), ("示例截图", ""))
            eng.assert_called_once()
            self.assertEqual(eng.call_args.kwargs,
                             dict(use_det=True, use_cls=False, use_rec=True,
                                  return_word_box=False, return_single_char_box=False))
            eng.return_value = SimpleNamespace(boxes=[], txts=[], scores=[])
            self.assertEqual(shots.read(eng, doc, raw, im), ("", ""))
            eng.side_effect = RuntimeError("synthetic failure")
            with self.assertWarnsRegex(RuntimeWarning, "synthetic failure"):
                self.assertEqual(shots.read(eng, doc, raw, im), ("", ""))

    def test_missing_dependency_warns_once(self):
        with patch.dict(sys.modules, {"rapidocr": None}):
            with self.assertWarnsRegex(RuntimeWarning, "未安装"):
                self.assertIsNone(shots.engine())
            with patch.object(shots.warnings, "warn") as warn:
                self.assertIsNone(shots.engine())
                warn.assert_not_called()

    @unittest.skipUnless(HAS_NP, "需要可选 numpy")
    def test_conversion_explicit_opt_in_and_no_ocr_precedence(self):
        path = self.pdf()
        assets = self.dir / "assets"
        with patch.object(shots, "engine", return_value=Mock(return_value=result())) as load:
            plain = convert(path, assets, "assets")
            load.assert_not_called()
            self.assertEqual(convert(path, assets, "assets", ocr=False, screenshot_ocr=True), plain)
            load.assert_not_called()
            md = convert(path, assets, "assets", screenshot_ocr=True)
            self.assertIn("![示例截图](assets/", md)
            self.assertIn("Document body.", md)
        out = self.dir / "cli.md"
        with patch.object(shots, "engine") as load, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main([str(path), "-o", str(out), "--screenshot-ocr", "--no-ocr"]), 0)
            load.assert_not_called()
        self.assertIn("![](cli.assets/", out.read_text(encoding="utf-8"))

    @unittest.skipUnless(HAS_OCR, "需要可选 RapidOCR/OpenCV")
    def test_real_ocr_recognizes_ui_and_deduplicates_overlay(self):
        def draw(p):
            p.draw_rect(p.rect, color=None, fill=(0.9, 0.95, 1))
            p.insert_text((20, 120), "Screenshot settings", fontsize=16)
        path = self.pdf(draw, lambda p: p.insert_text((65, 120), "Document title", fontsize=16))
        with pymupdf.open(path) as doc:
            raw = extract_page(doc[0], 1)
            alt, quote = shots.read(shots.engine(), doc, raw, raw.imgs[0])
        self.assertIn("Screenshot settings", alt)
        self.assertNotIn("Document title", alt)
        self.assertEqual(quote, "")

    @unittest.skipUnless(HAS_OCR, "需要可选 RapidOCR/OpenCV")
    def test_real_ocr_text_quote_uses_single_recognition(self):
        def draw(p):
            for i in range(4):
                p.insert_text((10, 30 + i * 25), f"Example sentence number {i + 1} for this image.", fontsize=11)
        path = self.pdf(draw)
        eng = Mock(wraps=shots.engine())
        with pymupdf.open(path) as doc:
            raw = extract_page(doc[0], 1)
            alt, quote = shots.read(eng, doc, raw, raw.imgs[0])
        self.assertIn("Example sentence", alt)
        self.assertIn("> Example sentence", quote)
        self.assertEqual(eng.call_count, 1)


if __name__ == "__main__":
    unittest.main()
