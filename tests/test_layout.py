"""分栏、竖排与隐藏文字层的合成 PDF 回归。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pdf2md import convert
from pdf2md.extract import extract_page
from pdf2md.rows import page_rows


class LayoutTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="pdf2md-layout-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def markdown(self, doc: pymupdf.Document) -> str:
        path = self.root / "layout.pdf"
        doc.save(path)
        doc.close()
        return convert(path, ocr=False)

    def columns(self, page, count: int, top: int = 100, prefix: str = "") -> list[str]:
        expected = []
        for col in range(count):
            for row in range(4):
                text = f"{prefix}{'甲乙丙丁'[col]}栏第{row + 1}行正文内容"
                page.insert_text((40 + col * 140, top + row * 16), text,
                                 fontname="china-s", fontsize=9)
                expected.append(text)
        return expected

    def assert_order(self, markdown: str, texts: list[str]) -> None:
        positions = [markdown.index(text) for text in texts]
        self.assertEqual(positions, sorted(positions), markdown)

    def test_three_and_four_columns(self) -> None:
        for count in (3, 4):
            with self.subTest(columns=count):
                doc = pymupdf.open()
                page = doc.new_page(width=650, height=600)
                expected = self.columns(page, count)
                self.assert_order(self.markdown(doc), expected)

    def test_spanning_headings_preserve_column_sections(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=650, height=600)
        title = "这是跨越四栏的通栏标题说明"
        page.insert_text((40, 80), title, fontname="china-s", fontsize=18)
        first = self.columns(page, 4)
        middle = "中间通栏标题连接上下两个分栏区域"
        page.insert_text((40, 178), middle, fontname="china-s", fontsize=16)
        second = self.columns(page, 4, top=200, prefix="续")
        self.assert_order(self.markdown(doc), [title, *first, middle, *second])

    def test_narrow_fields_keep_row_order(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page()
        for row in range(5):
            page.insert_text((40, 100 + row * 18), f"字段{row}", fontname="china-s", fontsize=10)
            page.insert_text((280, 100 + row * 18), f"数值{row}", fontname="china-s", fontsize=10)
        md = self.markdown(doc)
        for row in range(5):
            self.assertIn(f"字段{row} 数值{row}", md)

    def test_narrow_list_below_columns_stays_in_visual_rows(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=650, height=600)
        expected = self.columns(page, 4)
        for row in range(5):
            page.insert_text((40, 230 + row * 18), f"编号{row}", fontname="china-s", fontsize=10)
            page.insert_text((190, 230 + row * 18), f"状态{row}", fontname="china-s", fontsize=10)
            page.insert_text((340, 230 + row * 18), f"数值{row}", fontname="china-s", fontsize=10)
        md = self.markdown(doc)
        self.assert_order(md, expected)
        for row in range(5):
            self.assertIn(f"编号{row} 状态{row} 数值{row}", md)

    def test_rotated_body_retains_words_and_orientation(self) -> None:
        for rotation in (90, 270):
            with self.subTest(rotation=rotation):
                doc = pymupdf.open()
                page = doc.new_page()
                expected = ["FIRST LINE", "SECOND LINE", "THIRD LINE"]
                for col, text in enumerate(expected):
                    x = 100 + col * 24 if rotation == 90 else 200 - col * 24
                    page.insert_text((x, 250), text, rotate=rotation, fontsize=11)
                self.assert_order(self.markdown(doc), expected)

    def test_upright_characters_form_vertical_body(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page()
        expected = ["春风又绿江南岸边。", "明月何时照我还乡。"]
        for col, text in enumerate(expected):
            for row, ch in enumerate(text):
                page.insert_text((260 - col * 25, 100 + row * 13), ch,
                                 fontname="china-s", fontsize=11)
        md = self.markdown(doc)
        self.assert_order(md, expected)

    def test_vertical_writing_mode(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page()
        font = page.insert_font(fontname="china-s")
        doc.xref_set_key(font, "Encoding", "/UniGB-UTF16-V")
        expected = ["春风又绿江南岸边。", "明月何时照我还乡。"]
        for col, text in enumerate(expected):
            page.insert_text((260 - col * 25, 100), text, fontname="china-s", fontsize=11)
        lines = [line for block in page.get_text("rawdict")["blocks"] for line in block.get("lines", [])]
        self.assertTrue(any(line.get("wmode") == 1 for line in lines))
        self.assert_order(self.markdown(doc), expected)

    def test_rotated_table_cells_keep_source_order(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page()
        for y in (70, 160, 250):
            page.draw_line((60, y), (300, y))
        for x in (60, 180, 300):
            page.draw_line((x, 70), (x, 250))
        page.insert_text((80, 145), "HEADER", rotate=90, fontsize=11)
        page.insert_text((240, 82), "VALUE", rotate=270, fontsize=11)
        page.insert_text((80, 235), "ALPHA", rotate=90, fontsize=11)
        page.insert_text((240, 172), "BETA", rotate=270, fontsize=11)
        md = self.markdown(doc)
        self.assertRegex(md, r"\| HEADER +\| VALUE +\|")
        self.assertRegex(md, r"\| ALPHA +\| BETA +\|")

    def test_diagonal_watermark_is_not_body(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 90), "正文保留。", fontname="china-s", fontsize=11)
        page.insert_text((120, 250), "WATERMARK", fontsize=30,
                         morph=(pymupdf.Point(120, 250), pymupdf.Matrix(45)))
        md = self.markdown(doc)
        self.assertIn("正文保留。", md)
        self.assertNotIn("WATERMARK", md)

    def test_hidden_white_ocr_layer_is_kept_only_on_scan(self) -> None:
        for with_image in (False, True):
            with self.subTest(scan=with_image):
                doc = pymupdf.open()
                page = doc.new_page(width=300, height=400)
                if with_image:
                    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 300, 400), False)
                    pix.clear_with(255)
                    page.insert_image(page.rect, stream=pix.tobytes("png"))
                page.insert_text((35, 80), "隐藏识别正文", fontname="china-s", fontsize=12,
                                 render_mode=3, color=(1, 1, 1))
                raw = extract_page(page, 1)
                text = "".join(row.text for row in page_rows(raw.chars, 1, []))
                self.assertEqual(raw.scan, with_image)
                self.assertEqual(text, "隐藏识别正文" if with_image else "")
                doc.close()


if __name__ == "__main__":
    unittest.main()
