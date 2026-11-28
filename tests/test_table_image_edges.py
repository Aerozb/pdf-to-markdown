"""表格图片占据首尾无字行、以及部分内边线的保守跨度回归。"""
from pathlib import Path
import re
import tempfile
import unittest

import pymupdf

from pdf2md import convert
from pdf2md.extract import extract_page
from pdf2md.layout import _Grid


class TableImageEdgesTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="pdf2md-table-image-edges-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    @staticmethod
    def picture():
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 100, 60), False)
        pix.set_rect(pix.irect, (20, 100, 200))
        return pix.tobytes("png")

    def finish(self, doc):
        path = self.root / "sample.pdf"
        doc.save(path)
        return convert(path, self.root / "assets", "assets", ocr=False)

    def test_image_only_first_row_is_not_trimmed_as_blank(self):
        with pymupdf.open() as doc:
            page = doc.new_page()
            xs, ys = [50, 180, 400], [100, 180, 210, 260]
            for x in xs:
                page.draw_line((x, ys[0]), (x, ys[-1]))
            for y in ys:
                page.draw_line((xs[0], y), (xs[-1], y))
            for x, y, text in ((55, 195, "名称"), (185, 195, "说明"),
                               (55, 240, "alpha"), (185, 240, "value")):
                page.insert_text((x, y), text, fontname="china-s", fontsize=10)
            for box in ((60, 110, 160, 160), (200, 110, 360, 160)):
                page.insert_image(box, stream=self.picture(), keep_proportion=False)
            tables = _Grid(extract_page(page, 1)).build()
            self.assertEqual(len(tables), 1)
            self.assertEqual(tables[0].y0 - tables[0].header_h, 100)
            md = self.finish(doc)
        self.assertEqual(sum(line.count("![") for line in md.splitlines() if line.startswith("|")), 2)

    def test_image_only_last_row_is_not_trimmed_as_blank(self):
        with pymupdf.open() as doc:
            page = doc.new_page()
            xs, ys = [50, 180, 400], [100, 130, 210, 290]
            for x in xs:
                page.draw_line((x, ys[0]), (x, ys[-1]))
            for y in ys:
                page.draw_line((xs[0], y), (xs[-1], y))
            for x, y, text in ((55, 120, "名称"), (185, 120, "说明"),
                               (55, 170, "alpha"), (185, 170, "value")):
                page.insert_text((x, y), text, fontname="china-s", fontsize=10)
            for box in ((60, 225, 160, 275), (200, 225, 360, 275)):
                page.insert_image(box, stream=self.picture(), keep_proportion=False)
            tables = _Grid(extract_page(page, 1)).build()
            self.assertEqual(len(tables), 1)
            self.assertEqual(tables[0].y1, 290)
            md = self.finish(doc)
        self.assertEqual(sum(line.count("![") for line in md.splitlines() if line.startswith("|")), 2)

    def test_partial_inner_rule_does_not_become_a_rectangular_merged_cell(self):
        doc = pymupdf.open()
        self.addCleanup(doc.close)
        page = doc.new_page()
        for x in (50, 150, 400):
            page.draw_line((x, 100), (x, 320))
        for y in (100, 130, 290, 320):
            page.draw_line((50, y), (400, y))
        page.draw_line((50, 210), (150, 210))
        page.draw_line((250, 100), (250, 145))
        page.draw_line((250, 290), (250, 320))
        for x, y, text in ((55, 120, "名称"), (155, 120, "类型"), (255, 120, "说明"),
                           (55, 170, "alpha"), (55, 250, "beta"),
                           (55, 310, "tail"), (155, 310, "one"), (255, 310, "two")):
            page.insert_text((x, y), text, fontname="china-s", fontsize=10)
        page.insert_image((170, 150, 380, 275), stream=self.picture(), keep_proportion=False)
        md = self.finish(doc)
        # 空格可绕过上半行的短竖线连成 2×2，但区域内仍有实线，不能声称是整块合并格。
        self.assertNotRegex(md, r'<td rowspan="2" colspan="2">\s*<img ')
        self.assertEqual(len(re.findall(r"!\[|<img ", md)), 1)

    def test_background_or_cross_table_image_does_not_fill_blank_border_row(self):
        for box in ((50, 100, 400, 260), (20, 110, 420, 160), (0, 0, 595, 842)):
            with self.subTest(box=box), pymupdf.open() as doc:
                page = doc.new_page()
                page.insert_image(box, stream=self.picture(), keep_proportion=False)
                xs, ys = [50, 180, 400], [100, 180, 210, 260]
                for x in xs:
                    page.draw_line((x, ys[0]), (x, ys[-1]))
                for y in ys:
                    page.draw_line((xs[0], y), (xs[-1], y))
                for x, y, text in ((55, 195, "名称"), (185, 195, "说明"),
                                   (55, 240, "alpha"), (185, 240, "value")):
                    page.insert_text((x, y), text, fontname="china-s", fontsize=10)
                tables = _Grid(extract_page(page, 1)).build()
                self.assertEqual(len(tables), 1)
                self.assertEqual(tables[0].y0 - tables[0].header_h, 180)


if __name__ == "__main__":
    unittest.main()
