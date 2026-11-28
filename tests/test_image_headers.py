"""表头比较必须区分图片内容；替代文字相同或为空都不能丢掉续页图片。"""
from pathlib import Path
import re
import tempfile
import unittest

import pymupdf

from pdf2md import convert
from pdf2md.model import Char
from pdf2md.tables_md import Grid, render_table


class ImageHeadersTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="pdf2md-image-headers-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    @staticmethod
    def picture(color):
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 100, 60), False)
        pix.set_rect(pix.irect, color)
        return pix.tobytes("png")

    def document(self, same_image, caption):
        case = self.root / ("same" if same_image else "different") / ("caption" if caption else "empty")
        case.mkdir(parents=True)
        colors = ((20, 100, 200), (20, 100, 200) if same_image else (200, 100, 20))
        with pymupdf.open() as doc:
            for number, color in enumerate(colors, 1):
                page = doc.new_page()
                xs, ys = [50, 180, 400], [50, 150, 230, 270]
                for y in ys:
                    page.draw_line((xs[0], y), (xs[-1], y))
                for x in xs:
                    page.draw_line((x, ys[0]), (x, ys[-1]))
                # 中文列名让这两格被识别为真实表头，进入跨页重复表头判定。
                for x, y, text in ((55, 70, "名称"), (185, 70, "说明"),
                                   (55, 180, f"row{number}"), (185, 180, "value"),
                                   (55, 250, "tail"), (185, 250, "notes")):
                    page.insert_text((x, y), text, fontname="china-s", fontsize=10)
                page.insert_image((200, 90, 360, 120 if caption else 140),
                                  stream=self.picture(color), keep_proportion=False)
                if caption:
                    page.insert_text((270, 140), caption, fontname="china-s", fontsize=10)
            path = case / "sample.pdf"
            doc.save(path)
        assets = case / "assets"
        return convert(path, assets, "assets", ocr=False), assets

    def test_different_images_survive_identical_or_empty_alt(self):
        for caption in ("", "示意"):
            with self.subTest(caption=caption):
                md, assets = self.document(False, caption)
                refs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md)
                self.assertEqual(len(set(refs)), 2)
                self.assertEqual(len(refs), 2)
                self.assertEqual(len(list(assets.iterdir())), 2)
                self.assertEqual(md.count(f"![{caption}]"), 2)
                self.assertIn("row1", md)
                self.assertIn("row2", md)
                self.assertNotIn("\x00", md)

    def test_same_image_still_deduplicates_repeated_header(self):
        for caption in ("", "示意"):
            with self.subTest(caption=caption):
                md, assets = self.document(True, caption)
                self.assertEqual(md.count("!["), 1)
                self.assertEqual(len(list(assets.iterdir())), 1)
                self.assertIn("row1", md)
                self.assertIn("row2", md)
                self.assertNotIn("\x00", md)

    def test_body_image_with_same_alt_does_not_restart_table(self):
        def text(value, image=""):
            return [Char(value, 0, 0, 40, 10, 10, 10, "Helvetica", image=image)]

        grid = Grid(2, header=[(0, 1, text("名称")), (1, 1, text("", "assets/first.png"))],
                    body=[(0, 0, 1, 1, text("名称")), (0, 1, 1, 1, text("", "assets/second.png")),
                          (1, 0, 1, 1, text("tail")), (1, 1, 1, 1, text("value"))])
        md = render_table(grid)
        separators = [line for line in md.splitlines() if re.fullmatch(r"[| :\-]+", line)]
        self.assertEqual(len(separators), 1)
        self.assertIn("assets/first.png", md)
        self.assertIn("assets/second.png", md)


if __name__ == "__main__":
    unittest.main()
