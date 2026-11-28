"""错误 ToUnicode 部首映射必须由可见字形支持，不能按业务词替换。"""
import unittest
import pymupdf

from pdf2md.glyphs import radical_char


class GlyphTest(unittest.TestCase):
    def glyph(self, visible, encoded):
        with pymupdf.open() as doc:
            p = doc.new_page()
            p.insert_text((60, 100), visible, fontname="china-s", fontsize=18)
            box = p.get_text("words")[0][:4]
            return radical_char(p, box, encoded)

    def test_shifted_radical_uses_actual_glyph(self):
        self.assertEqual(self.glyph("口", "⼜"), "口")

    def test_correct_radical_is_not_changed(self):
        self.assertEqual(self.glyph("又", "⼜"), "又")

    def test_unrelated_glyph_does_not_guess(self):
        self.assertEqual(self.glyph("日", "⼜"), "又")


if __name__ == "__main__":
    unittest.main()
