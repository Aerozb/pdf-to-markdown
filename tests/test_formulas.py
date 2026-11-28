"""公式与上下标回归：现场生成 PDF，不依赖真实文档或额外数学字体。"""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pdf2md import convert
from pdf2md.extract import PageRaw, extract_page
from pdf2md.inline import escape_md, render, render_html
from pdf2md.layout import make_lines
from pdf2md.model import Char, Seg, Shape, Table


def char(text, x, base=100, size=12, font="Helvetica"):
    return Char(text, x, base - size * 0.8, x + size * 0.5, base + size * 0.2,
                base, size, font)


class FormulaTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="pdf2md-formula-test-"))

    def tearDown(self):
        shutil.rmtree(self.dir)

    def build(self, draw, images=True):
        with pymupdf.open() as doc:
            page = doc.new_page()
            draw(page)
            path = self.dir / "formula.pdf"
            doc.save(path)
        return convert(path, self.dir / "assets" if images else None, "assets", ocr=False)

    def test_inline_superscript_subscript_keep_reading_order(self):
        def draw(p):
            p.insert_text((72, 100), "x", fontsize=12)
            p.insert_text((78, 95), "2", fontsize=7)
            p.insert_text((83, 100), " + H", fontsize=12)
            p.insert_text((108, 103), "2", fontsize=7)
            p.insert_text((112, 100), "O", fontsize=12)
            p.insert_text((72, 140), "ordinary text", fontsize=12)
        md = self.build(draw, images=False)
        self.assertIn("x<sup>2</sup>", md)
        self.assertIn("H<sub>2</sub>O", md)
        self.assertIn("ordinary text", md)
        self.assertNotIn("![", md)

    def test_superscript_link_and_html_cell(self):
        chars = [char("x", 72), char("2", 78, 95, 7)]
        chars[1].link = "https://example.com/note"
        lines = make_lines(chars)
        self.assertEqual(len(lines), 1)
        self.assertEqual(render(lines[0].chars),
                         "x[<sup>2</sup>](https://example.com/note)")
        self.assertIn('<a href="https://example.com/note"><sup>2</sup></a>',
                      render_html(lines[0].chars))

    def test_regular_small_line_is_not_subscript(self):
        chars = [char("A", 72), char("B", 78), char("1", 72, 115, 8)]
        lines = make_lines(chars)
        self.assertEqual(len(lines), 2)
        self.assertNotIn("<sub>", "".join(render(l.chars) for l in lines))

    # 正文写满一行：公式落在正文版块的横向范围里，才排在前后两段之间
    BEFORE = "Before the formula there is a line of ordinary text that fills the width."
    AFTER = "After the formula there is another line of ordinary text across the page."

    def test_fraction_becomes_latex_block_with_and_without_images(self):
        def draw(p):
            p.insert_text((72, 70), self.BEFORE, fontsize=11)
            p.insert_text((245, 120), "a + b", fontsize=12)
            p.draw_line((242, 125), (284, 125), width=0.7)
            p.insert_text((251, 141), "c + d", fontsize=12)
            p.insert_text((72, 190), self.AFTER, fontsize=11)
        block = "$$\n\\frac{a + b}{c + d}\n$$"
        for images in (True, False):
            md = self.build(draw, images=images)
            self.assertIn(block, md)
            self.assertLess(md.index(self.BEFORE), md.index(block))
            self.assertLess(md.index(block), md.index(self.AFTER))
            self.assertNotIn("![", md)
        self.assertFalse((self.dir / "assets").exists())

    def test_unsupported_structure_keeps_image_or_text(self):
        def draw(p):
            p.insert_text((72, 70), self.BEFORE, fontsize=11)
            p.insert_text((245, 120), "a + b", fontsize=12)
            p.draw_line((265, 108), (272.5, 108), width=0.6)   # b 上的上划线：不支持的结构
            p.draw_line((242, 125), (284, 125), width=0.7)
            p.insert_text((260, 141), "c", fontsize=12)
            p.insert_text((72, 190), self.AFTER, fontsize=11)
        md = self.build(draw)
        self.assertRegex(md, r"!\[\(a \+ b\)/\(c\)\]\(assets/p001-formula1(?:-\d+)?\.png\)")
        self.assertNotIn("$$", md)
        plain = self.build(draw, images=False)
        self.assertNotIn("$$", plain)
        self.assertIn("a + b", plain)
        self.assertNotIn("![", plain)

    def test_dollar_in_body_text_is_escaped(self):
        def draw(p):
            p.insert_text((72, 100), "Plans cost $5 or $10 per month.", fontsize=12)
        md = self.build(draw, images=False)
        self.assertIn("Plans cost \\$5 or \\$10 per month.", md)
        self.assertEqual(escape_md("$x$ and $$"), "\\$x\\$ and \\$\\$")

    def test_math_font_detection_excludes_text_links_and_tables(self):
        from pdf2md.formulas import find_formulas
        raw = PageRaw(1, 595, 842)
        raw.chars = [char(c, 210 + i * 7, font="ABCDEF+CambriaMath")
                     for i, c in enumerate("x = y + 2")]
        self.assertEqual(len(find_formulas(raw, [])), 1)
        self.assertEqual(find_formulas(raw, [])[0][5], "x = y + 2")
        table = Table(200, 80, 300, 120, [200, 300], [80, 120], [])
        self.assertEqual(find_formulas(raw, [table]), [])
        raw.chars[0].link = "https://example.com"
        self.assertEqual(find_formulas(raw, []), [])
        raw.chars = [char(c, 72 + i * 7) for i, c in enumerate("value <= 255")]
        raw.chars[6].font = "CambriaMath"
        self.assertEqual(find_formulas(raw, []), [])
        raw.chars = [char(c, 72 + i * 7, font="CambriaMath")
                     for i, c in enumerate("This is ordinary text.")]
        self.assertEqual(find_formulas(raw, []), [])

    def test_radical_and_fraction_rules_reject_underlines(self):
        from pdf2md.formulas import find_formulas
        raw = PageRaw(1, 595, 842)
        raw.chars = [char(c, 210 + i * 7) for i, c in enumerate("y = √x")]
        self.assertEqual(len(find_formulas(raw, [])), 1)
        self.assertEqual(find_formulas(raw, [])[0][5], r"y = \sqrt{x}")
        raw.chars = [char(c, 72 + i * 7) for i, c in enumerate("Section title")]
        raw.segs = [Seg(True, 72, 180, 104)]
        self.assertEqual(find_formulas(raw, []), [])

    def test_geometry_to_latex_scripts_roots_greek(self):
        from pdf2md.latex import to_latex
        # 上下标按基线高低和字号：x_i^2；上标里再带上标 e^{x^2}
        self.assertEqual(to_latex([char("x", 72), char("i", 78.5, 103, 8), char("2", 78.5, 94, 8)], []),
                         "x_{i}^{2}")
        self.assertEqual(to_latex([char("e", 72), char("x", 78.5, 93.6, 8.4), char("2", 83, 89, 6)], []),
                         "e^{x^{2}}")
        # 根号：√ 右上角接着顶横线，√ 左上方的小字是根指数
        rad = Char("√", 78, 86, 88, 103, 100, 12, "Helvetica")
        chars = [char("3", 76, 93, 6), rad, char("x", 90), char("+", 97), char("1", 104)]
        self.assertEqual(to_latex(chars, [(88, 86.3, 112, 86.3)]), r"\sqrt[3]{x + 1}")
        # 希腊字母、数学字母区（Word 公式里的 𝛽）、黑板粗体
        self.assertEqual(to_latex([char(c, 72 + 8 * i) for i, c in enumerate("α+𝛽=𝛾")], []),
                         r"\alpha + \beta = \gamma")
        self.assertEqual(to_latex([char(c, 72 + 8 * i) for i, c in enumerate("𝑥∈ℝ")], []),
                         r"x \in \mathbb{R}")

    def test_geometry_to_latex_limits_brackets_and_unsure(self):
        from pdf2md.latex import to_latex
        # ∑ 正上下方的小字是上下限
        big = Char("∑", 72, 88, 86, 106, 102, 16, "Helvetica")
        chars = [char("n", 76, 84, 8), big, char("i", 72, 115, 8), char("=", 76, 115, 8),
                 char("1", 80, 115, 8), char("i", 90, 102, 12)]
        self.assertEqual(to_latex(chars, []), r"\sum_{i = 1}^{n} i")
        # 拉高的括号包着分式，右上角的 2 是整个括号的上标
        chars = [Char("(", 72, 84, 77, 108, 103, 12, "Helvetica"), char("a", 79, 94, 10),
                 char("b", 79, 106, 10), Char(")", 86, 84, 91, 108, 103, 12, "Helvetica"),
                 char("2", 92, 88, 8)]
        self.assertEqual(to_latex(chars, [(78, 97, 86, 97)]), r"\left(\frac{a}{b}\right)^{2}")
        # 两行对不齐的矩阵、码表里没有的字形（ToUnicode 坏掉的减号）：没把握
        chars = [Char("(", 72, 84, 77, 116, 104, 12, "Helvetica"), char("a", 79, 96), char("b", 87, 96),
                 char("c", 79, 112), char("d", 87, 112), Char(")", 94, 84, 99, 116, 104, 12, "Helvetica")]
        self.assertIsNone(to_latex(chars, []))
        self.assertIsNone(to_latex([char("x", 72), char("¡", 80), char("1", 88)], []))

    def test_root_without_bar_has_unambiguous_scope(self):
        from pdf2md.latex import to_latex
        chars = lambda text: [char(c, 72 + i * 7) for i, c in enumerate(text)]
        self.assertEqual(to_latex(chars("√(x+1)"), []), r"\sqrt{(x + 1)}")
        self.assertEqual(to_latex(chars("√x+1"), []), r"\sqrt{x} + 1")
        self.assertIsNone(to_latex(chars("√xy"), []))
        self.assertIsNone(to_latex(chars("√(x+1"), []))
        self.assertIsNone(to_latex(chars("(x+1]"), []))

    def test_fraction_does_not_consume_adjacent_short_prose(self):
        from pdf2md.formulas import find_formulas
        raw = PageRaw(1, 595, 842)
        raw.chars = [char("a", 210, 92), char("b", 210, 114)]
        raw.segs = [Seg(True, 208, 220, 98)]
        raw.chars += [char(c, 177 + i * 7, 104) for i, c in enumerate("and")]
        formulas = find_formulas(raw, [])
        self.assertTrue(all("and" not in f[4] for f in formulas))

    def test_separate_rows_and_distant_scripts_are_not_conflated(self):
        from pdf2md.latex import to_latex
        self.assertIsNone(to_latex([char("x", 72), char("2", 200, 94, 8)], []))
        self.assertIsNone(to_latex([char("x", 72), char("y", 72, 120)], []))

    def test_malformed_glyph_is_rejected_without_crashing(self):
        from pdf2md.latex import to_latex
        self.assertIsNone(to_latex([char("abc", 72)], []))

    def test_vector_only_radical_is_preserved_in_fallback_image(self):
        from pdf2md.formulas import find_formulas
        raw = PageRaw(1, 595, 842)
        raw.chars = [char(c, 210 + i * 7, font="CambriaMath") for i, c in enumerate("x+y")]
        raw.shapes = [Shape(200, 87, 230, 104, graphic=True)]
        formulas = find_formulas(raw, [])
        self.assertEqual(len(formulas), 1)
        self.assertEqual(formulas[0][0], 200)
        self.assertIsNone(formulas[0][5])

    def test_well_spaced_matrix_has_explicit_rows_and_columns(self):
        from pdf2md.formulas import find_formulas
        from pdf2md.latex import to_latex
        for left, right, env in (("(", ")", "pmatrix"), ("[", "]", "bmatrix")):
            chars = [Char(left, 200, 83, 206, 119, 105, 30, "Helvetica"),
                     char("a", 210, 96), char("b", 234, 96),
                     char("c", 210, 114), char("d", 234, 114),
                     Char(right, 244, 83, 250, 119, 105, 30, "Helvetica")]
            expected = "\\begin{" + env + r"}a & b \\ c & d\end{" + env + "}"
            self.assertEqual(to_latex(chars, []), expected)
            raw = PageRaw(1, 595, 842, chars=chars)
            formulas = find_formulas(raw, [])
            self.assertEqual(len(formulas), 1)
            self.assertEqual(formulas[0][5], expected)

    def test_matrix_rejects_missing_cells_misalignment_and_unknown_glyphs(self):
        from pdf2md.formulas import find_formulas
        from pdf2md.latex import to_latex
        for variant in ("missing", "shifted", "unknown"):
            chars = [Char("(", 200, 83, 206, 119, 105, 30, "Helvetica"),
                     char("a", 210, 96), char("b", 234, 96),
                     char("c", 210, 114), char("d", 234, 114),
                     Char(")", 254, 83, 260, 119, 105, 30, "Helvetica")]
            if variant == "missing":
                chars.pop(4)
            elif variant == "shifted":
                chars[4].x0 += 8
                chars[4].x1 += 8
            else:
                chars[4].c = "ᶁ"
            self.assertIsNone(to_latex(chars, []), variant)
            formulas = find_formulas(PageRaw(1, 595, 842, chars=chars), [])
            self.assertEqual(len(formulas), 1, variant)
            self.assertIsNone(formulas[0][5], variant)

    def test_unmapped_matrix_glyphs_stay_inside_fences(self):
        from pdf2md.formulas import find_formulas
        from pdf2md.latex import to_latex

        def matrix(glyph):
            return [Char('(', 200, 83, 206, 119, 105, 30, 'Helvetica'),
                    char('a', 210, 96), char('b', 234, 96),
                    char('c', 210, 114), char(glyph, 234, 114),
                    Char(')', 254, 83, 260, 119, 105, 30, 'Helvetica')]

        for glyph in ('\ufffd', '\ue000', '\U000f0000'):
            with self.subTest(glyph=ascii(glyph)):
                chars = matrix(glyph)
                self.assertIsNone(to_latex(chars, []))
                found = find_formulas(PageRaw(1, 595, 842, chars=chars), [])
                self.assertEqual(len(found), 1)
                self.assertEqual(found[0][:4], (200, 83, 260, 119))
                self.assertIsNone(found[0][5])
                self.assertIn(glyph, found[0][4])

        # 括号外的未知字仍是普通文字，不能扩张公式；紧邻正文时仍按句内内容保留。
        for x, count in ((264, 0), (350, 1)):
            chars = matrix('d') + [char('\ufffd', x, 105)]
            found = find_formulas(PageRaw(1, 595, 842, chars=chars), [])
            self.assertEqual(len(found), count)
            if found:
                self.assertEqual(found[0][:4], (200, 83, 260, 119))
                self.assertNotIn('\ufffd', found[0][4])
        # 普通单词即使位于高括号内，也不能借未知字形的例外混入公式。
        chars = matrix('\ufffd')
        chars[1:3] = [char(c, 210 + i * 6, 96) for i, c in enumerate('text')]
        self.assertEqual(find_formulas(PageRaw(1, 595, 842, chars=chars), []), [])

    def test_multiline_letter_matrices_keep_their_visual_rows(self):
        from pdf2md.formulas import find_formulas
        from pdf2md.latex import to_latex
        for nrow, ncol in ((3, 2), (6, 2), (6, 6)):
            with self.subTest(rows=nrow, columns=ncol):
                height = (nrow - 1) * 18 + 24
                left = Char('(', 200, 82, 206, 82 + height, 100 + height / 2, height, 'Helvetica')
                right = Char(')', 216 + ncol * 24, 82, 222 + ncol * 24,
                             82 + height, 100 + height / 2, height, 'Helvetica')
                rows = [[chr(97 + (row * ncol + col) % 26) for col in range(ncol)] for row in range(nrow)]
                chars = [left] + [char(c, 210 + col * 24, 100 + row * 18)
                                  for row, values in enumerate(rows) for col, c in enumerate(values)] + [right]
                expected = r'\begin{pmatrix}' + r' \\ '.join(' & '.join(row) for row in rows) + r'\end{pmatrix}'
                self.assertEqual(to_latex(chars, []), expected)
                found = find_formulas(PageRaw(1, 595, 842, chars=chars), [])
                self.assertEqual(len(found), 1)
                self.assertEqual(found[0][5], expected)

    def test_pdf_unmapped_matrix_keeps_image_or_original_characters(self):
        def draw(p):
            p.insert_text((72, 70), self.BEFORE, fontsize=11)
            p.insert_text((200, 132), '(', fontsize=34)
            p.insert_text((250, 132), ')', fontsize=34)
            for x, y, text in ((216, 117, 'a'), (238, 117, 'b'),
                               (216, 135, 'c'), (238, 135, 'd')):
                p.insert_text((x, y), text, fontsize=12)
            p.insert_text((72, 190), self.AFTER, fontsize=11)

        for glyph in ('\ufffd', '\ue000'):
            def unmapped_page(*args, **kwargs):
                raw = extract_page(*args, **kwargs)
                # 图上保留真实字形，仅模拟该格的 ToUnicode 码表缺失。
                for c in raw.chars:
                    if c.c == 'd' and 230 < c.cx < 250 and 125 < c.cy < 145:
                        c.c = glyph
                return raw

            with self.subTest(glyph=ascii(glyph)), patch('pdf2md.convert.extract_page', side_effect=unmapped_page):
                md = self.build(draw)
                self.assertEqual(md.count('!['), 1)
                self.assertNotIn('$$', md)
                self.assertLess(md.index(self.BEFORE), md.index('!['))
                self.assertLess(md.index('!['), md.index(self.AFTER))
                plain = self.build(draw, images=False)
                self.assertNotIn('![', plain)
                self.assertNotIn('$$', plain)
                body = plain.split(self.BEFORE, 1)[1].split(self.AFTER, 1)[0]
                for c in 'abc()' + glyph:
                    self.assertIn(c, body)

    def test_aligned_equations_keep_relation_column(self):
        from pdf2md.formulas import find_formulas
        from pdf2md.latex import to_latex
        chars = [char(c, 210 + i * 8, base) for base, text in
                 ((100, "x=y+1"), (118, "z=2x")) for i, c in enumerate(text)]
        expected = r"\begin{aligned}x & = y + 1 \\ z & = 2x\end{aligned}"
        self.assertEqual(to_latex(chars, []), expected)
        formulas = find_formulas(PageRaw(1, 595, 842, chars=chars), [])
        self.assertEqual(len(formulas), 1)
        self.assertEqual(formulas[0][5], expected)

    def test_multiline_does_not_guess_alignment_or_join_distant_rows(self):
        from pdf2md.formulas import find_formulas
        from pdf2md.latex import to_latex
        chars = [char(c, x + i * 8, base, font="CambriaMath") for x, base, text in
                 ((210, 100, "x=y+1"), (216, 118, "z=2x")) for i, c in enumerate(text)]
        self.assertIsNone(to_latex(chars, []))
        chars = [char(c, 210 + i * 8, base, font="CambriaMath") for base, text in
                 ((100, "x=y+1"), (160, "z=2x")) for i, c in enumerate(text)]
        self.assertIsNone(to_latex(chars, []))
        self.assertEqual(len(find_formulas(PageRaw(1, 595, 842, chars=chars), [])), 2)

    def test_seven_aligned_rows_keep_image_or_original_text(self):
        lhs = 'xyzuvwt'

        def draw(p):
            p.insert_text((72, 70), self.BEFORE, fontsize=11)
            for row, name in enumerate(lhs):
                baseline = 100 + row * 18
                p.insert_text((210, baseline), name, fontsize=12)
                p.insert_text((222, baseline), '=', fontsize=12)
                p.insert_text((237, baseline), f'y + {row + 1}', fontsize=12)
            p.insert_text((72, 250), self.AFTER, fontsize=11)

        md = self.build(draw)
        self.assertEqual(md.count('!['), 1)
        self.assertNotIn('$$', md)
        self.assertLess(md.index(self.BEFORE), md.index('!['))
        self.assertLess(md.index('!['), md.index(self.AFTER))
        plain = self.build(draw, images=False)
        self.assertNotIn('![', plain)
        self.assertNotIn('$$', plain)
        body = plain.split(self.BEFORE, 1)[1].split(self.AFTER, 1)[0]
        body = body.replace('\\\n', '')  # Markdown 硬换行不是新增的原文字符。
        self.assertEqual(''.join(body.split()), ''.join(f'{name}=y+{row + 1}' for row, name in enumerate(lhs)))

    def test_detached_vector_radical_is_not_dropped(self):
        from pdf2md.formulas import find_formulas
        raw = PageRaw(1, 595, 842)
        raw.chars = [char(c, 210 + i * 7, font="CambriaMath") for i, c in enumerate("x+y")]
        # 根号勾和被开方式之间有 2pt 留白，路径外框没有与文字框相交。
        raw.shapes = [Shape(200, 87, 208, 104, graphic=True)]
        formulas = find_formulas(raw, [])
        self.assertEqual(len(formulas), 1)
        self.assertEqual(formulas[0][0], 200)
        self.assertIsNone(formulas[0][5])

    def test_pdf_matrix_and_aligned_equations_keep_surrounding_prose(self):
        def draw(p):
            p.insert_text((72, 70), self.BEFORE, fontsize=11)
            p.insert_text((200, 132), "(", fontsize=34)
            p.insert_text((250, 132), ")", fontsize=34)
            for x, y, text in ((216, 117, "a"), (238, 117, "b"),
                               (216, 135, "c"), (238, 135, "d")):
                p.insert_text((x, y), text, fontsize=12)
            p.insert_text((170, 126), "A =", fontsize=12)
            # 单独定位左右两侧及关系符，模拟 Word/TeX 分别输出字形的 PDF。
            for y, lhs, rhs in ((180, "x", "y+1"), (198, "z", "2x")):
                p.insert_text((210, y), lhs, fontsize=12)
                p.insert_text((222, y), "=", fontsize=12)
                p.insert_text((237, y), rhs, fontsize=12)
            p.insert_text((72, 240), self.AFTER, fontsize=11)
        matrix = r"A = \begin{pmatrix}a & b \\ c & d\end{pmatrix}"
        aligned = r"\begin{aligned}x & = y + 1 \\ z & = 2x\end{aligned}"
        for images in (True, False):
            md = self.build(draw, images=images)
            self.assertIn(matrix, md)
            self.assertIn(aligned, md)
            self.assertLess(md.index(self.BEFORE), md.index(matrix))
            self.assertLess(md.index(matrix), md.index(aligned))
            self.assertLess(md.index(aligned), md.index(self.AFTER))
            self.assertNotIn("![", md)

    def test_pdf_incomplete_matrix_keeps_image_or_original_text(self):
        def draw(p):
            p.insert_text((200, 132), "[", fontsize=34)
            p.insert_text((250, 132), "]", fontsize=34)
            for x, y, text in ((216, 117, "a"), (238, 117, "b"), (216, 135, "c")):
                p.insert_text((x, y), text, fontsize=12)
        md = self.build(draw)
        self.assertIn("![", md)
        self.assertNotIn("$$", md)
        plain = self.build(draw, images=False)
        self.assertNotIn("$$", plain)
        self.assertNotIn("![", plain)
        for text in ("a", "b", "c"):
            self.assertIn(text, plain)

    def test_matrix_with_centered_expression_cells_and_nearby_text(self):
        from pdf2md.formulas import find_formulas
        from pdf2md.latex import to_latex
        chars = [Char("[", 200, 83, 206, 119, 105, 30, "Helvetica"),
                 *[char(c, 210 + i * 7, 96) for i, c in enumerate("a+b")],
                 char("c", 245, 96), char("d", 217, 114), char("e", 245, 114),
                 Char("]", 255, 83, 261, 119, 105, 30, "Helvetica")]
        self.assertEqual(to_latex(chars, []), r"\begin{bmatrix}a + b & c \\ d & e\end{bmatrix}")
        raw = PageRaw(1, 595, 842, chars=chars)
        table = Table(190, 70, 280, 130, [190, 280], [70, 130], [])
        self.assertEqual(find_formulas(raw, [table]), [])
        raw.chars += [char(c, 269 + i * 7, 105) for i, c in enumerate("and")]
        self.assertEqual(find_formulas(raw, []), [])

    def test_tall_fences_do_not_take_a_fraction_as_matrix(self):
        from pdf2md.latex import to_latex
        chars = [Char("(", 200, 83, 206, 119, 105, 30, "Helvetica"),
                 *[char(c, 210 + i * 7, 96) for i, c in enumerate("a+b")],
                 char("c", 217, 114), Char(")", 234, 83, 240, 119, 105, 30, "Helvetica")]
        self.assertEqual(to_latex(chars, [(208, 101, 232, 101)]),
                         r"\left(\frac{a + b}{c}\right)")

    def test_single_column_fence_stays_ambiguous(self):
        from pdf2md.formulas import find_formulas
        from pdf2md.latex import to_latex
        chars = [Char("(", 200, 83, 206, 119, 105, 30, "Helvetica"),
                 char("n", 210, 96), char("k", 210, 114),
                 Char(")", 220, 83, 226, 119, 105, 30, "Helvetica")]
        # 两行一列既可能是向量，也可能是组合数；不能擅自选一种语义。
        self.assertIsNone(to_latex(chars, []))
        formulas = find_formulas(PageRaw(1, 595, 842, chars=chars), [])
        self.assertEqual(len(formulas), 1)
        self.assertIsNone(formulas[0][5])

    def test_tall_fences_do_not_take_a_superscript_as_a_new_row(self):
        from pdf2md.latex import to_latex
        chars = [Char("(", 200, 83, 206, 119, 105, 30, "Helvetica"),
                 char("x", 210, 105), char("2", 217, 97, 8),
                 Char(")", 226, 83, 232, 119, 105, 30, "Helvetica")]
        self.assertEqual(to_latex(chars, []), r"\left(x^{2}\right)")


if __name__ == "__main__":
    unittest.main()
