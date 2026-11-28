"""回归测试：用 PyMuPDF 现场画出几种典型版面，转换后核对 Markdown。

测试 PDF 全部在临时目录里生成、用完删除，不依赖任何真实文档。
运行：python -m unittest discover -s tests
"""
from __future__ import annotations

import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pdf2md import convert  # noqa: E402

CJK = "china-s"


def grid(page, x: list[float], y: list[float], cells: list[list[str]], size: float = 9) -> None:
    """画一张全框线表格，cells[行][列] 写在格子里。"""
    for yy in y:
        page.draw_line((x[0], yy), (x[-1], yy), width=0.6)
    for xx in x:
        page.draw_line((xx, y[0]), (xx, y[-1]), width=0.6)
    for r, row in enumerate(cells):
        for c, text in enumerate(row):
            if text:
                page.insert_text((x[c] + 4, y[r] + (y[r + 1] - y[r]) / 2 + size / 3), text,
                                 fontname=CJK, fontsize=size)


class Pdf2MdTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp(prefix="pdf2md-test-"))

    def tearDown(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)

    def build(self, draw) -> str:
        doc = pymupdf.open()
        draw(doc)
        path = self.dir / "t.pdf"
        doc.save(path)
        doc.close()
        return convert(path, self.dir / "t.assets", "t.assets")

    def test_headings_paragraphs_lists(self) -> None:
        def draw(doc):
            p = doc.new_page()
            p.insert_text((72, 80), "接口说明文档", fontname=CJK, fontsize=20)
            p.insert_text((72, 120), "1. 概述", fontname=CJK, fontsize=14)
            # 第一段写满一行后折行，第二行没写满
            p.insert_text((72, 150), "本" * 45, fontname=CJK, fontsize=10)
            p.insert_text((72, 165), "文档描述了接口的调用方式。", fontname=CJK, fontsize=10)
            p.insert_text((72, 195), "第二段另起。", fontname=CJK, fontsize=10)
            p.insert_text((72, 225), "1. 第一项", fontname=CJK, fontsize=10)
            p.insert_text((72, 240), "2. 第二项", fontname=CJK, fontsize=10)
            p.insert_text((72, 270), "2. 使用方法", fontname=CJK, fontsize=14)
            p.insert_text((72, 300), "说明文字。", fontname=CJK, fontsize=10)
        md = self.build(draw)
        self.assertIn("# 接口说明文档\n", md)
        self.assertIn("## 1. 概述\n", md)
        self.assertIn("## 2. 使用方法\n", md)
        # 软折行接成一段，没有 \ 硬换行；两段之间空一行
        self.assertIn("本" * 45 + "文档描述了接口的调用方式。\n\n第二段另起。", md)
        self.assertIn("1. 第一项\n2. 第二项", md)

    def test_ruled_table(self) -> None:
        def draw(doc):
            p = doc.new_page()
            p.insert_text((72, 80), "参数列表：", fontname=CJK, fontsize=10)
            grid(p, [72, 172, 272, 472], [100, 125, 150, 175],
                 [["名称", "类型", "说明"], ["appId", "字符串", "应用编号"],
                  ["timestamp", "字符串", "时间戳"]])
        md = self.build(draw)
        self.assertRegex(md, r"\| 名称 +\| 类型 +\| 说明 +\|")
        self.assertRegex(md, r"\| appId +\| 字符串 +\| 应用编号 +\|")
        self.assertRegex(md, r"\| timestamp +\| 字符串 +\| 时间戳 +\|")
        self.assertNotIn("<table>", md)

    def test_table_continues_on_next_page(self) -> None:
        def draw(doc):
            p = doc.new_page()
            p.insert_text((72, 80), "字段：", fontname=CJK, fontsize=10)
            ys = [700 + 25 * i for i in range(5)]
            grid(p, [72, 172, 272, 472], ys,
                 [["名称", "类型", "说明"], ["a1", "字符串", "甲"], ["a2", "字符串", "乙"],
                  ["a3", "字符串", "丙"]])
            q = doc.new_page()
            grid(q, [72, 172, 272, 472], [40, 65, 90],
                 [["a4", "数字型", "丁"], ["a5", "数字型", "戊"]])
            q.insert_text((72, 130), "表后正文。", fontname=CJK, fontsize=10)
        md = self.build(draw)
        # 两页合成一张表，表头只出现一次
        self.assertEqual(md.count("| 名称"), 1)
        table = md[md.index("| 名称"):md.index("表后正文")]
        for name in ("a1", "a2", "a3", "a4", "a5"):
            self.assertIn(f"| {name} ", table)

    def test_merged_cell_uses_html(self) -> None:
        def draw(doc):
            p = doc.new_page()
            x, y = [72, 172, 272, 472], [100, 125, 150, 175]
            for yy in y:
                p.draw_line((x[0], yy), (x[-1], yy), width=0.6)
            for xx in (x[0], x[-1]):
                p.draw_line((xx, y[0]), (xx, y[-1]), width=0.6)
            # 中间两条竖线在第二行断开：第二行前两格横向合并
            for xx in x[1:3]:
                p.draw_line((xx, y[0]), (xx, y[1]), width=0.6)
                p.draw_line((xx, y[2]), (xx, y[3]), width=0.6)
            p.draw_line((x[2], y[1]), (x[2], y[2]), width=0.6)
            for r, row in enumerate([["名称", "类型", "说明"], ["合并的一格", "", "备注一"],
                                     ["b", "字符串", "备注二"]]):
                for c, t in enumerate(row):
                    if t:
                        p.insert_text((x[c] + 4, y[r] + 16), t, fontname=CJK, fontsize=9)
        md = self.build(draw)
        self.assertIn("<table>", md)
        self.assertIn('<td colspan="2">合并的一格</td>', md)

    def test_code_block_and_escape(self) -> None:
        def draw(doc):
            p = doc.new_page()
            p.insert_text((72, 80), "示例报文：", fontname=CJK, fontsize=10)
            for i, ln in enumerate(['{', '    "code": "0000",', '    "msg": "a*b_c"', '}']):
                p.insert_text((72, 100 + 12 * i), ln, fontname="cour", fontsize=9)
            p.insert_text((72, 180), "星号*不是强调，[方括号]照原样。", fontname=CJK, fontsize=10)
        md = self.build(draw)
        self.assertIn('```json\n{\n    "code": "0000",\n    "msg": "a*b_c"\n}\n```', md)
        self.assertIn(r"星号\*不是强调，\[方括号\]照原样。", md)

    def test_repeated_header_footer_dropped(self) -> None:
        def draw(doc):
            for i in range(4):
                p = doc.new_page()
                p.insert_text((72, 30), "某某公司内部文档", fontname=CJK, fontsize=8)
                p.insert_text((72, 100), f"第{i + 1}页的正文。", fontname=CJK, fontsize=10)
                p.insert_text((290, 820), str(i + 1), fontname="helv", fontsize=8)
        md = self.build(draw)
        self.assertNotIn("某某公司内部文档", md)
        for i in range(4):
            self.assertIn(f"第{i + 1}页的正文。", md)
        self.assertNotRegex(md, r"(?m)^\d$")

    def test_vector_figure_rendered_as_image(self) -> None:
        def draw(doc):
            p = doc.new_page()
            p.insert_text((72, 80), "流程如下：", fontname=CJK, fontsize=10)
            # 两个圆角框之间画一条带箭头的连线，框里写标签
            for x0, label in ((72, "下单"), (272, "支付")):
                p.draw_rect((x0, 120, x0 + 100, 170), color=(0.2, 0.4, 0.8), width=1, radius=0.2)
                p.insert_text((x0 + 36, 150), label, fontname=CJK, fontsize=10)
            p.draw_line((172, 145), (268, 145), width=1)
            p.draw_polyline([(260, 140), (268, 145), (260, 150)], width=1)
            p.draw_circle((372, 240), 30, color=(0.8, 0.2, 0.2), width=1)
            p.draw_line((322, 170), (360, 212), width=1)
            p.insert_text((356, 244), "完成", fontname=CJK, fontsize=10)
            p.insert_text((72, 320), "图后正文。", fontname=CJK, fontsize=10)
        md = self.build(draw)
        m = re.search(r"!\[([^\]]*)\]\(t\.assets/(p001-fig1\.png)\)", md)
        self.assertIsNotNone(m, md)
        # 图里的标签进替代文字，不再散落成正文段落
        self.assertEqual(m.group(1), "下单 支付 完成")
        self.assertTrue((self.dir / "t.assets" / m.group(2)).is_file())
        self.assertNotRegex(md, r"(?m)^(下单|支付|完成)")
        self.assertLess(md.index("流程如下："), m.start())
        self.assertLess(m.start(), md.index("图后正文。"))


if __name__ == "__main__":
    unittest.main()
