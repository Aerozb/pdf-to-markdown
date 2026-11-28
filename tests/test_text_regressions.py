"""文字排版回归：全部使用合成字形或现场生成的 PDF。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pdf2md.blocks import Blk, Ctx, _mono_runs, _soft, page_blocks
from pdf2md.extract import PageRaw
from pdf2md.inline import render
from pdf2md.layout import _Grid, _head_rows
from pdf2md.model import Char, Line, Seg, Table, Cell
from pdf2md.render import block_md, to_markdown
from pdf2md.rows import Row, drop_edges
from pdf2md.tables_md import _md_cell, cell_chars


def row(text, x=40, y=100, page=1, size=10, **style):
    chars, end = [], x
    for c in text:
        width = size if ord(c) > 255 else size / 2
        chars.append(Char(c, end, y, end + width, y + size, y + size, size, 'test', **style))
        end += width
    return Row(chars, page, x, y, end, y + size, size)


def line(r):
    return Line(r.chars, r.x0, r.y0, r.x1, r.y1, r.y1, r.size)


class TextRegressions(unittest.TestCase):
    def test_emphasis_with_adjacent_punctuation(self):
        chars = row('业务标签：', bold=True).chars + row('普通说明').chars
        self.assertEqual(render(chars), '**业务标签**：普通说明')

    def test_nested_styles_keep_punctuation_outside(self):
        self.assertEqual(render(row('重点：', bold=True, italic=True).chars), '***重点***：')

    def test_bare_url_keeps_cjk_punctuation_outside(self):
        self.assertEqual(render(row('地址https://example.com/a?q=x。继续').chars),
                         '地址<https://example.com/a?q=x>。继续')

    def test_literal_dollar_is_escaped(self):
        self.assertEqual(render(row('价格$10').chars), r'价格\$10')

    def test_nested_cell_leading_spaces_survive(self):
        chars = cell_chars([line(row('   child'))], 160, preserve_indent=True)
        self.assertEqual(_md_cell(chars), '&nbsp;&nbsp;&nbsp;child')

    def test_cjk_fallback_can_start_code_run(self):
        a, b = row('"key": "中文",', mono=True), row('}', y=115, mono=True)
        for c in a.chars:
            if c.c in '中文': c.mono = False
        self.assertEqual(len(_mono_runs([a, b])), 1)
        self.assertEqual(len(_mono_runs([a, b])[0]), 2)

    def test_mixed_inline_monospace(self):
        a = row('格式：value')
        for c in a.chars[3:]: c.mono = True
        raw = PageRaw(1, 600, 800, a.chars)
        blocks = page_blocks([a], raw, [], Ctx(10, {}, {1:560}))
        self.assertEqual(block_md(blocks[0]), '格式：`value`')

    def test_short_table_header(self):
        chars = row('名称类型说明', y=5).chars + row('a1', y=25).chars
        self.assertEqual(_head_rows(chars, [35, 55, 70, 150], [0,1,2,3], [0,1,2], [0,20,40]), 1)

    def test_table_header_survives_nearby_body_alignment(self):
        # 扫描字框的起点会抖动零点几 pt；数据行的起点不能在第一个表头字内部另划一栏。
        xs, ys = [40, 140, 240, 340, 440], [60, 85, 110, 135]
        labels = ['字段名称', '字段类型', '字段说明', '备注']
        for shift in (-0.4, 0.3, 0.5):
            with self.subTest(shift=shift):
                chars = [c for x, text in zip(xs, labels)
                         for c in row(text, x=x + 6.2, y=66, size=9).chars]
                for y in (91, 116):
                    for x, text in zip(xs, ['alpha', 'text', '普通正文', '可选值']):
                        chars.extend(row(text, x=x + 6.2 + shift, y=y, size=9).chars)
                segs = [Seg(True, xs[0], xs[-1], y, .5) for y in ys]
                segs += [Seg(False, ys[0], ys[-1], x, .5) for x in xs]
                tables = _Grid(PageRaw(1, 500, 300, chars=chars, segs=segs)).build()
                self.assertEqual(len(tables), 1)
                self.assertEqual([''.join(ln.text for ln in cell.lines)
                                  for cell in tables[0].header_cells], labels)
                self.assertTrue(all(cell.colspan == 1 for cell in tables[0].header_cells))

    def test_scanned_folded_headers_follow_ruled_cells(self):
        # 同一格内上下折行的词首和字号有扫描抖动，不能丢掉上半行或另分成一栏。
        xs, ys = [40, 110, 180, 250, 320], [60, 110, 135, 160]
        chars = []
        for x, top, bottom, dx in zip(xs, ['字段', '参数', '是否', '备'],
                                     ['名称', '类型', '必选', '注'], [0.4, 3.0, -1.0, 1.5]):
            chars += row(top, x=x + 8, y=67, size=8).chars
            chars += row(bottom, x=x + 8 + dx, y=87, size=8).chars
        for y in (115, 140):
            for x, text in zip(xs, ['alpha', 'text', 'yes', 'none']):
                chars += row(text, x=x + 8.2, y=y, size=8).chars
        segs = [Seg(True, xs[0], xs[-1], y, .5) for y in ys]
        segs += [Seg(False, ys[0], ys[-1], x, .5) for x in xs]
        tables = _Grid(PageRaw(1, 400, 300, chars=chars, segs=segs, scan=True)).build()
        self.assertEqual([''.join(ln.text for ln in cell.lines)
                          for cell in tables[0].header_cells], ['字段名称', '参数类型', '是否必选', '备注'])
        # 第一、二列只在表头合并，正文仍分栏，表头不能因正文竖线被拆开。
        merged_chars = [c for c in chars if c.cy >= 110 or c.cx >= 180]
        merged_chars += row('基本信息', x=60, y=78, size=8).chars
        for seg in segs:
            if not seg.horiz and seg.pos == 110:
                seg.a0 = 110
        merged = _Grid(PageRaw(1, 400, 300, chars=merged_chars, segs=segs, scan=True)).build()[0]
        self.assertEqual([(cell.col, cell.colspan, ''.join(ln.text for ln in cell.lines))
                          for cell in merged.header_cells],
                         [(0, 2, '基本信息'), (2, 1, '是否必选'), (3, 1, '备注')])

    def test_cell_enum_items_are_hard_lines(self):
        lines = [line(row('STATE_ONE first item', y=100)),
                 line(row('STATE_TWO second item', y=115)),
                 line(row('STATE_END last item', y=130))]
        self.assertEqual(_md_cell(cell_chars(lines, 145)).count('<br>'), 2)

    def test_cell_kinsoku_punctuation_travels_with_cjk(self):
        a, b = row('内容交'), row('易；完成', y=115)
        self.assertNotIn('<br>', _md_cell(cell_chars([line(a), line(b)], a.x1 + 16)))

    def test_hyphenated_cell_token(self):
        a, b = row('5-'), row('15', y=115)
        self.assertEqual(_md_cell(cell_chars([line(a), line(b)], a.x1 + 7)), '5-15')

    def test_wrapped_query_is_soft(self):
        a, b = row('说明 url?'), row('authorization=LONG_VALUE', y=115)
        self.assertTrue(_soft(a, b, a.x1 + 30))

    def test_hyphenated_paragraph_and_word_boundary(self):
        a, b, c = row('说明 OPEN-'), row('BODY-SIG', y=115), row('AppId=demo', y=130)
        region = (40,100,200,140)
        for r in (a,b,c): r.region = region
        block = Blk('para',1,100,rows=[a,b,c],breaks=[False,False])
        self.assertEqual(block_md(block), '说明 OPEN-BODY-SIG AppId=demo')

    def test_short_token_before_long_assignment_keeps_space(self):
        a, b = row('BODY-SIG'), row('AppId=' + 'a' * 120, y=115)
        a.region = b.region = (40,100,650,125)
        self.assertEqual(block_md(Blk('para',1,100,rows=[a,b],breaks=[False])),
                         'BODY-SIG AppId=' + 'a' * 120)

    def test_narrow_text_region_soft_wrap(self):
        a, b = row('内容' * 20), row('接续内容。', y=115)
        for r in (a,b): r.region = (40,100,a.x1,125)
        raw = PageRaw(1,960,540,a.chars + b.chars)
        blocks = page_blocks([a,b],raw,[],Ctx(10,{}, {1:900}))
        self.assertNotIn('\\\n', block_md(blocks[0]))

    def test_legend_lines_remain_separate(self):
        a, b = row('√：已有'), row('×：稍后', y=115)
        self.assertFalse(_soft(a,b,a.x1))

    def test_sparse_edge_page_numbers_removed(self):
        pages = [[row(str(i),y=950,page=i)] if i in (2,4,6) else [] for i in range(1,21)]
        drop_edges(pages,[1000]*20)
        self.assertFalse(any(pages))

    def test_chinese_numbered_list_marker(self):
        a = row('3、第三项')
        blocks=page_blocks([a],PageRaw(1,600,800,a.chars),[],Ctx(10,{}, {1:560}))
        self.assertEqual(block_md(blocks[0]), '3. 第三项')

    def test_literal_subparagraphs_stay_in_list(self):
        a = row('● 两种方式：', x=40)
        b = row('（1）第一种',x=55,y=125)
        c = row('具体说明',x=70,y=150)
        d = row('（2）第二种',x=55,y=175)
        tip = row('另起提示',x=40,y=225)
        b.lead = d.lead = 3
        c.lead = 6
        rs = [a,b,c,d,tip]
        raw=PageRaw(1,600,800,[ch for r in rs for ch in r.chars])
        md=to_markdown(page_blocks(rs,raw,[],Ctx(10,{}, {1:560})))
        self.assertIn('\n\n  （1）第一种\n\n    具体说明\n\n  （2）第二种',md)
        self.assertIn('\n\n另起提示',md)

    def test_math_block(self):
        self.assertEqual(block_md(Blk('math',1,100,md=r'\frac{a}{b}')), '$$\n\\frac{a}{b}\n$$')

    def test_page_end_orphan_header_requires_matching_next_table(self):
        from pdf2md.convert import _drop_orphan_headers
        a, b = row('名称', y=900, bold=True), row('说明', x=100, y=900, bold=True)
        first = PageRaw(1, 600, 1000, a.chars + b.chars,
                        segs=[Seg(True, 40, 160, 915)])
        head = [Cell(0, 0, lines=[line(row('名称', y=50))]),
                Cell(0, 1, lines=[line(row('说明', x=100, y=50))])]
        table = Table(40, 80, 160, 120, [40,100,160], [80,120], [],
                      header_rows=1, header_cells=head, header_h=30)
        pages = [[a,b], []]
        _drop_orphan_headers([first,PageRaw(2,600,1000)], [[],[table]], pages)
        self.assertEqual(pages[0], [])
        other = row('不同的正文', y=900, bold=True)
        pages = [[other], []]
        _drop_orphan_headers([first,PageRaw(2,600,1000)], [[],[table]], pages)
        self.assertEqual(pages[0], [other])

    def test_cross_page_item_uses_next_word_width(self):
        from pdf2md.convert import _continues
        a, b = row('前一页写到这里'), row('continuation',y=40,page=2)
        previous=Blk('item',1,100,rows=[a],text_x=a.x0)
        nxt=Blk('para',2,40,rows=[b])
        self.assertTrue(_continues(previous,nxt,Ctx(10,{}, {1:a.x1+30})))
        self.assertFalse(_continues(previous,nxt,Ctx(10,{}, {1:a.x1+150})))


if __name__ == '__main__':
    unittest.main()
