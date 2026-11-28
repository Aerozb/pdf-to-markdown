"""图片应保留在所属表格格子里，不能在导出时静默丢弃。"""
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import pymupdf
from pdf2md import convert


class TableImagesTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="pdf2md-table-images-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def picture(self, color=(20,100,200)):
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0,0,100,60), False)
        pix.set_rect(pix.irect, color)
        return pix.tobytes('png')

    def run_doc(self, doc, rel='assets'):
        path = self.root/'sample.pdf'
        doc.save(path)
        doc.close()
        return convert(path, self.root/'assets', rel, ocr=False)

    def test_image_only_cell_is_preserved_in_pipe_table(self):
        doc = pymupdf.open()
        p = doc.new_page()
        xs, ys = [50,180,360], [100,130,260,290]
        for x in xs:
            p.draw_line((x,ys[0]), (x,ys[-1]))
        for y in ys:
            p.draw_line((xs[0],y), (xs[-1],y))
        for x,y,text in ((55,120,'名称'),(185,120,'示意图'),(55,170,'alpha'),(55,280,'tail'),(185,280,'说明')):
            p.insert_text((x,y), text, fontname='china-s', fontsize=10)
        p.insert_image((200,150,340,230), stream=self.picture())
        md = self.run_doc(doc)
        row = next(line for line in md.splitlines() if 'alpha' in line)
        self.assertIn('![', row)
        self.assertEqual(md.count('!['), 1)
        self.assertEqual(len(list((self.root/'assets').iterdir())), 1)

    def test_image_in_merged_cell_uses_html(self):
        doc = pymupdf.open()
        p = doc.new_page()
        xs, ys = [50,150,250,400], [100,130,250,280]
        for y in ys:
            p.draw_line((xs[0],y), (xs[-1],y))
        for x in (50,150,400):
            p.draw_line((x,ys[0]), (x,ys[-1]))
        p.draw_line((250,100),(250,130))
        p.draw_line((250,250),(250,280))
        for x,y,text in ((55,120,'名称'),(155,120,'类型'),(255,120,'说明'),(55,170,'alpha'),
                         (155,150,'示意'),(55,270,'tail'),(155,270,'数值'),(255,270,'备注')):
            p.insert_text((x,y), text, fontname='china-s', fontsize=10)
        p.insert_image((270,160,380,230), stream=self.picture())
        md = self.run_doc(doc)
        self.assertIn('<table>', md)
        self.assertIn('<img ', md)
        self.assertIn('colspan="2"', md)
        self.assertNotIn('![', md)

    def test_asset_link_escapes_spaces_parentheses_and_hash(self):
        doc = pymupdf.open()
        doc.new_page().insert_image((50,100,250,220), stream=self.picture())
        md = self.run_doc(doc, 'images (v1)#1')
        self.assertIn('(images%20%28v1%29%231/', md)

    def merged_doc(self, vertical=False):
        doc = pymupdf.open()
        p = doc.new_page()
        xs, ys = [50,150,250,400], [100,130,210,290,320]
        for x in (50,150,400):
            p.draw_line((x,100),(x,320))
        for y in (100,130,290,320):
            p.draw_line((50,y),(400,y))
        p.draw_line((50,210),(150 if vertical else 400,210))
        if vertical:
            p.draw_line((250,100),(250,320))
        else:
            p.draw_line((250,100),(250,130))
            p.draw_line((250,210),(250,320))
        for x,y,t in ((55,120,'名称'),(155,120,'类型'),(255,120,'说明'),
                      (55,170,'alpha'),(55,250,'beta'),(55,310,'tail'),
                      (155,310,'one'),(255,310,'two')):
            p.insert_text((x,y),t,fontname='china-s',fontsize=10)
        return doc,p

    def test_image_only_horizontal_merged_cell(self):
        doc,p = self.merged_doc()
        p.insert_image((170,145,380,195),stream=self.picture(),keep_proportion=False)
        md = self.run_doc(doc)
        self.assertRegex(md, r'<td colspan="2"><img [^>]+></td>')
        self.assertNotIn('![',md)

    def test_image_only_vertical_merged_cell(self):
        doc,p = self.merged_doc(vertical=True)
        p.insert_image((160,150,240,270),stream=self.picture(),keep_proportion=False)
        md = self.run_doc(doc)
        self.assertRegex(md, r'<td rowspan="2"><img [^>]+></td>')
        self.assertNotIn('![',md)

    def test_side_by_side_images_share_visual_line_in_left_to_right_order(self):
        doc,p = self.merged_doc()
        p.insert_image((160,151,245,195),stream=self.picture((255,0,0)),keep_proportion=False)
        p.insert_image((265,150,350,194),stream=self.picture((0,0,255)),keep_proportion=False)
        md = self.run_doc(doc)
        cell = re.search(r'<td colspan="2">(.*?)</td>',md)
        self.assertIsNotNone(cell,md)
        self.assertNotIn('<br>',cell[1])
        names = re.findall(r'<img src="assets/([^"]+)"',cell[1])
        self.assertEqual(len(names),2)
        colors = [pymupdf.Pixmap(str(self.root/'assets'/n)).pixel(0,0) for n in names]
        self.assertEqual(colors,[(255,0,0),(0,0,255)])

    def test_table_screenshot_quote_stays_in_its_cell(self):
        doc,p = self.merged_doc()
        p.insert_image((170,145,380,195),stream=self.picture(),keep_proportion=False)
        path = self.root/'quote.pdf'
        doc.save(path)
        doc.close()
        with patch('pdf2md.shots.engine',return_value=object()), patch(
                'pdf2md.shots.read',return_value=('preview','long searchable text\n<second> | line')):
            md = convert(path,self.root/'assets','assets',screenshot_ocr=True)
        cell = re.search(r'<td colspan="2">(.*?)</td>',md)
        self.assertIsNotNone(cell,md)
        self.assertIn('<img ',cell[1])
        self.assertIn('<blockquote>long searchable text<br>&lt;second&gt; | line</blockquote>',cell[1])
        self.assertEqual(md.count('long searchable text'),1)


if __name__ == '__main__':
    unittest.main()
