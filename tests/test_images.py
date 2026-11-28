"""嵌入图导出回归：原始像素、透明度、遮挡、背景与阅读顺序。"""
from pathlib import Path
import tempfile
import unittest

import pymupdf

from pdf2md import convert


def picture(width=800, height=400, color=(0.2, 0.5, 0.8)):
    with pymupdf.open() as doc:
        page = doc.new_page(width=width, height=height)
        page.draw_rect(page.rect, color=color, fill=color)
        page.insert_text((20, 60), "Screenshot sample", fontsize=30)
        return page.get_pixmap().tobytes("png")


class ImagesTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="pdf2md-images-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def run_doc(self, doc, **kwargs):
        path = self.root / "test.pdf"
        doc.save(path)
        doc.close()
        return convert(path, self.root / "assets", "assets", **kwargs)

    def test_original_pixels_preserved(self):
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_image(pymupdf.Rect(50, 100, 250, 200), stream=picture())
        md = self.run_doc(doc)
        self.assertEqual(md.count("!["), 1)
        asset = next((self.root / "assets").iterdir())
        pix = pymupdf.Pixmap(str(asset))
        self.assertEqual((pix.width, pix.height), (800, 400))

    def test_background_does_not_duplicate_titles(self):
        doc = pymupdf.open()
        bg = picture(600, 800)
        for title in ("First title", "Second title"):
            page = doc.new_page(width=600, height=800)
            page.insert_image(page.rect, stream=bg)
            page.insert_text((40, 150), title, fontsize=24)
        md = self.run_doc(doc)
        self.assertNotIn("![", md)
        self.assertIn("First title", md)
        self.assertIn("Second title", md)

    def test_disabled_scan_ocr_keeps_page_image(self):
        doc = pymupdf.open()
        page = doc.new_page(width=600, height=800)
        page.insert_image(page.rect, stream=picture(600, 800))
        self.assertIn("![", self.run_doc(doc, ocr=False))

    def test_repeated_body_images_are_not_decoration(self):
        for rect in ((50,150,350,300), (200,350,260,390)):
            with self.subTest(rect=rect):
                doc = pymupdf.open()
                data = picture()
                for i in range(4):
                    page = doc.new_page(width=600, height=800)
                    page.insert_text((50,80), f"Example {i}")
                    page.insert_image(pymupdf.Rect(rect), stream=data)
                self.assertEqual(self.run_doc(doc).count("!["), 4)

    def test_repeated_header_logo_is_decoration(self):
        doc = pymupdf.open()
        data = picture()
        for i in range(4):
            page = doc.new_page(width=600, height=800)
            page.insert_text((50,160), f"Example {i}")
            page.insert_image(pymupdf.Rect(40,30,120,70), stream=data)
        self.assertNotIn("![", self.run_doc(doc))

    def test_repeated_small_corner_logo_is_decoration(self):
        doc = pymupdf.open()
        data = picture(100,110)
        for i in range(4):
            page = doc.new_page(width=960,height=540)
            page.insert_text((160,160),f"Example {i}")
            page.insert_image((20,12,117,122),stream=data,keep_proportion=False)
        self.assertNotIn("![",self.run_doc(doc))

    def test_near_zero_clipped_strip_is_not_an_empty_illustration(self):
        doc = pymupdf.open()
        page = doc.new_page(width=400,height=400)
        page.insert_text((50,60),"Visible text")
        page.insert_image((50,100,250,200),stream=picture())
        stream = page.get_contents()[-1]
        doc.update_stream(stream,b"q 50 299.997 200 .003 re W n\n"+doc.xref_stream(stream)+b"\nQ")
        self.assertNotIn("![",self.run_doc(doc,ocr=False))

    def test_large_illustration_with_overlay_is_kept(self):
        doc = pymupdf.open()
        page = doc.new_page(width=600, height=800)
        page.insert_image(pymupdf.Rect(20,100,580,700), stream=picture(560,600))
        page.insert_text((50,150), "Important label", fontsize=16)
        md = self.run_doc(doc)
        self.assertEqual(md.count("!["), 1)
        self.assertIn("Important label", md)

    def test_internal_clip_does_not_reveal_hidden_pixels(self):
        doc = pymupdf.open()
        page = doc.new_page(width=400, height=400)
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0,0,200,100), False)
        pix.set_rect(pymupdf.IRect(0,0,100,100), (255,0,0))
        pix.set_rect(pymupdf.IRect(100,0,200,100), (0,0,255))
        page.insert_image((50,100,250,200), stream=pix.tobytes("png"))
        stream = page.get_contents()[-1]
        doc.update_stream(stream, b"q 50 200 100 100 re W n\n" + doc.xref_stream(stream) + b"\nQ")
        md = self.run_doc(doc, ocr=False)
        self.assertEqual(md.count("!["), 1)
        got = pymupdf.Pixmap(str(next((self.root/'assets').iterdir())))
        self.assertEqual(got.pixel(got.width//4,got.height//2)[:3], (255,0,0))
        self.assertEqual(got.pixel(3*got.width//4,got.height//2)[:3], (255,255,255))

    def test_later_white_cover_does_not_reveal_hidden_pixels(self):
        doc = pymupdf.open()
        page = doc.new_page(width=400, height=400)
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0,0,200,100), False)
        pix.set_rect(pix.irect, (0,0,255))
        page.insert_image((50,100,250,200), stream=pix.tobytes('png'))
        page.draw_rect((150,100,250,200), fill=(1,1,1), color=None)
        self.run_doc(doc, ocr=False)
        got = pymupdf.Pixmap(str(next((self.root/'assets').iterdir())))
        self.assertEqual(got.pixel(got.width//4,got.height//2)[:3], (0,0,255))
        self.assertEqual(got.pixel(3*got.width//4,got.height//2)[:3], (255,255,255))

    def test_clipped_high_resolution_image_keeps_native_detail(self):
        doc = pymupdf.open()
        page = doc.new_page(width=400,height=400)
        page.insert_image((50,100,250,200),stream=picture(1200,600))
        stream = page.get_contents()[-1]
        doc.update_stream(stream,b"q 50.4 200.4 199.2 99.2 re W n\n"+doc.xref_stream(stream)+b"\nQ")
        self.run_doc(doc,ocr=False)
        got = pymupdf.Pixmap(str(next((self.root/'assets').iterdir())))
        self.assertGreaterEqual(got.width,1200)
        self.assertGreaterEqual(got.height,600)
        self.assertEqual(got.pixel(0,0)[:3],(255,255,255))

    def test_composite_resolution_has_bounded_pixel_budget(self):
        from pdf2md.images import _render_scale
        from pdf2md.model import Img
        box = pymupdf.Rect(0,0,1000,1000)
        im = Img(*box,0,transform=(1000,0,0,1000,0,0),pixel_width=100000,pixel_height=100000)
        scale = _render_scale([im],box)
        self.assertLessEqual((box.width*scale+1)*(box.height*scale+1),16_000_000)
        wide = pymupdf.Rect(0,0,10000,10)
        scale = _render_scale([im],wide)
        self.assertLessEqual(wide.width*scale+1,8192)

    def test_same_rgb_different_masks_keep_distinct_appearance(self):
        doc = pymupdf.open()
        page = doc.new_page(width=400, height=400)
        for box, vertical in (((30,100,150,220),True), ((220,100,340,220),False)):
            xref = doc.get_new_xref()
            doc.update_object(xref, '<< /Type /XObject /Subtype /Image /Width 120 /Height 120 /ColorSpace /DeviceRGB /BitsPerComponent 8 >>')
            doc.update_stream(xref, bytes([0,0,255])*120*120)
            mask = doc.get_new_xref()
            doc.update_object(mask, '<< /Type /XObject /Subtype /Image /Width 120 /Height 120 /ColorSpace /DeviceGray /BitsPerComponent 8 >>')
            samples = (bytes([255])*60+bytes([0])*60)*120 if vertical else bytes([255])*7200+bytes([0])*7200
            doc.update_stream(mask, samples)
            doc.xref_set_key(xref, 'SMask', f'{mask} 0 R')
            page.insert_image(box, xref=xref)
        md = self.run_doc(doc, ocr=False)
        self.assertEqual(md.count("!["), 2)
        files = sorted((self.root/'assets').iterdir())
        self.assertEqual(len(files), 2)
        a, b = (pymupdf.Pixmap(str(f)) for f in files)
        self.assertEqual(a.pixel(a.width//4,3*a.height//4)[:3], (0,0,255))
        transparent = b.pixel(b.width//4,3*b.height//4)
        self.assertTrue(transparent[:3] == (255,255,255) or (b.alpha and transparent[-1] == 0), transparent)

    def test_rotated_page_keeps_text_and_image_outside_rotated_width(self):
        doc = pymupdf.open()
        page = doc.new_page(width=600, height=400)
        page.insert_text((450,60), "Rotated content", fontsize=12)
        page.insert_image((450,100,550,200), stream=picture(100,100))
        page.set_rotation(90)
        md = self.run_doc(doc, ocr=False)
        self.assertIn("Rotated content", md)
        self.assertEqual(md.count("!["), 1)
        with pymupdf.open(self.root/'test.pdf') as saved:
            self.assertEqual(saved[0].rotation, 90)

    def test_translucent_image_omitted_by_textpage_is_kept(self):
        for alpha in (0.25, 0.75):
            with self.subTest(alpha=alpha):
                doc = pymupdf.open()
                page = doc.new_page(width=400, height=400)
                pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0,0,120,120), False)
                pix.set_rect(pix.irect, (255,0,0))
                page.insert_image((50,100,170,220), stream=pix.tobytes('png'))
                gs = doc.get_new_xref()
                doc.update_object(gs, f'<< /Type /ExtGState /ca {alpha} >>')
                resources = int(doc.xref_get_key(page.xref, 'Resources')[1].split()[0])
                doc.xref_set_key(resources, 'ExtGState', f'<< /Fade {gs} 0 R >>')
                stream = page.get_contents()[-1]
                doc.update_stream(stream, b'q /Fade gs\n' + doc.xref_stream(stream) + b'\nQ')
                self.assertEqual(self.run_doc(doc, ocr=False).count('!['), 1)
                got = pymupdf.Pixmap(str(next((self.root/'assets').iterdir())))
                color = got.pixel(got.width//2,got.height//2)[:3]
                self.assertEqual(color[0], 255)
                self.assertTrue(abs(color[1]-255*(1-alpha)) < 2 and color[1] == color[2], color)

    def test_overlapping_screenshots_export_one_composite(self):
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_image(pymupdf.Rect(50, 100, 250, 200), stream=picture())
        page.insert_image(pymupdf.Rect(150, 150, 350, 250), stream=picture(color=(0.8, 0.3, 0.2)))
        self.assertEqual(self.run_doc(doc).count("!["), 1)

    def test_separate_figures_stay_separate(self):
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_image(pymupdf.Rect(50, 100, 250, 200), stream=picture())
        page.insert_image(pymupdf.Rect(300, 100, 500, 200), stream=picture(color=(0.8, 0.3, 0.2)))
        self.assertEqual(self.run_doc(doc).count("!["), 2)

    def test_transparent_image_keeps_soft_mask(self):
        with pymupdf.open() as source:
            p = source.new_page(width=300, height=200)
            p.draw_circle((150, 100), 60, fill=(1, 0, 0), color=None)
            png = p.get_pixmap(alpha=True).tobytes("png")
        doc = pymupdf.open()
        doc.new_page().insert_image(pymupdf.Rect(50, 80, 350, 280), stream=png)
        self.run_doc(doc)
        pix = pymupdf.Pixmap(str(next((self.root / "assets").iterdir())))
        self.assertTrue(pix.alpha)
        self.assertEqual(pix.pixel(0, 0)[-1], 0)
        self.assertEqual(pix.pixel(150, 100)[-1], 255)

    def test_rotated_image_keeps_visible_orientation(self):
        doc = pymupdf.open()
        doc.new_page().insert_image(pymupdf.Rect(50, 80, 150, 280), stream=picture(), rotate=90)
        self.run_doc(doc)
        pix = pymupdf.Pixmap(str(next((self.root / "assets").iterdir())))
        self.assertGreater(pix.height, pix.width)

    def test_same_source_with_two_rotations_is_not_reused(self):
        doc = pymupdf.open()
        page = doc.new_page()
        xref = page.insert_image(pymupdf.Rect(50, 80, 250, 180), stream=picture())
        page.insert_image(pymupdf.Rect(350, 80, 450, 280), xref=xref, rotate=90)
        self.assertEqual(self.run_doc(doc).count("!["), 2)
        self.assertEqual(len(list((self.root / "assets").iterdir())), 2)

    def test_image_order_is_left_to_right_for_same_row(self):
        from pdf2md.blocks import Blk
        from pdf2md.convert import _order_images
        right = Blk("image", 1, 100, 200, 300, x1=400)
        left = Blk("image", 1, 101, 201, 50, x1=150)
        page = [right, left]
        _order_images(page)
        self.assertEqual(page, [left, right])

    def test_vector_labels_join_within_their_boxes(self):
        from pdf2md.extract import PageRaw
        from pdf2md.figures import _labels
        from pdf2md.model import Box, Char
        raw = PageRaw(1, 300, 300)
        raw.boxes = [Box(20, 40, 80, 140), Box(120, 40, 180, 140)]
        for x, text in ((30, "示例标签"), (130, "另一标签")):
            for i, char in enumerate(text):
                raw.chars.append(Char(char, x, 50+i*15, x+10, 60+i*15, 60+i*15, 10, "test"))
        self.assertEqual(_labels(raw, (10,30,190,150)), "示例标签 另一标签")

    def test_vector_labels_join_inside_segmented_outline(self):
        from pdf2md.extract import extract_page
        from pdf2md.figures import _labels
        with pymupdf.open() as doc:
            page = doc.new_page(width=300, height=220)
            page.draw_rect((10,30,230,150), color=(0,0,0))
            for x, words in ((20, ("Alpha", "one")), (140, ("Beta", "two"))):
                # 导出器可能用几十条短线画框，而没有矩形或圆角矩形操作。
                corners = [(x, 40), (x+80, 40), (x+80, 140), (x, 140), (x, 40)]
                points = [(a[0]+(b[0]-a[0])*i/12, a[1]+(b[1]-a[1])*i/12)
                          for a, b in zip(corners, corners[1:]) for i in range(12)]
                points.append(corners[-1])
                page.draw_polyline(points, color=(0, 0, 0))
                for y, word in zip((70, 95), words):
                    page.insert_text((x+10, y), word, fontsize=10)
            raw = extract_page(page, 1)
        self.assertEqual(raw.boxes, [])
        self.assertEqual(sum(s.frame for s in raw.shapes), 3)
        self.assertEqual(_labels(raw, (10,30,230,150)), "Alpha one Beta two")

    def test_open_or_crossed_paths_do_not_group_labels(self):
        from pdf2md.extract import extract_page
        from pdf2md.figures import _labels
        for close, diagonal in ((False, False), (True, True)):
            with self.subTest(close=close, diagonal=diagonal), pymupdf.open() as doc:
                page = doc.new_page(width=300, height=220)
                shape = page.new_shape()
                shape.draw_polyline([(20,40), (220,40), (220,140), (20,140)])
                if diagonal:
                    shape.draw_line((20,40), (220,140))
                shape.finish(color=(0,0,0), closePath=close)
                shape.commit()
                for x, words in ((30, ("Alpha", "one")), (150, ("Beta", "two"))):
                    for y, word in zip((70,95), words):
                        page.insert_text((x,y), word, fontsize=10)
                raw = extract_page(page, 1)
                self.assertFalse(any(s.frame for s in raw.shapes))
                self.assertEqual(_labels(raw, (10,30,230,150)), "Alpha Beta one two")

    def test_corner_marks_and_clipped_outline_are_not_label_frames(self):
        from pdf2md.extract import extract_page
        with pymupdf.open() as doc:
            page = doc.new_page(width=300, height=220)
            shape = page.new_shape()
            for x, y, dx, dy in ((20,40,1,1), (220,40,-1,1), (20,140,1,-1), (220,140,-1,-1)):
                shape.draw_polyline([(x+dx*8,y), (x,y), (x,y+dy*8)])
            shape.finish(color=(0,0,0), closePath=False)
            shape.commit()
            page.draw_rect((-30,160,100,210), color=(0,0,0))
            raw = extract_page(page, 1)
            self.assertFalse(any(s.frame for s in raw.shapes))
            self.assertEqual(raw.boxes, [])


if __name__ == "__main__":
    unittest.main()
