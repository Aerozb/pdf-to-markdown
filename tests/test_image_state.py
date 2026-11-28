"""通过最终导出的像素与尺寸核验裁剪、透明状态和继承资源，样本全部现场构造。"""
from pathlib import Path
import re
import tempfile
import unittest

import pymupdf

from pdf2md import convert
from pdf2md.extract import extract_page


class ImageStateTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="pdf2md-image-state-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.serial = 0

    @staticmethod
    def add_image(page, color=(255, 0, 0)):
        # 源图超过 300 dpi：若误走页面渲染，尺寸会改变，不能靠相同颜色掩盖退化。
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 1200, 600), False)
        pix.set_rect(pix.irect, color)
        return page.insert_image((50, 100, 250, 200), stream=pix.tobytes("png"))

    @staticmethod
    def state(doc, page, value, *, indirect=False, name="Fade"):
        resources = int(doc.xref_get_key(page.xref, "Resources")[1].split()[0])
        if indirect:
            gs = doc.get_new_xref()
            doc.update_object(gs, value)
            table = doc.get_new_xref()
            doc.update_object(table, f"<< /{name} {gs} 0 R >>")
            doc.xref_set_key(resources, "ExtGState", f"{table} 0 R")
        else:
            doc.xref_set_key(resources, "ExtGState", f"<< /{name} {value} >>")
        content = page.get_contents()[-1]
        doc.update_stream(content, f"q /{name} gs\n".encode() + doc.xref_stream(content) + b"\nQ")

    def export(self, doc):
        self.serial += 1
        path = self.root / f"sample-{self.serial}.pdf"
        assets = self.root / f"sample-{self.serial}.assets"
        doc.save(path)
        markdown = convert(path, assets, assets.name, ocr=False)
        references = re.findall(r"!\[[^\n]*\]\(([^)]+)\)", markdown)
        self.assertEqual(len(references), 1, markdown)
        return markdown, pymupdf.Pixmap(str(self.root / references[0]))

    def assert_faded(self, pix):
        color = pix.pixel(pix.width // 2, pix.height // 2)[:3]
        self.assertEqual(color[0], 255)
        self.assertTrue(62 <= color[1] <= 65, color)
        self.assertEqual(color[1], color[2])

    def test_curved_clip_with_same_outer_bounds_hides_corners(self):
        with pymupdf.open() as doc:
            page = doc.new_page(width=400, height=400)
            self.add_image(page)
            content = page.get_contents()[-1]
            # 椭圆外框恰好等于原图矩形；只比较 bbox 的方案会漏掉四角裁剪。
            clip = (b"q 150 200 m 205.23 200 250 222.39 250 250 c "
                    b"250 277.61 205.23 300 150 300 c 94.77 300 50 277.61 50 250 c "
                    b"50 222.39 94.77 200 150 200 c W n\n")
            doc.update_stream(content, clip + doc.xref_stream(content) + b"\nQ")
            _, pix = self.export(doc)
        self.assertEqual(pix.pixel(1, 1)[:3], (255, 255, 255))
        self.assertEqual(pix.pixel(pix.width // 2, pix.height // 2)[:3], (255, 0, 0))

    def test_transparency_inside_nested_form_is_composited(self):
        with pymupdf.open() as source, pymupdf.open() as target:
            original = source.new_page(width=400, height=400)
            self.add_image(original)
            self.state(source, original, "<< /ca .75 >>", indirect=True)
            page = target.new_page(width=400, height=400)
            page.show_pdf_page(page.rect, source, 0)
            _, pix = self.export(target)
        self.assert_faded(pix)

    def test_indirect_extgstate_and_inherited_page_resources(self):
        for inherited in (False, True):
            with self.subTest(inherited=inherited), pymupdf.open() as doc:
                page = doc.new_page(width=400, height=400)
                self.add_image(page)
                self.state(doc, page, "<< /ca .75 >>", indirect=True)
                if inherited:
                    parent = int(doc.xref_get_key(page.xref, "Parent")[1].split()[0])
                    resources = doc.xref_get_key(page.xref, "Resources")[1]
                    doc.xref_set_key(parent, "Resources", resources)
                    doc.xref_set_key(page.xref, "Resources", "null")
                _, pix = self.export(doc)
                self.assert_faded(pix)

    def test_identity_graphics_state_keeps_original_pixels(self):
        for indirect in (False, True):
            with self.subTest(indirect=indirect), pymupdf.open() as doc:
                page = doc.new_page(width=400, height=400)
                self.add_image(page)
                self.state(doc, page, "<< /ca 1 /CA 1 /BM /Normal /SMask /None >>", indirect=indirect)
                _, pix = self.export(doc)
                self.assertEqual((pix.width, pix.height), (1200, 600))
                self.assertEqual(pix.pixel(600, 300)[:3], (255, 0, 0))

    def test_invisible_text_over_image_does_not_force_rasterization(self):
        with pymupdf.open() as doc:
            page = doc.new_page(width=400, height=400)
            page.insert_text((50, 50), "Visible body", fontsize=12)
            self.add_image(page)
            page.insert_text((65, 150), "Invisible text layer", fontsize=12, render_mode=3)
            markdown, pix = self.export(doc)
        self.assertIn("Visible body", markdown)
        self.assertNotIn("Invisible text layer", markdown)
        self.assertEqual((pix.width, pix.height), (1200, 600))

    def test_escaped_graphics_state_names_keep_transparency(self):
        for name in ("Fade#20State", "Fade#2FState"):
            with self.subTest(name=name), pymupdf.open() as doc:
                page = doc.new_page(width=400, height=400)
                self.add_image(page)
                self.state(doc, page, "<< /ca .75 >>", name=name)
                _, pix = self.export(doc)
                self.assert_faded(pix)

    def test_same_position_hidden_paint_keeps_visible_source_pixels(self):
        for kind in ("zero-alpha", "outside-clip", "tiny-clip"):
            with self.subTest(kind=kind), pymupdf.open() as doc:
                page = doc.new_page(width=400, height=400)
                self.add_image(page)
                if kind == "zero-alpha":
                    self.state(doc, page, "<< /ca 0 >>")
                else:
                    clip = (b"300 200 80 100 re W n" if kind == "outside-clip"
                            else b"50 200 200 .003 re W n")
                    content = page.get_contents()[-1]
                    doc.update_stream(content, b"q " + clip + b"\n"
                                      + doc.xref_stream(content) + b"\nQ")
                self.add_image(page, (0, 0, 255))
                _, pix = self.export(doc)
                self.assertEqual((pix.width, pix.height), (1200, 600))
                self.assertEqual(pix.pixel(600, 300)[:3], (0, 0, 255))

    def test_shading_at_same_position_does_not_take_real_image_metadata(self):
        with pymupdf.open() as doc:
            page = doc.new_page(width=400, height=400)
            xref = self.add_image(page)
            resources = int(doc.xref_get_key(page.xref, "Resources")[1].split()[0])
            doc.xref_set_key(resources, "Shading",
                "<< /Gradient << /ShadingType 2 /ColorSpace /DeviceRGB "
                "/Coords [50 200 250 200] /Function << /FunctionType 2 "
                "/Domain [0 1] /C0 [1 0 0] /C1 [0 0 1] /N 1 >> "
                "/Extend [true true] >> >>")
            content = page.get_contents()[-1]
            doc.update_stream(content, b"q 50 200 200 100 re W n /Gradient sh Q\n"
                              + doc.xref_stream(content))
            images = extract_page(page, 0).imgs
            actual = next(item for item in images if item.xref == xref)
            self.assertEqual((actual.pixel_width, actual.pixel_height), (1200, 600))
            self.assertFalse(actual.clipped)
            self.assertTrue(actual.digest)
            shade = next(item for item in images if item.xref == 0)
            self.assertTrue(shade.clipped)


if __name__ == "__main__":
    unittest.main()
