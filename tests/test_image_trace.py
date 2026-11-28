"""现场构造 PDF，验证绘制状态只影响实际处于该状态的图片。"""
import unittest
from unittest.mock import patch

import pymupdf

from pdf2md import image_state
from pdf2md.image_state import trace_images


class ImageTraceTest(unittest.TestCase):
    @staticmethod
    def add_image(page, box=(50, 100, 250, 200)):
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 1200, 600), False)
        pix.set_rect(pix.irect, (255, 0, 0))
        return page.insert_image(box, stream=pix.tobytes("png"))

    @staticmethod
    def wrap_content(doc, page, prefix):
        content = page.get_contents()[-1]
        doc.update_stream(content, b"q " + prefix + b"\n" + doc.xref_stream(content) + b"\nQ")

    @staticmethod
    def resources(doc, page):
        return int(doc.xref_get_key(page.xref, "Resources")[1].split()[0])

    def state(self, doc, page, value):
        doc.xref_set_key(self.resources(doc, page), "ExtGState", f"<< /State {value} >>")
        self.wrap_content(doc, page, b"/State gs")

    def assert_states(self, page, expected):
        result = trace_images(page)
        self.assertIsNotNone(result)
        self.assertEqual([item["needs_composite"] for item in result], expected)
        return result

    def test_curved_clip_applies_only_to_first_image(self):
        with pymupdf.open() as doc:
            page = doc.new_page(width=600, height=400)
            self.add_image(page)
            self.wrap_content(doc, page,
                b"150 200 m 205.23 200 250 222.39 250 250 c "
                b"250 277.61 205.23 300 150 300 c 94.77 300 50 277.61 50 250 c "
                b"50 222.39 94.77 200 150 200 c W n")
            self.add_image(page, (320, 100, 520, 200))
            result = self.assert_states(page, [True, False])
            for actual, expected in zip(result[0]["bbox"], (50, 100, 250, 200)):
                self.assertAlmostEqual(actual, expected, delta=.01)
            self.assertEqual((result[1]["width"], result[1]["height"]), (1200, 600))

    def test_rectangular_clip_only_requires_composite_when_it_cuts_image(self):
        for clip, composite in ((b"0 0 600 400 re W n", False),
                                (b"50 200 100 100 re W n", True)):
            with self.subTest(clip=clip), pymupdf.open() as doc:
                page = doc.new_page(width=600, height=400)
                self.add_image(page)
                self.wrap_content(doc, page, clip)
                self.assert_states(page, [composite])

    def test_unrelated_text_clip_does_not_change_image(self):
        with pymupdf.open() as doc:
            page = doc.new_page(width=600, height=400)
            page.insert_text((50, 60), "Text under its own rectangle clip")
            self.wrap_content(doc, page, b"40 320 300 60 re W n")
            self.add_image(page)
            result = self.assert_states(page, [False])
            self.assertTrue(result[0]["visible"])

    def test_disjoint_nested_clips_make_image_invisible(self):
        with pymupdf.open() as doc:
            page = doc.new_page(width=600, height=400)
            self.add_image(page)
            self.wrap_content(doc, page, b"50 200 80 100 re W n 170 200 80 100 re W n")
            result = self.assert_states(page, [True])
            self.assertFalse(result[0]["visible"])
            self.assertEqual(pymupdf.Rect(result[0]["visible_bbox"]).get_area(), 0)

    def test_tiny_visible_strip_keeps_its_actual_clip_bounds(self):
        with pymupdf.open() as doc:
            page = doc.new_page(width=600, height=400)
            self.add_image(page)
            self.wrap_content(doc, page, b"50 200 200 .003 re W n")
            result = self.assert_states(page, [True])
            self.assertTrue(result[0]["visible"])
            self.assertAlmostEqual(pymupdf.Rect(result[0]["visible_bbox"]).height, .003,
                                   delta=.0001)
            self.assertGreater(pymupdf.Rect(result[0]["bbox"]).height, 99)

    def test_low_alpha_picture_is_found_even_when_textpage_omits_it(self):
        with pymupdf.open() as doc:
            page = doc.new_page(width=600, height=400)
            self.add_image(page)
            self.state(doc, page, "<< /ca .25 >>")
            self.add_image(page, (320, 100, 520, 200))
            self.assertEqual(len(page.get_image_info()), 1)
            result = self.assert_states(page, [True, False])
            self.assertAlmostEqual(result[0]["alpha"], .25)
            self.assertTrue(result[0]["visible"])

    def test_nested_form_and_blend_state_restore_after_the_image(self):
        for value in ("<< /ca .75 >>", "<< /BM /Multiply >>"):
            with self.subTest(value=value), pymupdf.open() as source, pymupdf.open() as target:
                page = source.new_page(width=600, height=400)
                self.add_image(page)
                self.state(source, page, value)
                page = target.new_page(width=600, height=400)
                page.show_pdf_page(page.rect, source, 0)
                self.add_image(page, (320, 100, 520, 200))
                self.assert_states(page, [True, False])

    def test_softmask_images_are_not_reported_as_page_insertions(self):
        with pymupdf.open() as doc:
            page = doc.new_page(width=600, height=400)
            self.add_image(page)
            mask_image = doc.get_new_xref()
            doc.update_object(mask_image,
                "<< /Type /XObject /Subtype /Image /Width 100 /Height 100 "
                "/ColorSpace /DeviceGray /BitsPerComponent 8 >>")
            doc.update_stream(mask_image, (bytes([255]) * 50 + bytes([0]) * 50) * 100)
            mask_form = doc.get_new_xref()
            doc.update_object(mask_form,
                "<< /Type /XObject /Subtype /Form /BBox [0 0 600 400] "
                f"/Resources << /XObject << /MaskImage {mask_image} 0 R >> >> "
                "/Group << /S /Transparency /CS /DeviceGray >> >>")
            doc.update_stream(mask_form, b"q 600 0 0 400 0 0 cm /MaskImage Do Q")
            self.state(doc, page, f"<< /SMask << /S /Luminosity /G {mask_form} 0 R >> >>")
            self.add_image(page, (320, 100, 520, 200))
            result = self.assert_states(page, [True, False])
            self.assertEqual([item["width"] for item in result], [1200, 1200])

    def test_intrinsic_image_mask_preserves_native_transparency(self):
        with pymupdf.open() as source, pymupdf.open() as doc:
            original = source.new_page(width=300, height=200)
            original.draw_circle((150, 100), 60, fill=(1, 0, 0), color=None)
            png = original.get_pixmap(alpha=True).tobytes("png")
            page = doc.new_page()
            page.insert_image((50, 80, 350, 280), stream=png)
            self.assert_states(page, [False])
            self.state(doc, page, "<< /ca .75 >>")
            self.assert_states(page, [True])

    def test_shading_image_info_does_not_create_a_false_image_record(self):
        with pymupdf.open() as doc:
            page = doc.new_page(width=600, height=400)
            self.add_image(page)
            doc.xref_set_key(self.resources(doc, page), "Shading",
                "<< /Gradient << /ShadingType 2 /ColorSpace /DeviceRGB "
                "/Coords [50 300 250 300] /Function << /FunctionType 2 "
                "/Domain [0 1] /C0 [1 0 0] /C1 [0 0 1] /N 1 >> "
                "/Extend [true true] >> >>")
            content = page.get_contents()[-1]
            doc.update_stream(content, doc.xref_stream(content)
                + b"\nq 50 50 200 100 re W n /Gradient sh Q")
            self.assertEqual(len(page.get_image_info()), 2)
            self.assert_states(page, [False])

    def test_tiling_pattern_requests_conservative_fallback(self):
        with pymupdf.open() as doc:
            page = doc.new_page(width=600, height=400)
            xref = self.add_image(page)
            pattern = doc.get_new_xref()
            doc.update_object(pattern,
                "<< /Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 "
                "/BBox [0 0 20 20] /XStep 20 /YStep 20 "
                f"/Resources << /XObject << /TileImage {xref} 0 R >> >> >>")
            doc.update_stream(pattern, b"q 20 0 0 20 0 0 cm /TileImage Do Q")
            doc.xref_set_key(self.resources(doc, page), "Pattern", f"<< /Tile {pattern} 0 R >>")
            content = page.get_contents()[-1]
            doc.update_stream(content, b"q /Pattern cs /Tile scn 20 20 200 200 re f Q")
            self.assertIsNone(trace_images(page))

    def test_callback_failure_still_closes_device(self):
        with pymupdf.open() as doc:
            page = doc.new_page(width=600, height=400)
            self.add_image(page)
            with patch.object(image_state._ImageStateDevice, "_record", side_effect=ValueError), \
                 patch.object(image_state._mupdf, "fz_close_device",
                              wraps=image_state._mupdf.fz_close_device) as close:
                self.assertIsNone(trace_images(page))
                close.assert_called_once()

    def test_missing_low_level_api_requests_fallback(self):
        with patch.object(image_state, "_mupdf", object()):
            self.assertIsNone(trace_images(None))


if __name__ == "__main__":
    unittest.main()
