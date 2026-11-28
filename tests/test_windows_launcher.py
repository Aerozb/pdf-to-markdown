"""Windows 拖放入口的路径、输出避让和失败清理回归。"""
from pathlib import Path
import builtins
import contextlib
import importlib
import io
import sys
import tempfile
import unittest
from unittest.mock import patch

import pymupdf

import run_converter

cli = importlib.import_module("pdf2md.__main__")


class WindowsLauncherTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="pdf2md-launcher-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "output"

    def pdf(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with pymupdf.open() as doc:
            page = doc.new_page()
            page.insert_text((72, 72), "launcher test")
            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 80, 50), False)
            pix.set_rect(pix.irect, (30, 100, 200))
            page.insert_image((72, 100, 152, 150), stream=pix.tobytes("png"))
            doc.save(path)
        return path

    def invoke(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with patch.object(run_converter, "OUTPUT_DIR", self.output), \
             contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            result = run_converter.main(list(args))
        self.stdout, self.stderr = out.getvalue(), err.getvalue()
        return result

    def test_quoted_special_and_unicode_path_writes_under_output(self):
        source = self.pdf(self.root / "中文 & ! [输入].pdf")
        self.assertEqual(self.invoke(f'"{source}"'), 0)
        self.assertTrue((self.output / "中文 & ! [输入].md").is_file())
        self.assertTrue((self.output / "中文 & ! [输入].assets").is_dir())

    def test_interactive_quoted_path_and_empty_input(self):
        source = self.pdf(self.root / "interactive file.pdf")
        with patch.object(builtins, "input", return_value=f'"{source}"'):
            self.assertEqual(self.invoke(), 0)
        self.assertTrue((self.output / "interactive file.md").exists())
        with patch.object(builtins, "input", return_value=""):
            self.assertEqual(self.invoke(), 0)

    def test_existing_markdown_or_assets_are_preserved_and_numbered(self):
        source = self.pdf(self.root / "same.pdf")
        self.output.mkdir()
        old_md = self.output / "same.md"
        old_assets = self.output / "same.assets"
        old_md.write_text("old", encoding="utf-8")
        old_assets.mkdir()
        (old_assets / "keep.txt").write_text("keep", encoding="utf-8")
        self.assertEqual(self.invoke(str(source)), 0)
        self.assertTrue((self.output / "same-2.md").is_file())
        self.assertEqual(old_md.read_text(encoding="utf-8"), "old")
        self.assertTrue((old_assets / "keep.txt").exists())
        only_assets = self.pdf(self.root / "only-assets.pdf")
        (self.output / "only-assets.assets").mkdir()
        self.assertEqual(self.invoke(str(only_assets)), 0)
        self.assertTrue((self.output / "only-assets-2.md").is_file())
        self.assertFalse((self.output / "only-assets.md").exists())

    def test_invalid_input_is_rejected_without_allocating_output(self):
        bad = self.root / "bad.pdf"
        bad.write_bytes(b"not a pdf")
        other = self.root / "readme.txt"
        other.write_text("text", encoding="utf-8")
        self.assertEqual(self.invoke(str(bad), str(other)), 1)
        self.assertFalse(self.output.exists())

    def test_multiple_inputs_continue_after_one_bad_pdf(self):
        good = self.pdf(self.root / "good.pdf")
        bad = self.root / "broken.pdf"
        bad.write_bytes(b"broken")
        self.assertEqual(self.invoke(str(bad), str(good)), 1)
        self.assertTrue((self.output / "good.md").is_file())
        self.assertFalse((self.output / "broken.md").exists())

    def test_partial_failure_removes_only_this_run_outputs(self):
        source = self.pdf(self.root / "partial.pdf")
        output = self.output / "partial.md"
        assets = self.output / "partial.assets"
        output.parent.mkdir(parents=True)
        output.write_text("old", encoding="utf-8")
        assets.mkdir()
        (assets / "old.png").write_bytes(b"old")

        fresh_assets = self.output / "fresh.assets"
        fresh_assets.mkdir()
        (fresh_assets / "new.png").write_bytes(b"new")

        def fail(_source, _output, **_kwargs):
            _output.write_text("partial", encoding="utf-8")
            _output.with_name(_output.stem + ".assets").mkdir(exist_ok=True)
            (_output.with_name(_output.stem + ".assets") / "new.png").write_bytes(b"partial")
            raise RuntimeError("fixture failure")

        with patch.object(cli, "_one", side_effect=fail) as mocked:
            self.assertEqual(self.invoke(str(source)), 1)
        self.assertEqual(mocked.call_count, 1)
        self.assertIn("fixture failure", self.stderr)
        self.assertEqual(output.read_text(encoding="utf-8"), "old")
        self.assertEqual((assets / "old.png").read_bytes(), b"old")
        self.assertFalse((self.output / "partial-2.md").exists())
        self.assertFalse((self.output / "partial-2.assets").exists())
        self.assertEqual((fresh_assets / "new.png").read_bytes(), b"new")

    def test_missing_dependency_reports_selected_python_without_output(self):
        source = self.pdf(self.root / "valid.pdf")
        with patch.dict(sys.modules, {"pymupdf": None}):
            self.assertEqual(self.invoke(str(source)), 1)
        self.assertIn("转换依赖尚未就绪", self.stderr)
        self.assertIn(sys.executable, self.stderr)
        self.assertIn("-m pip install", self.stderr)
        self.assertFalse(self.output.exists())

    def test_keyboard_interrupt_removes_partial_output_and_propagates(self):
        source = self.pdf(self.root / "interrupt.pdf")

        def interrupt(_source, output, **_kwargs):
            assets = output.with_name(output.stem + ".assets")
            assets.mkdir()
            (assets / "partial.png").write_bytes(b"partial")
            raise KeyboardInterrupt

        with patch.object(cli, "_one", side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.invoke(str(source))
        self.assertEqual(list(self.output.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
