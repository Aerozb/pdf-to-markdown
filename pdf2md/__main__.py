"""命令行入口：python -m pdf2md 输入.pdf [-o 输出.md]；输入为目录时逐个转换。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .convert import convert


def _one(pdf: Path, out: Path, images: bool, ocr: bool, screenshot_ocr: bool = False) -> None:
    assets = out.with_name(out.stem + ".assets") if images else None
    md = convert(pdf, assets, assets.name if assets else "", ocr, screenshot_ocr)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8", newline="\n")
    print(f"{pdf} -> {out}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pdf2md", description="PDF 转 Markdown（扫描页需装 rapidocr、onnxruntime）")
    ap.add_argument("input", type=Path, help="PDF 文件或包含 PDF 的目录")
    ap.add_argument("-o", "--output", type=Path,
                    help="输出 .md 文件（输入为目录时是输出目录）；默认与 PDF 同目录同名")
    ap.add_argument("--no-images", action="store_true", help="不导出图片")
    ap.add_argument("--no-ocr", action="store_true", help="扫描页不做文字识别，按图片导出")
    ap.add_argument("--screenshot-ocr", action="store_true", help="识别嵌入截图，补充替代文字及文本引用；--no-ocr 优先")
    a = ap.parse_args(argv)
    src: Path = a.input
    if src.is_dir():
        pdfs = sorted(p for p in src.iterdir() if p.suffix.lower() == ".pdf")
        if not pdfs:
            print(f"{src} 下没有 PDF", file=sys.stderr)
            return 1
        dst = a.output or src
        for p in pdfs:
            _one(p, dst / (p.stem + ".md"), not a.no_images, not a.no_ocr, a.screenshot_ocr)
        return 0
    if not src.is_file():
        print(f"找不到 {src}", file=sys.stderr)
        return 1
    _one(src, a.output or src.with_suffix(".md"), not a.no_images, not a.no_ocr, a.screenshot_ocr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
