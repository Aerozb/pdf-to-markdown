"""Windows 拖放入口：交互路径由 Python 读取，产物统一放到项目 output/。"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
import sys

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "output"


def _input_path(value: str) -> Path:
    # “复制文件地址”和窗口拖放会附带双引号，只剥掉成对外引号。
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    return Path(value).expanduser().resolve()


def _destination(source: Path, directory: Path) -> Path:
    """旧 Markdown 或图片目录存在时用编号避让，保留用户此前的转换结果。"""
    directory.mkdir(parents=True, exist_ok=True)
    number = 1
    while True:
        stem = source.stem if number == 1 else f"{source.stem}-{number}"
        output = directory / (stem + ".md")
        if not output.exists() and not (directory / (stem + ".assets")).exists():
            try:
                # 多个拖放窗口同时转换同名 PDF 时也不能覆盖彼此。
                with output.open("x", encoding="utf-8"):
                    pass
                return output
            except FileExistsError:
                pass
        number += 1


def _convert_one(source, output, convert_one):
    """output 已由本次独占创建；失败时只撤销这一对新产物。"""
    try:
        convert_one(source, output, images=True, ocr=True)
    except BaseException:
        output.unlink(missing_ok=True)
        assets = output.with_name(output.stem + ".assets")
        if assets.is_symlink():
            assets.unlink()
        elif assets.is_dir():
            shutil.rmtree(assets)
        raise


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("PDF 转 Markdown")
        print("支持拖入 PDF，或粘贴文件路径；直接回车退出。")
        try:
            value = input("PDF 路径：").strip()
        except EOFError:
            return 0
        if not value:
            return 0
        args = [value]
    try:
        import pymupdf
        if sys.version_info < (3, 10) or tuple(int(p) for p in pymupdf.VersionBind.split(".")[:2]) < (1, 27):
            raise ImportError("需要 Python 3.10+ 和 PyMuPDF 1.27+")
        from pdf2md.__main__ import _one
    except ImportError as exc:
        print(f"转换依赖尚未就绪：{exc}", file=sys.stderr)
        print(f'请执行："{sys.executable}" -m pip install -e "{PROJECT_DIR}[ocr]"', file=sys.stderr)
        return 1
    if importlib.util.find_spec("rapidocr") is None:
        print("提示：当前 Python 未安装扫描 OCR，文字型 PDF 可直接转换；扫描页将保留为图片。")
        print(f'启用扫描识别："{sys.executable}" -m pip install -e "{PROJECT_DIR}[ocr]"')

    failed = 0
    for value in args:
        try:
            source = _input_path(value)
            if not source.is_file() or source.suffix.lower() != ".pdf":
                raise ValueError(f"请输入存在的 PDF 文件：{source}")
            # 在分配输出文件名之前拒绝损坏或加密输入。
            with pymupdf.open(source) as doc:
                if not doc.is_pdf or doc.needs_pass:
                    raise ValueError("文件不是有效 PDF，或需要先解除打开密码")
            output = _destination(source, OUTPUT_DIR)
            _convert_one(source, output, _one)
            print(f"完成：{output}")
        except Exception as exc:
            failed += 1
            print(f"转换失败 [{value}]：{type(exc).__name__}: {exc}", file=sys.stderr)
    print(f"转换结束：成功 {len(args)-failed}，失败 {failed}。输出目录：{OUTPUT_DIR}")
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n已取消。", file=sys.stderr)
        sys.exit(130)
