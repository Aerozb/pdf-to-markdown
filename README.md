# PDF 转 Markdown

本地转换 PDF 的文字层、标题、表格、列表、代码、图片和链接，支持多栏、竖排和部分 LaTeX 公式。可选 OCR 用于扫描页及嵌入截图。

## 安装

需要 Python 3.10+ 和 PyMuPDF 1.27+。在项目目录中执行，建议使用独立虚拟环境：

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e .
```

Linux/macOS 使用 `.venv/bin/python`。扫描件需要额外安装可选依赖：

```powershell
.venv\Scripts\python -m pip install -e ".[ocr]"
```

## 使用

Windows 可将 PDF 拖到 `convert-pdf-to-markdown.bat`，或双击后粘贴路径。结果写入本项目 `output/`；同名结果自动加编号。

命令行示例（`python` 应是已安装依赖的解释器）：

```powershell
python -m pdf2md sample.pdf -o output/result.md
python -m pdf2md input-dir -o output
python -m pdf2md sample.pdf --no-images
python -m pdf2md sample.pdf --no-ocr
python -m pdf2md sample.pdf --screenshot-ocr
```

省略 `-o` 时写在 PDF 旁边；命令行会覆盖同名 Markdown。目录输入仅处理当前层 PDF，不递归。请同时保留 `.md` 和同名 `.assets/` 图片目录。

未安装 OCR 时扫描页保留为图片；截图 OCR 默认关闭，`--no-ocr` 优先。复杂版面、合并表格和 OCR 结果需要人工核对，公式识别不确定时保留图片或原文。程序在本地处理资料，不需要账户或服务凭据。

## 测试与清理

```powershell
python -m unittest discover -s tests
```

测试现场生成 PDF/图片并清理独立临时目录；未安装可选依赖时部分 OCR 测试会跳过。`output/` 是用户结果，请按需手动删除选定 Markdown 与对应 `.assets/`，不要将整个输出目录当作缓存清理。

维护入口、模块说明和验收要求见 [AGENTS.md](AGENTS.md)。请勿提交真实 PDF、转换结果、凭据、日志或本机配置。
