"""页面元素与表格的数据结构。坐标统一为 PDF 点，原点在页面左上角。"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class Char:
    c: str
    x0: float
    y0: float
    x1: float
    y1: float
    base: float          # 基线 y
    size: float
    font: str
    bold: bool = False
    italic: bool = False
    mono: bool = False
    strike: bool = False
    code: bool = False   # 行内代码（等宽字体或底色块）
    link: str | None = None
    synthetic: bool = False  # 由间距推断补出的空格
    script: str = ""    # 相邻基线推断出的 sup / sub；字号小本身不算上下标
    image: str = ""     # 表格内已导出的图片 URL；c 是替代文字，不参与版面识别
    image_text: str = ""  # 截图中可靠的成段 OCR 纯文本，与图片一起留在原单元格

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


@dataclass(slots=True)
class Line:
    chars: list[Char]
    x0: float
    y0: float
    x1: float
    y1: float
    base: float
    size: float

    @property
    def text(self) -> str:
        return "".join(ch.c for ch in self.chars)

    @property
    def bold(self) -> bool:
        vis = [ch for ch in self.chars if not ch.c.isspace()]
        return bool(vis) and all(ch.bold for ch in vis)


@dataclass(slots=True)
class Seg:
    """水平或竖直的线段（表格线、分隔线）。"""
    horiz: bool
    a0: float   # 水平线为 x0，竖线为 y0
    a1: float
    pos: float  # 水平线为 y，竖线为 x
    width: float = 0.5
    pid: int = -1      # 来源绘制路径；同一路径里的横竖线在 PDF 里是分别填充的


@dataclass(slots=True)
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    fill: tuple | None = None
    stroke: tuple | None = None

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def h(self) -> float:
        return self.y1 - self.y0


@dataclass(slots=True)
class Img:
    x0: float
    y0: float
    x1: float
    y1: float
    xref: int
    digest: str = ""
    transform: tuple = ()
    pixel_width: int = 0
    pixel_height: int = 0
    clipped: bool = False


@dataclass(slots=True)
class Shape:
    """一条绘制路径的外接框；graphic 表示含斜线、曲线（箭头、图标），不只是框线。"""
    x0: float
    y0: float
    x1: float
    y1: float
    graphic: bool = False
    frame: bool = False    # 完整矩形轮廓，仅用于组织图内标签，不参与表格网格


@dataclass
class Cell:
    row: int
    col: int
    rowspan: int = 1
    colspan: int = 1
    lines: list[Line] = field(default_factory=list)
    right: float = 0.0   # 单元格内文字可用的右边界，用于判断软换行


@dataclass
class Table:
    x0: float
    y0: float
    x1: float
    y1: float
    cols: list[float]
    rows: list[float]
    cells: list[Cell]
    header_rows: int = 1
    header_cells: list[Cell] = field(default_factory=list)
    header_h: float = 0.0     # 表头区高度：表头在 y0 之上占的那一截
