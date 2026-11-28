"""独立数学公式：找出自成一块的公式区域，交给 latex.py 按字形几何还原 LaTeX。

候选只来自「公式样」的行（短变量、数字、运算符，没有普通单词和汉字），再用分数线、
根号顶线、上下叠放的小字把上下几行连成一块；还要有分数线、根号、大运算符或数学字体
这类明确信号。同一高度旁边有正文、落在表格里、带链接的都不算，留给正文处理。
高括号包住的矩阵和关系符对齐的多行式一起分组；还原不了的 LaTeX 为 None，调用方保留图片。
"""
from __future__ import annotations

import re
import unicodedata

from .latex import _aligned_rows, _matrix_fences, to_latex
from .layout import make_lines
from .model import Char, Line, Table

_MATH_FONT = re.compile(r"(?:cmmi|cmsy|cmex|msam|msbm|stix|xits|cambriamath|latinmodernmath|"
                        r"latinmodernromanmath|texgyre\w*math|katex)", re.I)
_OPERATORS = frozenset("=+-−±∓×÷*/^<>≤≥≈≠≡∼∝∑∏∫∮√∞∂∇∈∉∪∩→←↔⇒⇔⋅·∘⊂⊃⊆⊇")
_BIG = frozenset("∑∏∫∮∬∭⋃⋂")
_OTHER = frozenset("()[]{}.,_|′″'\\!:;…⋯°⟨⟩⌈⌉⌊⌋‖")
_FUNCTIONS = {"sin", "cos", "tan", "cot", "sec", "csc", "log", "ln", "exp",
              "lim", "max", "min", "det", "mod", "sup", "inf", "sinh", "cosh", "tanh",
              "arcsin", "arccos", "arctan"}
_PROSE = {"and", "for", "let", "the", "if", "is", "are", "as", "at", "to", "of", "in",
          "on", "or", "by", "an", "we", "be", "was", "has", "not", "but", "it", "its",
          "so", "can", "do", "use", "see"}


def _visible(chars: list[Char]) -> list[Char]:
    return [c for c in chars if c.c.strip()]


def _functions(word: str) -> bool:
    """函数名连写：公式里 lim、sin 和变量之间常不画空格（limsinx）。拆完只剩一两个字母才算。"""
    i = 0
    while i < len(word):
        name = next((f for f in sorted(_FUNCTIONS, key=len, reverse=True) if word.startswith(f, i)), None)
        if not name:
            return len(word) - i <= 2 and i > 0
        i += len(name)
    return True


def _math_text(chars: list[Char], operator: bool = True, fenced: bool = False) -> bool:
    """短变量、数字和运算符；普通单词、汉字说明不进入公式区域。"""
    vis = _visible(chars)
    if not vis or any(c.link or c.code or c.mono for c in vis):
        return False
    text = "".join(c.c for c in chars)
    if fenced:
        # 高括号会把若干视觉行挂成一条 Line；实际不相邻的单字不能拼成普通长单词。
        # 仅在括号内按真实基线和格间留白分隔，连写的正文单词仍交给下面的规则拒绝。
        rows: list[list[Char]] = []
        for c in sorted(chars, key=lambda c: c.base):
            if rows and abs(c.base - rows[-1][0].base) <= 0.12 * min(c.size, rows[-1][0].size):
                rows[-1].append(c)
            else:
                rows.append([c])
        parts = []
        for row in rows:
            ordered = sorted(row, key=lambda c: c.x0)
            for i, c in enumerate(ordered):
                if not i or c.x0 - ordered[i - 1].x1 >= 0.65 * min(c.size, ordered[i - 1].size):
                    parts.append(" ")
                parts.append(c.c)
        text = "".join(parts)
        # 缺失码表的替代字/私用区字只过候选过滤；原字不变，仍由 LaTeX 白名单拒绝并回退图。
        text = "".join("x" if c == "\ufffd" or unicodedata.category(c) == "Co" else c for c in text)
    # 「!」不算句末：阶乘 n! 要留在公式里
    if len(text) > 100 or re.search(r"[\u3400-\u9fff，。；：?]", text):
        return False
    # 字母连续串保留数学函数名；四字母以上的普通单词是说明文字。
    words = re.findall(r"[A-Za-z]+", text)
    if any(w.lower() in _PROSE or len(w) >= 4 and not _functions(w.lower()) for w in words):
        return False
    if any(not (c.isspace() or c.isalnum() or c in _OPERATORS or c in _BIG or c in _OTHER)
           for c in text):
        return False
    return not operator or any(c in _OPERATORS for c in text)


def _bbox(lines: list[Line], extras=()) -> tuple:
    boxes = [(l.x0, l.y0, l.x1, l.y1) for l in lines] + list(extras)
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def _inside(c: Char, box) -> bool:
    return box[0] - 0.5 <= c.cx <= box[2] + 0.5 and box[1] - 0.5 <= c.cy <= box[3] + 0.5


def _text(chars: list[Char]) -> str:
    """保留 PDF 原有空格；上下标用 ^(...) / _(...) 给出可搜索的线性含义。"""
    out, script, run = [], "", []

    def flush():
        if run:
            text = "".join(run)
            out.append(("^(" if script == "sup" else "_(") + text + ")" if script else text)
            run.clear()

    for c in sorted(chars, key=lambda ch: ch.x0):
        if c.script != script:
            flush()
            script = c.script
        run.append(c.c)
    flush()
    return "".join(out).strip()


def _bars(raw, in_table) -> list[tuple]:
    """分数线、根号顶线：细横线。可能是被表格线清洗丢掉的填充细矩形，所以也查原始路径框。"""
    out: list[tuple] = []
    cand = [(s.a0, s.pos, s.a1, s.pos) for s in raw.segs if s.horiz and s.width <= 2.5]
    cand += [(s.x0, (s.y0 + s.y1) / 2, s.x1, (s.y0 + s.y1) / 2)
             for s in raw.shapes if not s.graphic and s.y1 - s.y0 <= 2.5]
    for b in cand:
        x0, y, x1, _ = b
        # 嵌套分式里的短分数线只有三四个点宽；太长的是分隔线、表格线
        if not 3 <= x1 - x0 <= min(240, 0.6 * raw.width):
            continue
        if in_table((x0 + x1) / 2, y):
            continue
        if any(abs(o[0] - x0) < 0.6 and abs(o[2] - x1) < 0.6 and abs(o[1] - y) < 0.8 for o in out):
            continue
        out.append(b)
    return out


def _joined(a: Line, b: Line) -> bool:
    """两行属于同一个公式：同一高度紧挨着（y = 和右边的分式），或小字叠在大字正上下方（上下限、根指数）。"""
    size = max(a.size, b.size)
    gap = max(a.x0 - b.x1, b.x0 - a.x1)
    # '=' 的真实墨迹框很矮，数字的框中线可能略高于它；共同基线比框中线更可靠。
    if (gap < 1.2 * size and min(a.size, b.size) >= 0.85 * size
            and abs(a.base - b.base) <= 0.12 * size):
        return True
    if gap < 1.2 * size and a.y0 < (b.y0 + b.y1) / 2 < a.y1 and b.y0 < (a.y0 + a.y1) / 2 < b.y1:
        return True
    small, big = sorted((a, b), key=lambda l: l.size)
    vgap = max(small.y0 - big.y1, big.y0 - small.y1)
    # 根指数整个落在 √ 那一行的高度以内，上下间隙是负的，不设下限
    return small.size <= 0.85 * big.size and gap < 0.3 * big.size and vgap <= 0.5 * big.size


def _touches(line: Line, bar) -> bool:
    """横线压在行的正上方或正下方（分数线、根号顶线），或横线左右紧挨着行（y = 分式）。"""
    x0, y, x1, _ = bar
    size = line.size
    dy = 0.0 if line.y0 <= y <= line.y1 else min(abs(y - line.y0), abs(y - line.y1))
    if line.x0 < x1 + 0.3 * size and line.x1 > x0 - 0.3 * size and dy <= 0.8 * size:
        return True
    gap = max(line.x0 - x1, x0 - line.x1)
    return 0 <= gap < 1.5 * size and abs((line.y0 + line.y1) / 2 - y) < 0.6 * size


def _fraction_bar(bar, chars: list[Char]) -> bool:
    """横线正上方、正下方都有字，且上下两边大致对中；删除线、下划线只有一边，或字心贴着线。"""
    x0, y, x1, _ = bar
    span = [c for c in chars if x0 - 1 <= c.cx <= x1 + 1]
    up = [c for c in span if c.cy < y - 0.2 * c.size and y - c.y1 <= 1.1 * c.size]
    down = [c for c in span if c.cy > y + 0.2 * c.size and c.y0 - y <= 1.1 * c.size]
    if not up or not down:
        return False
    mid_up = (min(c.x0 for c in up) + max(c.x1 for c in up)) / 2
    mid_down = (min(c.x0 for c in down) + max(c.x1 for c in down)) / 2
    if abs(mid_up - mid_down) > 0.35 * (x1 - x0):
        return False
    # 说明性的双行小字不因中间有横线就变成分数。
    return (any(c.c in _OPERATORS for c in up + down)
            or len(_visible(up)) <= 3 and len(_visible(down)) <= 3)


def _signal(lines: list[Line], bars: list[tuple]) -> bool:
    """有明确的公式结构才算：分数线、根号、大运算符，或整块大半是数学字体。"""
    chars = [c for l in lines for c in l.chars]
    vis = _visible(chars)
    alnum = sum(c.c.isalnum() for c in vis)
    if _matrix_fences(vis) or not bars and _aligned_rows(vis):
        return True
    if any(_fraction_bar(b, vis) for b in bars):
        return True
    text = "".join(c.c for c in vis)
    if "√" in text and alnum >= 1 or any(c in _BIG for c in text) and alnum >= 2:
        return True
    # 字体投票只在本块上进行；单个 CambriaMath 比较符不足以触发。
    math = sum(bool(_MATH_FONT.search(c.font.replace(" ", ""))) or 0x1D400 <= ord(c.c) <= 0x1D7FF
               for c in vis)
    # 没有运算符的 x_i^2、e^{x^2} 靠上下标撑起结构
    return (len(vis) >= 3 and math >= max(2, 0.5 * len(vis)) and alnum >= 2
            and (any(c in _OPERATORS for c in text) or any(c.script for c in vis)))


def _alone(raw, lines: list[Line], box, tables: list[Table]) -> bool:
    """自成一块：不太大，同一高度左右没有别的字，框里也没有别人的字，不压表格。"""
    if box[3] - box[1] > 0.22 * raw.height or box[2] - box[0] > 0.85 * raw.width:
        return False
    ids = {id(c) for l in lines for c in l.chars}
    others = [c for c in raw.chars if id(c) not in ids and c.c.strip()]
    # 同一高度有邻近文字时，这是句中公式或标签；不要只截走半行。
    size = max(l.size for l in lines)
    if any(box[1] <= c.cy <= box[3] and box[0] - 1.2 * size < c.cx < box[2] + 1.2 * size
           for c in others):
        return False
    if any(_inside(c, box) for c in others):
        return False
    return not any(t.x0 < box[2] and t.x1 > box[0] and t.y0 - t.header_h < box[3] and t.y1 > box[1]
                   for t in tables)


def _linear(lines: list[Line], bars: list[tuple]) -> str:
    """图片的替代文字：分式写成 (分子)/(分母)，其余按从上到下、从左到右的线性文字。"""
    if len(lines) == 2:
        a, b = sorted(lines, key=lambda l: l.y0)
        if any(a.y1 - 1 <= bar[1] <= b.y0 + 1 for bar in bars):
            return f"({_text(a.chars)})/({_text(b.chars)})"
    order = sorted(lines, key=lambda l: (round(l.y0 / 4), l.x0))
    return " ".join(t for t in (_text(l.chars) for l in order) if t)


def find_formulas(raw, tables: list[Table]) -> list[tuple]:
    """返回 [(x0, y0, x1, y1, 线性文字, LaTeX 或 None)]，前五项可复用插图渲染和 strip。

    仅检测独立块公式。正文行中的少量数学符号、表内公式保持文字，避免裁图
    丢掉解释、链接或表格结构。LaTeX 为 None 是几何还原没把握的结构。
    """
    def in_table(x, y):
        return any(t.x0 - 1 <= x <= t.x1 + 1 and t.y0 - t.header_h - 1 <= y <= t.y1 + 1
                   for t in tables)

    chars = [c for c in raw.chars if not in_table(c.cx, c.cy)]
    fences = _matrix_fences(chars)
    fence_ids = [{id(c) for c in [left, right] + body} for left, right, body in fences]
    lines = []
    for line in make_lines(chars):
        if not line.text.strip():
            continue
        if (_math_text(line.chars, operator=False)
                or any(all(id(c) in ids for c in _visible(line.chars)) for ids in fence_ids)
                and _math_text(line.chars, operator=False, fenced=True)):
            lines.append(line)
    bars = _bars(raw, in_table)
    n = len(lines)
    parent = list(range(n + len(bars)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # 分子、分母、上下限是上下几行，靠分数线、根号顶线和叠放关系连成一块
    # 高括号的基线和内文无关，make_lines 可能把若干格挂为括号的上下标；按原始框连接。
    for left, right, body in fences:
        ids = {id(c) for c in [left, right] + body}
        enclosed = [i for i, line in enumerate(lines) if any(id(c) in ids for c in line.chars)]
        for i in enclosed[1:]:
            parent[find(i)] = find(enclosed[0])
    for i in range(n):
        for j in range(i + 1, n):
            if _joined(lines[i], lines[j]):
                parent[find(i)] = find(j)
        for k, bar in enumerate(bars):
            if _touches(lines[i], bar):
                parent[find(i)] = find(n + k)
    # 先并完同一行的片段，才能检验逐字定位输出的 x、=、y 是否构成上下对齐的整行。
    row_groups: dict[int, list[Char]] = {}
    barred = {find(n + k) for k in range(len(bars))}
    for i, line in enumerate(lines):
        root = find(i)
        if root not in barred:
            row_groups.setdefault(root, []).extend(line.chars)
    candidates = [(root, cs) for root, cs in row_groups.items()
                  if sum(c.c in "=<>≤≥≈≠≡" for c in cs) == 1]
    aligned_members: set[int] = set()
    for k, (a, ca) in enumerate(candidates):
        size = max(c.size for c in ca)
        for b, cb in candidates[k + 1:]:
            if (1.1 * size <= abs(ca[0].base - cb[0].base) <= 2.2 * size
                    and _aligned_rows(ca + cb)):
                parent[find(a)] = find(b)
                aligned_members.update((a, b))
    # 相邻行已证明是对齐式；整组超过 LaTeX 的六行上限时，仍须保留整图回退。
    # 结构判据不能随解析上限一起消失，否则普通字体的长公式会漏出公式处理。
    aligned_groups = {find(i) for i in aligned_members}
    groups: dict[int, tuple[list, list]] = {}
    for i in range(n + len(bars)):
        g = groups.setdefault(find(i), ([], []))
        if i < n:
            g[0].append(lines[i])
        else:
            g[1].append(bars[i - n])
    out: list[tuple] = []
    for root, (ls, bs) in groups.items():
        if not ls or root not in aligned_groups and not _signal(ls, bs):
            continue
        box = _bbox(ls, bs)
        size = max(l.size for l in ls)
        # 根号、重音有时完全由矢量路径画出，没有对应 Unicode 字形。不能只把
        # 根号里的 x+y 转成 LaTeX 而悄悄丢掉根号；包含附近路径的整块图才是可靠回退。
        drawn = [(s.x0, s.y0, s.x1, s.y1) for s in raw.shapes if s.graphic
                 and box[0] - size <= s.x0 <= s.x1 <= box[2] + size
                 and box[1] - 0.5 * size <= s.y0 <= s.y1 <= box[3] + 0.5 * size
                 and s.x0 <= box[2] + 0.35 * size and s.x1 >= box[0] - 0.35 * size]
        if drawn:
            box = _bbox(ls, bs + drawn)
        if not _alone(raw, ls, box, tables):
            continue
        latex = None if drawn else to_latex([c for l in ls for c in l.chars], bs)
        out.append((*box, _linear(ls, bs), latex))
    return sorted(out, key=lambda f: (f[1], f[0]))
