"""按字形几何把独立公式还原成 LaTeX：分数线、根号、上下标、大运算符的上下限。

只看字形的位置、字号和横线，不猜语义。矩阵须有成对高括号及规整网格，多行公式须有
对齐的关系符；说不清的结构、横线两侧找不到分子分母、码表里没有的字形一律返回 None。ToUnicode
坏掉的数学字体（matplotlib 的 cm 字体把减号写成 ¡）查不到码表，整式按没把握处理。
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from statistics import median

from .model import Char

_GREEK = {
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "varepsilon", "ϵ": "epsilon",
    "ζ": "zeta", "η": "eta", "θ": "theta", "ϑ": "vartheta", "ι": "iota", "κ": "kappa",
    "λ": "lambda", "μ": "mu", "µ": "mu", "ν": "nu", "ξ": "xi", "π": "pi", "ϖ": "varpi",
    "ρ": "rho", "ϱ": "varrho", "σ": "sigma", "ς": "varsigma", "τ": "tau", "υ": "upsilon",
    "φ": "varphi", "ϕ": "phi", "χ": "chi", "ψ": "psi", "ω": "omega", "Γ": "Gamma",
    "Δ": "Delta", "Θ": "Theta", "Λ": "Lambda", "Ξ": "Xi", "Π": "Pi", "Σ": "Sigma",
    "Υ": "Upsilon", "Φ": "Phi", "Ψ": "Psi", "Ω": "Omega",
}
# (LaTeX, 类别)。类别决定空格和上下标归属：bin 二元运算、rel 关系、open/close 括号、punct 标点
_SYM = {
    "+": ("+", "bin"), "-": ("-", "bin"), "−": ("-", "bin"), "–": ("-", "bin"), "±": (r"\pm", "bin"),
    "∓": (r"\mp", "bin"), "×": (r"\times", "bin"), "÷": (r"\div", "bin"), "⋅": (r"\cdot", "bin"),
    "·": (r"\cdot", "bin"), "∙": (r"\cdot", "bin"), "*": ("*", "bin"), "∗": ("*", "bin"),
    "∪": (r"\cup", "bin"), "∩": (r"\cap", "bin"), "∧": (r"\land", "bin"), "∨": (r"\lor", "bin"),
    "∘": (r"\circ", "bin"), "⊕": (r"\oplus", "bin"), "⊗": (r"\otimes", "bin"),
    "=": ("=", "rel"), "<": ("<", "rel"), ">": (">", "rel"), "≤": (r"\leq", "rel"),
    "≥": (r"\geq", "rel"), "≠": (r"\neq", "rel"), "≈": (r"\approx", "rel"), "≡": (r"\equiv", "rel"),
    "∼": (r"\sim", "rel"), "≃": (r"\simeq", "rel"), "≅": (r"\cong", "rel"), "∝": (r"\propto", "rel"),
    "≪": (r"\ll", "rel"), "≫": (r"\gg", "rel"), "→": (r"\to", "rel"), "←": (r"\leftarrow", "rel"),
    "↔": (r"\leftrightarrow", "rel"), "⇒": (r"\Rightarrow", "rel"), "⇐": (r"\Leftarrow", "rel"),
    "⇔": (r"\Leftrightarrow", "rel"), "↦": (r"\mapsto", "rel"), "∈": (r"\in", "rel"),
    "∉": (r"\notin", "rel"), "∋": (r"\ni", "rel"), "⊂": (r"\subset", "rel"), "⊃": (r"\supset", "rel"),
    "⊆": (r"\subseteq", "rel"), "⊇": (r"\supseteq", "rel"), ":": (":", "rel"),
    "(": ("(", "open"), "[": ("[", "open"), "{": (r"\{", "open"), "⟨": (r"\langle", "open"),
    "⌈": (r"\lceil", "open"), "⌊": (r"\lfloor", "open"), ")": (")", "close"), "]": ("]", "close"),
    "}": (r"\}", "close"), "⟩": (r"\rangle", "close"), "⌉": (r"\rceil", "close"),
    "⌋": (r"\rfloor", "close"), ",": (",", "punct"), ";": (";", "punct"), ".": (".", "ord"),
    "!": ("!", "ord"), "'": ("'", "ord"), "′": ("'", "ord"), "″": ("''", "ord"), "|": ("|", "ord"),
    "‖": (r"\|", "ord"), "/": ("/", "ord"), "%": (r"\%", "ord"), "°": (r"^{\circ}", "ord"),
    "∞": (r"\infty", "ord"), "∂": (r"\partial", "ord"), "∇": (r"\nabla", "ord"),
    "∅": (r"\emptyset", "ord"), "∀": (r"\forall", "ord"), "∃": (r"\exists", "ord"),
    "¬": (r"\neg", "ord"), "ℏ": (r"\hbar", "ord"), "ℓ": (r"\ell", "ord"), "…": (r"\ldots", "ord"),
    "⋯": (r"\cdots", "ord"), "√": (r"\sqrt", "rad"),
}
_BIG = {"∑": "sum", "∏": "prod", "∐": "coprod", "∫": "int", "∬": "iint", "∭": "iiint",
        "∮": "oint", "⋃": "bigcup", "⋂": "bigcap"}
# 长的在前：sinh 先于 sin
_FUNCS = sorted(("arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "sin", "cos", "tan", "cot",
                 "sec", "csc", "log", "ln", "lg", "exp", "lim", "max", "min", "sup", "inf", "det",
                 "gcd", "deg", "dim", "ker", "arg"), key=len, reverse=True)
_LIMITS = {"lim", "max", "min", "sup", "inf", "det", "gcd"}   # 上下限写在正下方的函数名
# 和拉丁字母同形的希腊大写字母，LaTeX 没有对应命令
_LATINISH = dict(zip("ΑΒΕΖΗΙΚΜΝΟΡΤΧο", "ABEZHIKMNOPTXo"))
_FONTS = (("DOUBLE-STRUCK", r"\mathbb"), ("FRAKTUR", r"\mathfrak"), ("BLACK-LETTER", r"\mathfrak"),
          ("SCRIPT", r"\mathcal"), ("MONOSPACE", r"\mathtt"), ("SANS-SERIF", r"\mathsf"),
          ("BOLD ITALIC", r"\boldsymbol"), ("BOLD", r"\mathbf"))
_SCRIPTABLE = {"ord", "close", "func", "big"}   # 能带上下标的；运算符、关系符、开括号后面抬高的字不算


class _Unsure(Exception):
    """几何关系说不清，整式放弃 LaTeX。"""


def _alnum(c: str) -> str | None:
    """数学字母数字区（𝑥 𝐀 ℝ 𝟏）还原成字母加字体命令。Word 的公式变量就是这类码位。"""
    o = ord(c)
    if not (0x1D400 <= o <= 0x1D7FF or 0x2100 <= o <= 0x214F):
        return None
    base = unicodedata.normalize("NFKC", c)
    if len(base) != 1 or base == c:
        return None
    if base in _GREEK:
        tex = "\\" + _GREEK[base]
    elif base in _SYM and base in "∂∇":
        tex = _SYM[base][0]
    elif base.isascii() and base.isalnum() or base in _LATINISH:
        tex = _LATINISH.get(base, base)
    else:
        return None
    name = unicodedata.name(c, "")
    for key, cmd in _FONTS:
        if key in name:
            if cmd in (r"\mathcal", r"\mathbb") and not tex.isupper():
                return tex           # 花体、黑板粗体只有大写字母
            if cmd == r"\mathbf" and tex.startswith("\\"):
                cmd = r"\boldsymbol"  # \mathbf 不加粗小写希腊字母
            return f"{cmd}{{{tex}}}"
    return tex


def _token(c: str) -> tuple[str, str] | None:
    """单个字形的 LaTeX 写法和类别；码表里没有的返回 None。"""
    if len(c) != 1:
        return None
    if c in _SYM:
        return _SYM[c]
    if c in _BIG:
        return "\\" + _BIG[c], "big"
    if c in _GREEK:
        return "\\" + _GREEK[c], "ord"
    if c in _LATINISH:
        return _LATINISH[c], "ord"
    if c.isascii() and c.isalnum():
        return c, "ord"
    tex = _alnum(c)
    return (tex, "ord") if tex else None


def _italic(c: Char) -> bool:
    """变量用斜体；直立字母连起来才可能是函数名。cmmi 是 TeX 的数学斜体，名字里不带 italic。"""
    f = c.font.split("+")[-1].lower()
    return c.italic or any(k in f for k in ("italic", "oblique", "cmmi", "cmti"))


@dataclass(eq=False)
class _U:
    """一个排版单位：单个字形、函数名，或分式、根号这类结构。"""
    x0: float
    y0: float
    x1: float
    y1: float
    tex: str
    kind: str                  # ord bin rel open close punct big rad func struct
    base: float | None = None  # 基线；结构没有基线，按外框比位置
    size: float = 0.0
    tall: bool = False         # 拉高的括号
    chars: list = field(default_factory=list)   # 作上下标时要重新还原的原始字形
    bars: list = field(default_factory=list)
    lo: str | None = None      # 正下方、正上方的上下限
    hi: str | None = None

    @property
    def boxed(self) -> bool:
        return self.base is None or self.tall or self.kind in ("big", "rad")


def _cx(c) -> float:
    return (c.x0 + c.x1) / 2


def _cy(c) -> float:
    return (c.y0 + c.y1) / 2


def _box(chars, kind, tex, bars, extra=()) -> _U:
    xs = [(c.x0, c.y0, c.x1, c.y1) for c in chars] + list(extra)
    return _U(min(b[0] for b in xs), min(b[1] for b in xs), max(b[2] for b in xs),
              max(b[3] for b in xs), tex, kind, chars=list(chars), bars=list(bars))


def _take(free: list, pending: list, chars, bars) -> None:
    ids = {id(c) for c in chars}
    free[:] = [c for c in free if id(c) not in ids]
    pending[:] = [b for b in pending if all(b is not o for o in bars)]


def _matrix_fences(chars: list[Char]) -> list[tuple]:
    """只标出高括号包住的多行区域；是否真有可靠网格，留给解析阶段核验。"""
    out = []
    pairs = {"(": ")", "[": "]"}
    for left in sorted((c for c in chars if c.c in pairs), key=lambda c: c.x0):
        for right in sorted((c for c in chars if c.c == pairs[left.c] and c.x0 > left.x1),
                            key=lambda c: c.x0):
            body = [c for c in chars if c.c.strip() and left.x1 <= c.cx <= right.x0
                    and left.y0 <= c.cy <= left.y1]
            if len(body) < 2:
                continue
            size = median(c.size for c in body)
            largest = max(c.size for c in body)
            anchors = [c for c in body if c.size >= 0.9 * largest]
            height = min(left.y1 - left.y0, right.y1 - right.y0)
            if (height < 1.7 * size or abs(left.y0 - right.y0) > 0.3 * size
                    or abs(left.y1 - right.y1) > 0.3 * size
                    or max(c.base for c in anchors) - min(c.base for c in anchors) < 0.8 * size):
                continue
            out.append((left, right, body))
            break
    return out


def _flat_rows(chars: list[Char]) -> list[list[Char]]:
    """规整网格和对齐式暂只接收同字号主行；小字/分式不得被错分成新行。"""
    if not chars:
        return []
    size = median(c.size for c in chars)
    if any(abs(c.size - size) > 0.15 * size for c in chars):
        return []
    rows: list[list[Char]] = []
    for c in sorted(chars, key=lambda c: c.base):
        if rows and abs(c.base - rows[-1][0].base) <= 0.12 * size:
            rows[-1].append(c)
        else:
            rows.append([c])
    if not 2 <= len(rows) <= 6:
        return []
    gaps = [b[0].base - a[0].base for a, b in zip(rows, rows[1:])]
    if any(not 1.1 * size <= gap <= 2.2 * size for gap in gaps):
        return []
    if max(gaps) - min(gaps) > 0.2 * size:
        return []
    return [sorted(row, key=lambda c: c.x0) for row in rows]


def _matrices(free: list[Char], pending: list[tuple]) -> list[_U]:
    """成对高括号、相同列数及居中列界共同证明矩阵；单列组合数等歧义仍回退。"""
    out = []
    for left, right, body in _matrix_fences(free):
        if left not in free or right not in free:
            continue
        inner = [b for b in pending if left.x1 <= (b[0] + b[2]) / 2 <= right.x0
                 and left.y0 <= b[1] <= left.y1]
        if inner:
            # 横线覆盖整块内文且上下均有字时，仍由已有分式解析器处理。
            # 只覆盖局部格的线无法证明整个网格，不能把矩阵里的分式拆走。
            if any(all(b[0] - 1 <= c.cx <= b[2] + 1 for c in body)
                   and any(c.cy < b[1] for c in body) and any(c.cy > b[1] for c in body)
                   for b in inner):
                continue
            raise _Unsure
        rows = _flat_rows(body)
        if not rows:
            raise _Unsure
        size = median(c.size for c in body)
        cells = []
        for row in rows:
            run: list[list[Char]] = []
            for c in row:
                if not run or c.x0 - max(p.x1 for p in run[-1]) >= 0.65 * size:
                    run.append([c])
                else:
                    run[-1].append(c)
            cells.append(run)
        ncol = len(cells[0])
        if not 2 <= ncol <= 6 or any(len(row) != ncol for row in cells):
            raise _Unsure
        for col in zip(*cells):
            centers = [(min(c.x0 for c in cell) + max(c.x1 for c in cell)) / 2 for cell in col]
            if max(centers) - min(centers) > 0.2 * size:
                raise _Unsure
        env = "pmatrix" if left.c == "(" else "bmatrix"
        tex = r" \\ ".join(" & ".join(_row(cell, []) for cell in row) for row in cells)
        tex = "\\begin{" + env + "}" + tex + "\\end{" + env + "}"
        used = [left, right] + body
        _take(free, pending, used, [])
        out.append(_box(used, "struct", tex, []))
    return out


def _aligned_rows(chars: list[Char]) -> list[tuple]:
    """每行一个关系符且其横坐标相同，才还原 aligned；不凭行距猜多列布局。"""
    rows = _flat_rows([c for c in chars if c.c.strip()])
    if not rows:
        return []
    size = median(c.size for row in rows for c in row)
    out = []
    for row in rows:
        rels = [i for i, c in enumerate(row) if c.c in "=<>≤≥≈≠≡"]
        if len(rels) != 1:
            return []
        i = rels[0]
        if i == len(row) - 1 or not out and i == 0:
            return []
        if any(b.x0 - a.x1 > 1.2 * size for a, b in zip(row, row[1:])):
            return []
        out.append((row[:i], row[i:]))
    xs = [rhs[0].x0 for _, rhs in out]
    return out if max(xs) - min(xs) <= 0.2 * size else []


def _radical(bar, free: list, pending: list) -> _U | None:
    """顶横线左端接着 √ 的右上角：横线下面、√ 高度以内的是被开方式，√ 左上方的小字是根指数。"""
    x0, y, x1, _ = bar

    def scale(c):
        # 拉高的 √ 常取自小字号的尺寸变体字体（字号 9、实际高 16），按字号和字高中大的算
        return max(c.size, c.y1 - c.y0)
    rad = next((c for c in free if c.c == "√" and abs(c.x1 - x0) <= 0.35 * scale(c)
                and c.y0 - 0.35 * scale(c) <= y <= c.y0 + 0.3 * scale(c)), None)
    if rad is None:
        return None
    s = scale(rad)
    body = [c for c in free if c is not rad and x0 - 0.1 * s <= _cx(c) <= x1 + 0.1 * s
            and y < _cy(c) <= rad.y1 + 0.1 * s]
    ids = {id(c) for c in body}
    index = [c for c in free if c is not rad and id(c) not in ids and c.size <= 0.8 * s
             and rad.x0 - 0.8 * s <= _cx(c) <= x0 + 0.1 * s and _cy(c) < _cy(rad)]
    if not body:
        raise _Unsure
    inner = [b for b in pending if b is not bar and x0 - 1 <= b[0] and b[2] <= x1 + 1 and b[1] > y]
    _take(free, pending, [rad] + body + index, [bar] + inner)
    tex = _row(body, inner)
    tex = f"\\sqrt[{_row(index, [])}]{{{tex}}}" if index else f"\\sqrt{{{tex}}}"
    return _box([rad] + body + index, "struct", tex, [bar] + inner, [bar])


def _fraction(bar, free: list, pending: list) -> _U | None:
    """横线正上方、正下方都有字：分式，分子分母各自递归还原。"""
    x0, y, x1, _ = bar
    tol = 0.08 * (x1 - x0) + 0.5
    span = [c for c in free if x0 - tol <= _cx(c) <= x1 + tol]
    num = [c for c in span if _cy(c) < y and c.base <= y + 0.25 * c.size]
    ids = {id(c) for c in num}
    den = [c for c in span if _cy(c) > y and id(c) not in ids]
    if not num or not den:
        return None
    inner = [b for b in pending if b is not bar and x0 - 1 <= b[0] and b[2] <= x1 + 1]
    _take(free, pending, num + den, [bar] + inner)
    tex = (f"\\frac{{{_row(num, [b for b in inner if b[1] < y])}}}"
           f"{{{_row(den, [b for b in inner if b[1] > y])}}}")
    return _box(num + den, "struct", tex, [bar] + inner, [bar])


def _units(free: list[Char], nominal: float) -> list[_U]:
    """剩下的字形逐个成单位；同一基线上紧挨着的直立字母拼成已知函数名（sin、lim）。"""
    letters = sorted((c for c in free if c.c.isascii() and c.c.isalpha() and not _italic(c)),
                     key=lambda c: c.x0)
    out: list[_U] = []
    used: set[int] = set()
    seen: set[int] = set()
    for c in letters:
        if id(c) in seen:
            continue
        chain = [c]
        for d in letters:
            p = chain[-1]
            if (d.x0 > p.x0 and id(d) not in seen and abs(d.base - p.base) < 0.1 * p.size
                    and abs(d.size - p.size) < 0.1 * p.size and d.x0 - p.x1 < 0.25 * p.size):
                chain.append(d)
        seen.update(id(x) for x in chain)
        word = "".join(x.c for x in chain)
        i = 0
        while i < len(chain):
            name = next((f for f in _FUNCS if word.startswith(f, i)), None)
            if not name:
                i += 1
                continue
            run = chain[i:i + len(name)]
            u = _box(run, "func", "\\" + name, [])
            u.base, u.size = run[0].base, run[0].size
            out.append(u)
            used.update(id(x) for x in run)
            i += len(name)
    for c in free:
        if id(c) in used:
            continue
        tex, kind = _token(c.c)
        h = c.y1 - c.y0
        tall = kind in ("open", "close") and (h > 1.12 * c.size or h > 1.3 * nominal)
        u = _box([c], kind, tex, [])
        u.base, u.size, u.tall = c.base, c.size, tall
        out.append(u)
    return out


def _limits(units: list[_U]) -> list[_U]:
    """∑、∏、∫、lim 正下方、正上方的小字是上下限，从行里拿走，挂到运算符上。"""
    for op in [u for u in units if u.kind == "big" or u.kind == "func" and u.tex[1:] in _LIMITS]:
        if op not in units:
            continue
        ref = op.size if op.kind == "func" else max(op.y1 - op.y0, op.size)
        w = op.x1 - op.x0
        for side in ("lo", "hi"):
            def near(u, op=op, side=side, ref=ref, w=w):
                if u is op or u.boxed or u.size > 0.85 * ref:
                    return False
                if not op.x0 - 0.6 * w <= (u.x0 + u.x1) / 2 <= op.x1 + 0.6 * w:
                    return False
                gap = u.y0 - op.y1 if side == "lo" else op.y0 - u.y1
                return -0.15 * ref <= gap <= 0.5 * ref
            run = [u for u in units if near(u)]
            while run:
                more = [u for u in units if u not in run and u is not op and not u.boxed
                        and any(abs(u.base - r.base) < 0.15 * r.size
                                and -0.1 * r.size < max(u.x0 - r.x1, r.x0 - u.x1) < 0.5 * r.size
                                for r in run)]
                if not more:
                    break
                run += more
            if not run:
                continue
            # 正上下方的上下限和运算符居中；∫ 右上角贴得很近的角标偏在右边，留给上下标
            rx0, rx1 = min(u.x0 for u in run), max(u.x1 for u in run)
            if abs((rx0 + rx1) / 2 - (op.x0 + op.x1) / 2) > 0.25 * max(w, rx1 - rx0) + 1:
                continue
            chars = [c for u in run for c in u.chars]
            bars = [b for u in run for b in u.bars]
            setattr(op, side, _row(chars, bars))
            op.chars += chars
            op.bars += bars
            units[:] = [u for u in units if u not in run]
    return units


def _rel(b: _U, u: _U) -> str | None:
    """u 相对 b：sup / sub / ""（同一层）/ None（说不清）。

    普通字形比基线：小一号且基线抬高或压低才是上下标。分式、大括号、∑ 这类
    没有可比基线的，比外框：小字落在上部 30% 以内是上标，下部 70% 以下是下标。
    """
    if not b.boxed and not u.boxed:
        ratio = u.size / b.size
        shift = (u.base - b.base) / b.size
        if ratio >= 0.9:
            return "" if abs(shift) < 0.12 else None
        if ratio > 0.85:
            return None
        if shift <= -0.18:
            return "sup"
        if shift >= 0.05:
            return "sub"
        return "" if abs(shift) < 0.05 else None
    bh = b.y1 - b.y0
    uh = u.y1 - u.y0
    if uh > 0.8 * bh:
        # 和基准一样高：要是同一层，两者的外框应该互相罩住对方的中线
        mid_u, mid_b = (u.y0 + u.y1) / 2, (b.y0 + b.y1) / 2
        return "" if b.y0 <= mid_u <= b.y1 and u.y0 <= mid_b <= u.y1 else None
    pos = ((u.y0 + u.y1) / 2 - b.y0) / bh
    if pos < 0.3:
        return "sup"
    if pos > 0.7:
        return "sub"
    return ""


def _sequence(units: list[_U]) -> list[dict]:
    """从左到右：普通单位起一组，后面抬高、压低的小字收进它的上下标。"""
    groups: list[dict] = []
    for u in sorted(units, key=lambda u: u.x0):
        g = groups[-1] if groups else None
        if g and g["base"].kind in _SCRIPTABLE:
            b = g["base"]
            # 已有上下标的接着收：e^{x^2} 的 2 是 x 的上标，比主字也算抬高
            side = next((key for key in ("sup", "sub")
                         if g[key] and _rel(g[key][-1], u) in ("sup", "sub")), None)
            if side is None:
                r = _rel(b, u)
                side = r if r in ("sup", "sub") else None
            if side:
                edge = max(v.x1 for v in [b] + g["sup"] + g["sub"])
                if u.x0 - edge > 0.65 * max(b.size, b.y1 - b.y0):
                    raise _Unsure          # 远处另一栏的小字不是当前字的上下标
                if b.lo or b.hi:
                    raise _Unsure          # 既有正下方上下限又有右侧角标，不猜
                g[side].append(u)
                continue
        groups.append({"base": u, "sup": [], "sub": []})
    return groups


def _level(groups: list[dict]) -> None:
    """各组主字应在同一条基线上；两行字（方程组、矩阵）对不齐就放弃。"""
    plain = [g["base"] for g in groups if not g["base"].boxed]
    inner = [c.size for g in groups if g["base"].kind == "struct" for c in g["base"].chars]
    if plain and inner and max(u.size for u in plain) < 0.8 * median(inner):
        raise _Unsure        # 主行只剩一个比结构里还小的字：多半是没认出来的根指数、角标
    if plain:
        ref = max(plain, key=lambda u: u.size)
        if any(abs(u.base - ref.base) > 0.12 * ref.size for u in plain):
            raise _Unsure
        axis = ref.base - 0.25 * ref.size
        if any(not g["base"].y0 - 0.5 <= axis <= g["base"].y1 + 0.5
               for g in groups if g["base"].boxed):
            raise _Unsure
    else:
        boxes = [g["base"] for g in groups]
        if max(u.y0 for u in boxes) > min(u.y1 for u in boxes):
            raise _Unsure


def _script(units: list[_U]) -> str:
    chars = [c for u in units for c in u.chars]
    if all(c.c in "′″'" for c in chars):
        return "'" * sum(2 if c.c == "″" else 1 for c in chars)
    if len(chars) == 1 and chars[0].c == "°":
        return r"^{\circ}"
    return "^{" + _row(chars, [b for u in units for b in u.bars]) + "}"


def _group_tex(g: dict, side: str = "") -> str:
    b = g["base"]
    tex = (side + b.tex) if side else b.tex
    if b.lo is not None:
        tex += f"_{{{b.lo}}}"
    if b.hi is not None:
        tex += f"^{{{b.hi}}}"
    if g["sub"]:
        tex += "_{" + _row([c for u in g["sub"] for c in u.chars], [x for u in g["sub"] for x in u.bars]) + "}"
    if g["sup"]:
        tex += _script(g["sup"])
    return tex


def _join(parts: list[tuple[str, str]]) -> str:
    """按类别加空格：关系符、二元运算两边空一格，一元负号紧贴；命令后面跟字母时必须隔开。"""
    out = ""
    prev = ""
    for tex, kind in parts:
        if kind == "bin" and prev in ("", "bin", "rel", "open", "punct", "big", "func"):
            kind = "ord"                    # 开头、括号后、等号后的负号是一元的
        pad = ""
        if out:
            if kind in ("bin", "rel") or prev in ("bin", "rel", "punct", "big"):
                pad = " "
            elif prev == "func" and kind not in ("open", "close"):
                pad = " "
            elif re.search(r"\\[A-Za-z]+$", out) and re.match(r"[A-Za-z0-9]", tex):
                pad = " "
        out += pad + tex
        prev = kind
    return out


def _emit(groups: list[dict]) -> str:
    """括号须成对；根号没有顶线时，仅接明确的一项或完整括号组。"""
    pair: dict[int, str] = {}
    ends: dict[int, int] = {}
    closes = {"(": ")", "[": "]", r"\{": r"\}", r"\langle": r"\rangle",
              r"\lceil": r"\rceil", r"\lfloor": r"\rfloor"}
    stack: list[int] = []
    for i, g in enumerate(groups):
        b = g["base"]
        if b.kind == "open":
            stack.append(i)
        elif b.kind == "close":
            if not stack:
                raise _Unsure
            start = stack.pop()
            opening = groups[start]["base"]
            if closes.get(opening.tex) != b.tex:
                raise _Unsure
            ends[start] = i
            if opening.tall and b.tall:
                pair[start] = "\\left"
                pair[i] = "\\right"
    if stack:
        raise _Unsure
    parts: list[tuple[str, str]] = []
    i = 0
    while i < len(groups):
        g = groups[i]
        b = g["base"]
        if b.kind == "rad":
            if i + 1 >= len(groups) or g["sup"] or g["sub"]:
                raise _Unsure
            end = ends.get(i + 1, i + 1)
            first = groups[i + 1]["base"]
            if first.kind not in ("ord", "open", "struct"):
                raise _Unsure
            # √xy 没有可证明的横线范围；不能偷偷决定是 √x*y 还是 √(xy)。
            if first.kind != "open" and end + 1 < len(groups):
                if groups[end + 1]["base"].kind not in ("bin", "rel", "punct", "close"):
                    raise _Unsure
            body = _emit(groups[i + 1:end + 1])
            parts.append((f"\\sqrt{{{body}}}", "ord"))
            i = end + 1
            continue
        kind = {"struct": "ord"}.get(b.kind, b.kind)
        if (g["sup"] or g["sub"]) and kind == "close":
            kind = "ord"
        parts.append((_group_tex(g, pair.get(i, "")), kind))
        i += 1
    return _join(parts)


def _row(chars: list[Char], bars: list[tuple]) -> str:
    """一组字形和横线还原成一串 LaTeX；横线按从宽到窄认成根号顶线或分数线。"""
    free = [c for c in chars if c.c.strip()]
    if not free:
        raise _Unsure
    pending = sorted(bars, key=lambda b: b[2] - b[0], reverse=True)
    structs = _matrices(free, pending)
    while pending:
        bar = pending[0]
        u = _radical(bar, free, pending) or _fraction(bar, free, pending)
        if u is None:
            raise _Unsure                  # 一侧没有字的横线：上划线、下划线，不猜
        structs.append(u)
    plain = [c for c in free if _token(c.c)[1] not in ("open", "close", "big", "rad")]
    nominal = median(c.size for c in (plain or free)) if free else 0.0
    units = _limits(_units(free, nominal) + structs)
    groups = _sequence(units)
    _level(groups)
    return _emit(groups)


def to_latex(chars: list[Char], bars: list[tuple]) -> str | None:
    """独立公式的字形和横线（(x0, y, x1, y)）还原成 LaTeX；没把握时返回 None。"""
    vis = [c for c in chars if c.c.strip()]
    if not vis or any(_token(c.c) is None for c in vis):
        return None
    try:
        aligned = _aligned_rows(vis) if not bars else []
        if aligned:
            rows = [(_row(lhs, []) if lhs else "") + " & " + _row(rhs, []) for lhs, rhs in aligned]
            return r"\begin{aligned}" + r" \\ ".join(rows) + r"\end{aligned}"
        return _row(vis, list(bars))
    except (_Unsure, RecursionError, ValueError):
        return None
