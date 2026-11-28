"""块序列转 Markdown 文本。"""
from __future__ import annotations

import re

from .blocks import Blk, _TOC_TAIL
from .inline import escape_lead, render
from .model import Char
from .rows import Row, first_word_width, hyphen_join, space_after
from .tables_md import render_table
from .text import is_cjk


def _join(rows: list[Row], breaks: list) -> list[list[Char] | None]:
    """几行接成若干段字串：软换行接上，硬换行另起一行，None 是引用里的空行。"""
    lines: list[list[Char] | None] = [list(rows[0].chars)]
    for prev, r, hard in zip(rows, rows[1:], breaks):
        if hard is None:
            lines += [None, list(r.chars)]
        elif hard:
            lines.append(list(r.chars))
        else:
            cur = lines[-1]
            a = next((c for c in reversed(cur) if not c.c.isspace()), None)
            b = next((c for c in r.chars if not c.c.isspace()), None)
            # 汉字前后折行不加空格；整行一串不断的（哈希、Base64）是在词中间折的，也不加
            right = prev.region[2] if prev.region else max(prev.x1, r.x1)
            short = right - prev.x1 > first_word_width(r.chars) + 0.5 * prev.size
            if (prev.x1 - prev.x0 < 0.5 * (right - prev.x0)
                    and re.match(r"[A-Za-z_][A-Za-z0-9_]*=", r.text)):
                short = True
            if (a and b and not hyphen_join(prev.text, r.text) and not (is_cjk(a.c) or is_cjk(b.c))
                    and (" " in prev.text.strip() or short)):
                cur.append(space_after(a))
            cur.extend(r.chars)
    return lines


def _text(chars: list[Char], plain_bold: bool = False) -> str:
    return render(chars, plain_bold=plain_bold).strip()


def _lines_md(b: Blk) -> list[str | None]:
    return [None if ln is None else escape_lead(_text(ln)) for ln in _join(b.rows, b.breaks)]


def _hard(lines: list[str | None]) -> str:
    return "\\\n".join(ln for ln in lines if ln is not None)


def block_md(b: Blk) -> str:
    if b.kind == "heading":
        chars = [c for r, nxt in zip(b.rows, b.rows[1:] + [None]) for c in
                 (r.chars + ([space_after(r.chars[-1])] if nxt and not is_cjk(r.chars[-1].c) else []))]
        t = _text(chars, plain_bold=True)
        return "#" * b.level + " " + re.sub(r"#+$", lambda m: "\\" + m.group(0), t)
    if b.kind == "para":
        pad = ' ' * b.list_indent
        return pad + _hard(_lines_md(b)).replace('\n', '\n' + pad)
    if b.kind == "item":
        pad = "   " * b.level
        body = _hard(_lines_md(b)).replace("\n", "\n" + pad + " " * (len(b.marker) + 1))
        return f"{pad}{b.marker} {body}"
    if b.kind == "quote":
        parts = []
        for ln in _lines_md(b):
            parts.append(">" if ln is None else "> " + ln)
        out = []
        for i, p in enumerate(parts):
            nxt = parts[i + 1] if i + 1 < len(parts) else ">"
            out.append(p + ("\\" if p != ">" and nxt != ">" else ""))
        return "\n".join(out)
    if b.kind == "code":
        run = max((len(m) for m in re.findall(r"`+", b.md)), default=0)
        fence = "`" * max(3, run + 1)
        lang = b.lang or ("json" if b.md.lstrip()[:1] in "{[" else "")
        return f"{fence}{lang}\n{b.md}\n{fence}"
    if b.kind == "table":
        return render_table(b.grid)
    if b.kind == "image":
        return b.md
    if b.kind == "math":
        return "$$\n" + b.md + "\n$$"
    if b.kind == "toc":
        xs: list[float] = []
        for r in b.rows:
            if not any(abs(r.x0 - x) <= 4 for x in xs):
                xs.append(r.x0)
        xs.sort()
        out = []
        for r in b.rows:
            lvl = max(i for i, x in enumerate(xs) if x <= r.x0 + 4)
            t = _TOC_TAIL.sub("", _text(r.chars)).strip()
            if t:
                out.append("  " * lvl + "- " + t)
        return "\n".join(out)
    return ""


def to_markdown(blocks: list[Blk]) -> str:
    out: list[str] = []
    prev: Blk | None = None
    for b in blocks:
        md = block_md(b)
        if not md.strip():
            continue
        if out:
            tight = (prev.kind == "item" and b.kind in ("item",)) or (prev.kind == b.kind == "toc")
            out.append("\n" if tight else "\n\n")
        out.append(md)
        prev = b
    return "".join(out).rstrip() + "\n"
