"""行内格式：粗体、斜体、删除线、上下标、行内代码、链接，以及 Markdown 转义。"""
from __future__ import annotations

import html
import re
import unicodedata
from urllib.parse import quote

from .model import Char

_URL = re.compile(r"https?://\S+")
_BARE_URL = re.compile(r"https?://[^\s<>\u3000-\u303f\u3400-\u9fff\uff00-\uffef]+")


def escape_md(s: str, cell: bool = False) -> str:
    """转义会被 Markdown 误解的字符；词内下划线（snake_case）不会触发强调，保留原样。"""
    out = []
    for i, c in enumerate(s):
        prev = s[i - 1] if i else " "
        nxt = s[i + 1] if i + 1 < len(s) else " "
        if c in "\\`*$":
            out.append("\\" + c)
        elif c == "_" and not (prev.isalnum() and nxt.isalnum()):
            out.append("\\_")
        elif c == "<" and (nxt.isalpha() or nxt in "/!?"):
            out.append("\\<")
        elif c in "[]":
            out.append("\\" + c)
        elif c == "|" and cell:
            out.append("\\|")
        else:
            out.append(c)
    return "".join(out)


def escape_lead(s: str) -> str:
    """段首会被当成标题、引用、列表、分隔线的写法，转义掉首个符号。"""
    m = re.match(r"(\s*)(\d{1,9})([.)])(\s|$)", s)
    if m:
        return s[:m.end(2)] + "\\" + s[m.end(2):]
    if re.match(r"\s*([#>+=]|[-*](\s|$)|-{3,}|={3,})", s):
        i = len(s) - len(s.lstrip())
        return s[:i] + "\\" + s[i:]
    return s


def _style(c: Char) -> tuple:
    return (c.bold, c.italic, c.strike, c.code, c.link, c.script, c.image, c.image_text)


def asset_url(rel: str, name: str) -> str:
    """资源文件名可含空格、括号和 #；统一编码，空目录不生成网站根路径。"""
    return quote((rel.rstrip("/") + "/" if rel else "") + name, safe="/:")


def runs(chars: list[Char]) -> list[tuple[tuple, str]]:
    """按样式切段。空格跟随前一段，免得「**粗体 **」这种不闭合的写法。"""
    out: list[list] = []
    for c in chars:
        st = _style(c)
        if out and not c.image and not out[-1][0][6] and (out[-1][0] == st or c.c.isspace()):
            out[-1][1].append(c.c)
        else:
            out.append([st, [c.c]])
    return [(st, "".join(t)) for st, t in out]


def _wrap(text: str, mark: str) -> str:
    """边缘标点放到强调符外，避免「**标签：**正文」不满足 CommonMark 侧界规则。"""
    def edge(c):
        return c.isspace() or (unicodedata.category(c).startswith('P') and c not in '*~`\\')
    i, j = 0, len(text)
    while i < j and edge(text[i]):
        i += 1
    while j > i and edge(text[j - 1]):
        j -= 1
    if i == j:
        return text
    return text[:i] + mark + text[i:j] + mark + text[j:]


def _bare_links(text: str, cell: bool) -> str:
    """无链接注释的网址显式界定终点，中文句号不进入渲染器生成的 href。"""
    parts, start = [], 0
    for m in _BARE_URL.finditer(text):
        url = m.group().rstrip('.,;:!?')
        while url.endswith(')') and url.count(')') > url.count('('):
            url = url[:-1]
        parts.append(escape_md(text[start:m.start()], cell))
        parts.append('<' + url.replace('|', '%7C') + '>')
        start = m.start() + len(url)
    parts.append(escape_md(text[start:], cell))
    return ''.join(parts)


def render(chars: list[Char], plain_bold: bool = False, cell: bool = False) -> str:
    """一串字转成 Markdown 行内文本。plain_bold：整行粗体的标题不再加 **。"""
    parts = []
    for (bold, italic, strike, code, link, script, image, image_text), text in runs(chars):
        if image:
            parts.append(f"![{escape_md(text, cell)}]({image})")
            if image_text:
                parts.append(_image_quote(image_text, cell))
            continue
        if code:
            core = text.strip()
            tick = "``" if "`" in core else "`"
            pad = " " if core.startswith("`") or core.endswith("`") else ""
            t = text.replace(core, f"{tick}{pad}{core}{pad}{tick}", 1) if core else text
        else:
            t = escape_md(text, cell) if link else _bare_links(text, cell)
            mark = ('**' if bold and not plain_bold else '') + ('*' if italic else '')
            if mark:
                t = _wrap(t, mark)
            if strike:
                t = _wrap(t, "~~")
        if script in ("sup", "sub"):
            core = t.strip()
            if core:
                t = t.replace(core, f"<{script}>{core}</{script}>", 1)
        if link:
            core = text.strip()
            m = _URL.search(core)
            if not script and (core == link or _URL.fullmatch(core) and core.rstrip("/") == link.rstrip("/")):
                t = text.replace(core, f"<{link}>", 1)
            elif m and m.group(0).rstrip("/") == link.rstrip("/") and not (bold or italic or strike or script):
                # 链接框把前面的「测试环境：」也框进去了：只把网址做成链接
                t = escape_md(text[:text.index(m.group(0))], cell) + f"<{link}>" + escape_md(
                    text[text.index(m.group(0)) + len(m.group(0)):], cell)
            else:
                t = f"[{t.strip()}]({link.replace(' ', '%20').replace(')', '%29')})"
        parts.append(t)
    return "".join(parts)


def render_html(chars: list[Char]) -> str:
    """HTML 表格单元格里用的行内文本（Markdown 语法在 HTML 块里不生效）。"""
    parts = []
    for (bold, italic, strike, code, link, script, image, image_text), text in runs(chars):
        if image:
            parts.append(f'<img src="{html.escape(image, quote=True)}" alt="{html.escape(text, quote=True)}">')
            if image_text:
                parts.append(_image_quote(image_text, False))
            continue
        t = html.escape(text, quote=False)
        if code:
            t = f"<code>{t}</code>"
        if bold:
            t = f"<b>{t}</b>"
        if italic:
            t = f"<i>{t}</i>"
        if strike:
            t = f"<s>{t}</s>"
        if script in ("sup", "sub"):
            t = f"<{script}>{t}</{script}>"
        if link:
            t = f'<a href="{html.escape(link)}">{t}</a>'
        parts.append(t)
    return "".join(parts)


def _image_quote(text: str, pipe: bool) -> str:
    content = "<br>".join(html.escape(line) for line in text.splitlines())
    if pipe:
        content = content.replace("|", "&#124;")
    return "<blockquote>" + content + "</blockquote>"
