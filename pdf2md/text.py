"""字符级规范化与分类。"""
from __future__ import annotations

import unicodedata

from ._radicals import TABLE as _RADICALS

# 列表符号：PDF 里的项目符号字形，转换为 Markdown 列表标记后不再保留原字形
BULLETS = set("•●○◦▪▫■□◆◇►▶‣⁃∙·–—-*➢➤✓✔")
# 常见 Wingdings / Symbol 私有区项目符号
_PUA_BULLETS = {"\uf06c": "\u2022", "\uf0b7": "\u2022", "\uf0a7": "\u25aa", "\uf0d8": "\u27a2", "\uf0fc": "\u2713", "\uf06e": "\u25a0"}
_DROP = {"\u200b", "\u200c", "\u200d", "\u2060", "\ufeff", "\xad"}
_SPACES = {"\xa0", "\u2002", "\u2003", "\u2009", "\u202f", "\u2007", "\u2008", "\u200a"}


def norm_char(c: str) -> str:
    """单个字形的规范化：部首还原、私有区符号、零宽字符、各类空白。"""
    if c in _DROP:
        return ""
    if c in _SPACES or c == "\t":
        return " "
    if c in _PUA_BULLETS:
        return _PUA_BULLETS[c]
    o = ord(c)
    if 0x2F00 <= o <= 0x2FDF or 0x2E80 <= o <= 0x2EFF:
        return c.translate(_RADICALS)
    if 0xFB00 <= o <= 0xFB06:  # 拉丁连字 ﬁ ﬂ
        return unicodedata.normalize("NFKC", c)
    return c


def is_cjk(c: str) -> bool:
    if not c:
        return False
    o = ord(c[0])
    return (0x2E80 <= o <= 0x9FFF or 0xAC00 <= o <= 0xD7AF or 0xF900 <= o <= 0xFAFF
            or 0xFF00 <= o <= 0xFFEF or 0x3000 <= o <= 0x303F or 0x20000 <= o <= 0x3134F)


def is_punct(c: str) -> bool:
    """CommonMark 意义上的标点（ASCII 标点或 Unicode P*/S* 类）。"""
    if not c:
        return False
    return unicodedata.category(c)[0] in "PS"


def is_word(c: str) -> bool:
    return bool(c) and not c.isspace() and not is_punct(c)


def display_width(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in s)


def is_pua(c: str) -> bool:
    o = ord(c)
    return 0xE000 <= o <= 0xF8FF or 0xF0000 <= o <= 0x10FFFD


SENT_END = set("。！？；：.!?;:）)」』】》\"”'’")
