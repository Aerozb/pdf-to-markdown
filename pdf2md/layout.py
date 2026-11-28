"""行聚合与表格识别：字符按基线聚成行；线段按网格归并、每个连通分量是一张表。"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter

from .extract import PageRaw
from .rules import rule_tables
from .model import Cell, Char, Line, Seg, Table

_JOIN_GAP = 4.0        # 同一基线上相隔超过该距离不合并为一行
# 视觉行聚类容差（字心）：表头行距约一字高，同一行内下伸部摆动不超过半个字高
_ROW_HALF = 4.0
_WORD_GAP = 0.5      # 字框间隙超过这么多个字高才算断开
_LONG = 200.0        # 超过该长度的线一定是真边框，不受相接判定影响
_TOP_ROWS = 2          # 表格上方的短横线在该行数内判定为表格分界（分列的表头行）

# ---------------------------------------------------------------- 行聚合

def make_lines(chars: list[Char]) -> list[Line]:
    """按基线聚成行；同基线但水平间隔过大的会另起一行。"""
    # 退化情况：PDF 把整行文本塞进一个字形里（个别生成的 PDF 中文字体整行一个 char），
    # 字形框横跨整行甚至多行。这种字符宽高比异常，不能按基线聚合，整块原样输出。
    odd = [c for c in chars if c.x1 - c.x0 > 1.8 * c.size and c.c.strip()]
    if odd:
        skip = {id(c) for c in chars if not c.c.strip()}
        rest = sorted((c for c in chars if id(c) not in skip), key=lambda c: (c.y0, c.x0))
        out, run = [], []
        for c in rest:
            if run and abs(c.y0 - run[-1].y0) < 2 and (c.x1 - c.x0 > 1.8 * c.size or c.c is run[-1].c):
                run.append(c)
                continue
            if run:
                out.append(_mkline(run))
            run = [c]
        if run:
            out.append(_mkline(run))
        return merge_odd(out)
    if not chars:
        return []
    # 先按基线聚类，再在每一类里按 x 排、按间隙切开。不能直接按 (基线, x) 排序后逐字
    # 接：左右两栏的基线差零点几，排序后两栏的字交替出现，间隙判断永远看不到栏间空白。
    bands: list[list[Char]] = []
    for c in sorted(chars, key=lambda c: c.base):
        if bands:
            ref = bands[-1][0]
            # 与首字符比而不是与上一个比：渐变的基线漂移（倾斜/错位排版）也能归成一行
            if abs(c.base - ref.base) < max(0.35 * min(c.size, ref.size), 0.8):
                bands[-1].append(c)
                continue
        bands.append([c])
    groups: list[list[Char]] = []
    for band in bands:
        band.sort(key=lambda c: c.x0)
        start = len(groups)
        for c in band:
            if len(groups) > start and c.x0 - max(p.x1 for p in groups[-1][-3:]) < _JOIN_GAP:
                groups[-1].append(c)
            else:
                groups.append([c])
    return [_mkline(g) for g in _attach_scripts(groups)]

def _attach_scripts(groups: list[list[Char]]) -> list[list[Char]]:
    """小字号且贴着正常字右侧的错位基线才是上下标，独立小字行保持独立。

    先完成普通分组再归附，避免上标的基线把左右两段正文切开；不允许上下标
    再收别的上下标，否则几行阶梯排版会被连锁并成一行。
    """
    # 位移较小的下标可能已经进入正文基线带，仍要保留它的行内语义。
    for group in groups:
        seen: list[Char] = []
        for c in sorted(group, key=lambda c: c.x0):
            if seen:
                previous = seen[-1]
                if (previous.script and abs(c.base - previous.base) < 0.2 * c.size
                        and c.size <= 1.1 * previous.size and c.x0 - previous.x1 < 0.4 * c.size):
                    c.script = previous.script
            for anchor in reversed(seen[-8:]):
                if not anchor.c.strip() or c.size > 0.82 * anchor.size:
                    continue
                shift = (c.base - anchor.base) / anchor.size
                gap = c.x0 - anchor.x1
                if not -0.12 * anchor.size <= gap <= 0.42 * anchor.size:
                    continue
                if not anchor.script:
                    if -0.85 <= shift <= -0.18:
                        c.script = "sup"
                    elif 0.16 <= shift <= 0.5:
                        c.script = "sub"
                if c.script:
                    break
            seen.append(c)
    choices: dict[int, tuple[int, str]] = {}
    for i, group in enumerate(groups):
        vis = [c for c in group if c.c.strip()]
        if not vis or len(vis) > 12:
            continue
        small = max(c.size for c in vis)
        left, right = min(c.x0 for c in vis), max(c.x1 for c in vis)
        base = sum(c.base for c in vis) / len(vis)
        candidates = []
        for j, host in enumerate(groups):
            if i == j:
                continue
            anchors = [c for c in host if c.c.strip() and not c.script and small <= 0.82 * c.size]
            for anchor in anchors:
                shift = (base - anchor.base) / anchor.size
                tag = "sup" if -0.85 <= shift <= -0.18 else "sub" if 0.16 <= shift <= 0.5 else ""
                gap = left - anchor.x1
                if (tag and -0.12 * anchor.size <= gap <= 0.42 * anchor.size
                        and right - left <= 3 * anchor.size
                        and left >= anchor.x0 + 0.25 * anchor.size):
                    candidates.append((abs(gap) + abs(shift) * anchor.size * 0.1, j, tag))
        if candidates:
            _, host, tag = min(candidates)
            choices[i] = (host, tag)
    if not choices and not any(c.script for g in groups for c in g):
        return groups
    # 主字号一致的左右正文片段可能被上下标撑开；并回后再按实际字框连接一次。
    for i, (j, tag) in list(choices.items()):
        if j in choices:
            del choices[i]
            continue
        for c in groups[i]:
            c.script = tag
        groups[j].extend(groups[i])
    out = [g for i, g in enumerate(groups) if i not in choices]
    merged: list[list[Char]] = []
    def order(group):
        base = next((c.base for c in group if not c.script), group[0].base)
        return round(base, 1), min(c.x0 for c in group)

    for group in sorted(out, key=order):
        host = [c for c in group if not c.script] or group
        for prev in reversed(merged[-3:]):
            refs = [c for c in prev if not c.script] or prev
            if (any(c.script for c in group + prev)
                    and abs(host[0].base - refs[0].base) < max(0.35 * min(host[0].size, refs[0].size), 0.8)
                    and 0 <= min(c.x0 for c in group) - max(c.x1 for c in prev) < _JOIN_GAP):
                prev.extend(group)
                break
        else:
            merged.append(group)
    return merged


def merge_odd(lines: list[Line]) -> list[Line]:
    """把单个超宽字形独占的一行并回相邻行（同页、紧邻、水平区间相交）。"""
    res: list[Line] = []
    for ln in lines:
        wide = sum(1 for c in ln.chars if c.x1 - c.x0 > 1.8 * c.size)
        if res and wide and len(ln.chars) <= wide + 1:
            p = res[-1]
            same = sum(1 for c in ln.chars if c.x1 - c.x0 <= 1.8 * c.size)
            if same == 0 or (p.y1 > ln.y0 and ln.x1 > p.x0 and ln.x0 < p.x1):
                res[-1] = _mkline(p.chars + ln.chars)
                continue
        elif res and len(res[-1].chars) and sum(1 for c in res[-1].chars if c.x1 - c.x0 > 1.8 * c.size) and len(ln.chars) <= 2:
            res[-1] = _mkline(res[-1].chars + ln.chars)
            continue
        res.append(ln)
    return res

def _mkline(chars: list[Char]) -> Line:
    chars.sort(key=lambda c: c.x0)
    normal = [c for c in chars if not c.script] or chars
    base = Counter(round(c.base, 1) for c in normal).most_common(1)[0][0]
    size = max(c.size for c in chars)
    return Line(chars, min(c.x0 for c in chars), min(c.y0 for c in chars),
                max(c.x1 for c in chars), max(c.y1 for c in chars), base, size)

# ---------------------------------------------------------------- 表格识别

def _merge_positions(vals: list[float], tol: float = 1.6) -> list[float]:
    out: list[list[float]] = []
    for v in sorted(vals):
        if out and v - out[-1][-1] <= tol:
            out[-1].append(v)
        else:
            out.append([v])
    return [sum(g) / len(g) for g in out]

def _merge_twins(vals: list[float], vs: list[Seg], near: float = 6.0) -> list[float]:
    """把“几乎重合、但各自只覆盖表格的一部分”的两条竖线并成一条。

    栏宽被微调过时，同一个列边界会留下相差 1~3pt 的两条线，一条管上半段、一条管
    下半段（跨度 40pt 对 85pt）。真正的双线（如 3pt 宽的左右边框）两条线都是贯穿
    整张表的，跨度一样长。所以挨得很近的两条线里，跨度明显短的那条就是多余的。
    """
    out = list(vals)
    # 每个位置附近（0.3pt 内）的竖线只取一次：vals 里同一位置重复很多次，原先每对 p、q 都把
    # vs 两两配一遍（整页几百条竖线时一页上千万次比较）。按位置排序后二分取窗口，窗口放宽
    # 一点再用原条件筛，结果与逐条比较完全相同
    order = sorted(vs, key=lambda s: s.pos)
    keys = [s.pos for s in order]
    memo: dict[float, list[Seg]] = {}

    def at(x: float) -> list[Seg]:
        if x not in memo:
            lo = bisect_left(keys, x - 0.3 - 1e-6)
            hi = bisect_right(keys, x + 0.3 + 1e-6)
            memo[x] = [s for s in order[lo:hi] if abs(s.pos - x) <= 0.3]
        return memo[x]

    def span(x: float) -> float:
        return max((s.a1 - s.a0 for s in at(x)), default=0.0)

    ordered = sorted(out)      # out 有删除时才重排
    for p in list(vals):
        if p not in out:
            continue                  # 已经作为更短的那条被并掉了
        span_p = span(p)
        # 只有 p 右边 near 以内的 q 才可能配对：二分取这一段（放宽一点，仍用原条件判）
        lo = bisect_left(ordered, p + 0.5 - 1e-6)
        hi = bisect_right(ordered, p + near + 1e-6)
        for q in ordered[lo:hi]:
            if not 0.5 < q - p <= near:
                continue
            span_q = span(q)
            if span_q <= 0:
                continue
            # 双线得是同一张表里上下接着的两段；隔着正文的上下两张表各有一条，不算
            if not any(a.a0 <= b.a1 + 3 and b.a0 <= a.a1 + 3 for a in at(p) for b in at(q)):
                continue
            if span_p < span_q * 0.9:
                out.remove(p)
            else:
                out.remove(q)
            ordered = sorted(out)
            break
    return out

def _seg_rect(s: Seg) -> tuple:
    if s.horiz:
        return (s.a0, s.pos - s.width / 2, s.a1, s.pos + s.width / 2)
    return (s.pos - s.width / 2, s.a0, s.pos + s.width / 2, s.a1)

def _near(vals: list[float], v: float, tol: float = 1.6) -> int | None:
    best, bd = None, tol
    for i, u in enumerate(vals):
        d = abs(u - v)
        if d <= bd:
            best, bd = i, d
    return best

def _cover(grid: list[float], a: float, b: float) -> list[int]:
    return [i for i, v in enumerate(grid) if a - 1 <= v <= b + 1]

def _top_rows(hget, vget, W: int, H: int) -> int:
    """表格顶部属于表头的行数。

    分列的表头行中间有短横线（左右两端都画，只覆盖表头行）；每个格各自画小方块的
    表格则一格格画长横线，只有右端；固定行（跨整行合并）上方是整格色块，没有格间横线。
    hget(r, c)、vget(r, c) 分别问「第 r 条横线在第 c 列上画了吗」「第 r 行第 c 列左边有竖线吗」。
    """
    for r in range(min(_TOP_ROWS, H)):
        n = W - 1
        both = hget(r, 0) and hget(r, n)
        bars = sum(1 for c in range(1, n) if vget(r, c))
        if not (both or bars >= 2):
            return r
    return 0

def _rule_rows(ci, ys, hbar) -> int:
    """看行框线的粗细认表头行数；认不出来返回 0。

    Word 做表头时习惯在表头下方补一条通长的粗横线（约 2pt），比正文行的 0.75pt
    框线粗一倍多。这是纯框线几何之外唯一的排版约定，用于表头与正文框线形状完全
    一致的表格。只认通长（横跨整张表）的粗线，且表头不超过 _TOP_ROWS 行。
    """
    for k in range(1, min(_TOP_ROWS, len(ci)) + 1):
        if hbar(ci[k]):
            return k
    return 0

def _long(s: Seg) -> bool:
    return s.a1 - s.a0 > _LONG

# 表头常用词。Word 导出的接口文档表格表头与正文行框线形状完全一样，只能靠文字认。
# 表头行末尾常带一个 EN 空格（换行处的软空格），判定与显示前都要剥掉。
_RULE_MIN = 1.5

_WORD_SEP = frozenset(" \t\n\r\u2002\u3000")

# 表头行得分下限：只认出一个短栏名（「域名」这类 2 字词按 6 分算）也够作表头
_HEAD_MIN = 6

def _longest_run(cs: list[Char]) -> int:
    """一行里最长的一段连续汉字（字框之间几乎不留空）。

    先按 x 排序：同一行里表头的竖排栏名会来回折行（「域 名 / 描 述」），按阅读顺序
    排出来的「域 名 描 述」是连着的，按 x 排开就是「域 名 … 描 述」两段。
    """
    run = best = 0
    prev = None
    for ch in sorted(cs, key=lambda c: c.x0):
        if prev is not None and ch.x0 - prev.x1 <= 1.0 and _is_cjk(ch.c) and _is_cjk(prev.c):
            run += 1
        else:
            run = 1 if _is_cjk(ch.c) else 0
        best = max(best, run)
        prev = ch
    return best


_HEAD_WORDS = (
    "参数名称", "参数名", "参数说明", "参数类型", "参数值", "参数", "字段名称",
    "字段名", "字段说明", "字段", "字段类型", "说明", "备注", "是否必须",
    "是否必填", "必填", "类型", "名称", "描述", "序号", "编号", "取值",
    "示例", "默认值", "长度", "名称说明", "返回码", "返回参数", "错误码",
    "域名描述", "域名", "必选", "是否必选",
)

def _row_texts(chars, xs, cj, ci, ys) -> list[list[Char]]:
    """把表格候选区内的字按网格行分组（横线位置都不管，只看纵向归属）。"""
    H = len(ci) - 1
    out: list[list[Char]] = [[] for _ in range(H)]
    if H < 1:
        return out
    inside = [ch for ch in chars
              if xs[cj[0]] - 1 <= ch.cx <= xs[cj[-1]] + 1]
    for ch in inside:
        if ch.c.isspace():
            continue
        r = _locate(ys, ci, ch.cy)
        # 落在首条横线上方的字不算第一行：表格上方的说明句字框常压下半个字，
        # 字心越过横线，混进来会把整行表头认成正文
        if r == 0 and ch.cy < ys[ci[0]]:
            continue
        if 0 <= r < H:
            out[r].append(ch)
    return out

def _is_cjk(ch: str) -> bool:
    """汉字。表头词前后只认纯汉字，带数字、标点或英文的都是正文句子。"""
    return "一" <= ch <= "鿿"

def _head_score(cs: list[Char]) -> int:
    """一行文字像表头的程度；不像表头返回 0。

    yl.pdf 这类 Word 导出表格的表头没有稳定几何特征：表头列的竖线常一路贯穿全表，
    表头底横线也和正文行底横线形状相同，框线完全分不出来，只能用文字信号。

    表头词在正文里也会出现，差别在“名字”：表头是“参数名称 / 是否必选”这种纯中文短词，
    正文是“长度不超过128位”“类型：String”“错误码errCode”这种带数字、标点或英文的长句。
    所以取匹配处前后各两个字，整段都是汉字才算分。
    """
    text = "".join(ch.c for ch in cs)
    score = 0
    for w in _HEAD_WORDS:
        k = text.find(w)
        while k >= 0:
            name = text[max(0, k - 2):k + len(w) + 2]
            if all(_is_cjk(ch) for ch in name):
                score += len(name)
            k = text.find(w, k + 1)
    return score

def _pure_cjk(cs: list[Char]) -> bool:
    """整行是不是只有汉字（竖排表头的碎片行）。带数字、英文、标点的都是正文。"""
    return bool(cs) and all(_is_cjk(ch.c) for ch in cs)


def _head_rows(chars, xs, cj, ci, ys) -> int:
    """表格最上面有几行是表头。判不出来返回 0。

    表头就是候选区最上面那几行：表头上方没有别的字。把各行的表头得分算出来，
    先在同样的最高分行里定表头，再往上收被拆成上下两段的竖排表头（「序」/「号」）。
    """
    rows = _row_texts(chars, xs, cj, ci, ys)
    scores = [_head_score(cs) for cs in rows]
    best = 0
    starts = []
    for k, s in enumerate(scores):
        if s > best:
            best, starts = s, [k]
        elif s and s == best:
            starts.append(k)
    if not starts or best < _HEAD_MIN:
        return 0
    # 表头后面必须跟着正文行：整张表只有表头文字，是文字挤压后的残片，不是表格
    if all(scores):
        return 0
    # 纯中文表头（「序号 / 域名描述 / 是否必选」）得分落在同一水平上；上下拆成两行的
    # 竖排表头（「序 / 号」）次行只认得出「说明」「备注」这类词的一半，分数低一截，
    # 所以从最高分那一行往上收同种的相邻行。
    while starts[0] - 1 >= 0:
        k = starts[0] - 1
        s = scores[k]
        if s and s >= best * 0.4 and _pure_cjk(rows[k]):
            starts.insert(0, k)
        else:
            break
    start = starts[0]
    # 候选区越往下越可能是正文；表头上方还压着别的字（说明句、上一段正文），
    # 也不是从表头起来的表。
    if start > 2:
        return 0
    T = len(starts)
    for k in range(starts[-1] + 1, len(rows)):
        s = scores[k]
        if s < best * 0.4:
            break
        T = k - start + 1
        if T >= _TOP_ROWS:
            break
    if T <= 0:
        return 0
    # 表头窗口必须排得像表头。按小写字母数看：只有表头行和正文被拆散时，才会出现
    # “序号域名描述…1错误码errCode”这种把正文一格粘上来的长行，里面全是 camelCase
    # 字段名；真正的表头行最多带几个首字母大写的英文列名。按列均摊：表头列少时
    # 整行少几个字母是正常的，不能拿整行总数卡。
    if len(cj) > 1:
        # 表头靠竖排栏名拼分时，一行里下多上少（「序 域 名 描 长 是 否」/「号 述 度 必 选」），
        # 小写字母自然就多；所以按「表头里最空的那一行」判断，并给竖排留出 1/4 的余量。
        top = [cs for cs in rows[start:start + T] if _head_score(cs) >= best * 0.4]
        low = min(sum(1 for ch in cs if ch.c.islower() and not ch.c.isspace())
                  for cs in top)
        limit = (len(cj) - 1) * 3
        # 表头行比正文行短得多：一行表头顶多排得下各列的栏名，
        # 比正文最多那一行还长就是表头与正文挤在一起了
        if (len(rows) - start - T > 2
                and len(rows[start]) > max([len(cs) for cs in rows[start + 1:]] or [0])):
            return 0
        if low > limit:
            return 0
        # 表头的分数来自竖排栏名（「序」「号」各占一行），横向上一行就只排得下几个字；
        # 正文行是整句描述，连着好几十个字都不带空格。表头里偶尔夹进一个字段名
        # （「域名类型String」），也不算整句。
        if _longest_run(rows[start]) > 20:
            return 0
    T = _head_span(rows, scores, best)
    return T if start + T <= len(rows) else 0

def _head_span(rows: list[list[Char]], scores: list[int], best: int) -> int:
    """表头行数。竖排表头一行打不住时往下多收几行。

    「序 域 名 描 述 / 号 域 名 类 型 / 长 度 / 是 否 必 选」这类竖排表头一行只排得下
    几个字，表头自己就有三四行；只看分数会把它当成一行，剩下的行当成正文混进第一行
    数据里。补收的条件是紧跟着的下一行本身也是纯中文的表头碎片。
    """
    # 表头自己的行长：第一行就是整排栏名的全角，后面几行只写进几个字的窄栏
    cap = max(4 * (len(rows[0]) // 8), 8)
    T = 1
    limit = min(len(rows) - 1, _TOP_ROWS + 2)
    while T < limit:
        s = scores[T]
        if s >= best * 0.4 and _pure_cjk(rows[T]) and len(rows[T]) <= cap:
            T += 1
        else:
            break
    return T


def _touching(hs: list[Seg], vs: list[Seg], tol: float = 1.2):
    """返回判定函数：线段两端至少接上两处没有。同向线端点对齐、垂直线的位置落在本线
    范围内各算一处。

    逐条线去和整页的线比是平方级（表格密的页上千条线，每次建表都要算）。这里按端点、
    按位置排好序，二分只看端点附近的那几条；窗口放宽一点再用原条件筛，结果与逐条
    比较完全相同。凑够两处就停。
    """
    def index(group: list[Seg]):
        by0 = sorted(range(len(group)), key=lambda i: group[i].a0)
        by1 = sorted(range(len(group)), key=lambda i: group[i].a1)
        return (group, by0, [group[i].a0 for i in by0], by1, [group[i].a1 for i in by1],
                sorted(o.pos for o in group))

    h_idx, v_idx = index(hs), index(vs)
    wide = tol + 1e-6

    def joined(s: Seg) -> bool:
        lo, hi = s.a0, s.a1
        same, cross = (h_idx, v_idx) if s.horiz else (v_idx, h_idx)
        # 垂直线：位置落在 [lo - tol, hi + tol] 里的条数，二分直接数
        pos = cross[5]
        n = max(0, bisect_right(pos, hi + tol) - bisect_left(pos, lo - tol))
        if n >= 2:
            return True
        group, by0, a0s, by1, a1s, _ = same
        hit: set[int] = set()
        for order, keys in ((by0, a0s), (by1, a1s)):
            for x in (lo, hi):
                for k in range(bisect_left(keys, x - wide), bisect_right(keys, x + wide)):
                    i = order[k]
                    o = group[i]
                    if i in hit or o is s:
                        continue
                    if (abs(o.a0 - lo) <= tol or abs(o.a1 - hi) <= tol
                            or abs(o.a0 - hi) <= tol or abs(o.a1 - lo) <= tol):
                        hit.add(i)
                        if n + len(hit) >= 2:
                            return True
        return False

    return joined

class _Grid:
    """同类线段合并后按网格边归并；每个连通分量就是一个表格候选。"""

    def __init__(self, raw: PageRaw):
        self.raw = raw
        self._region: tuple | None = None  # 只用这个范围里的线段重算（单表重建）
        self.cont_top: float | None = None  # 顶边在这之上的表是上一页的续表，没有表头
        # 只画横线的表格补出来的竖线（页面上没有一条竖线时才补）
        self._ruled: list[Seg] = rule_tables(raw.segs, raw.chars)
        self._cindex: tuple | None = None   # 字按字心 y 排好的索引，见 _chars_in

    def build(self) -> list[Table]:
        return self._tables()

    def _chars_in(self, y0: float, y1: float) -> list[Char]:
        """字心 y 落在 [y0, y1] 的字，保持 raw.chars 里的原顺序。

        每张表都要按行带、表头带、正文带把整页的字筛好几遍（行数 × 整页字数）。按字心排一次
        序，二分取一段再按原序号排回来；窗口放宽一点再用原条件筛，结果与整页逐字筛相同。
        """
        chars = self.raw.chars
        if self._cindex is None or self._cindex[0] is not chars:
            order = sorted(range(len(chars)), key=lambda i: chars[i].cy)
            self._cindex = (chars, order, [chars[i].cy for i in order])
        _, order, keys = self._cindex
        lo = bisect_left(keys, y0 - 1e-6)
        hi = bisect_right(keys, y1 + 1e-6)
        return [chars[i] for i in sorted(order[lo:hi]) if y0 <= chars[i].cy <= y1]

    @staticmethod
    def _pick(tables: list[Table], rects) -> Table | None:
        """重算出来的几张表里，找回原先那张（左边框对齐、纵向有重叠）。"""
        rx0 = min(r[0] for r in rects)
        y0, y1 = min(r[1] for r in rects), max(r[3] for r in rects)
        for t in tables:
            if abs(t.x0 - rx0) <= 1 and t.y0 <= y1 - 1 and t.y1 >= y0 + 1:
                return t
        return None

    def _tables(self) -> list[Table]:
        segs = [s for s in self.raw.segs if not getattr(s, "used", False)]
        segs += self._ruled
        if self._region is not None:
            rx0, ry0, rx1, ry1 = self._region
            segs = [s for s in segs for r in (_seg_rect(s),)
                    if r[2] >= rx0 - 1 and r[0] <= rx1 + 1 and r[3] >= ry0 - 1 and r[1] <= ry1 + 1]
        # 线条位置只统计「至少和另一条线相接」的线：Word 导出的表格常见每个单元格
        # 各自画一个填充小方块，方块之间留 0.8pt 缝（并非真正的单元格分界），
        # 若也计入位置，会凭空多出许多细窄的假列，把字拆散、把表拉宽到页面右侧。
        # 一条两端都接上别的线的才算；只接一头的仍可能是行首色条、下划线条，不计位置。
        hs = [s for s in segs if s.horiz]
        vs = [s for s in segs if not s.horiz]
        self._vs = vs
        self._hs = hs
        # Word 把某一段的栏宽改动了一点点，换页/分段后同一个列边界会落在相差 1~3pt 的
        # 两个位置上，两段各画一条竖线。并查集会竖着把两条线接成同一个连通分量，
        # 于是两条线之间挤出一列不到 3pt 的假列，表头和正文都被错开一格。
        # 按列边界的竖线跨度把这种“几乎挨着的双线”并成一条：两条都不会各自贯穿整表。
        joined = _touching(hs, vs)
        xs = _merge_positions(_merge_twins(
            [s.pos for s in vs if _long(s) or joined(s)], vs))
        # 横线只认两端都画到的：整格色块加左边缘框的表格，每行只有右端一条通长横线，
        # 若把它当分界行，会在行中间切一刀。
        ys = _merge_positions([s.pos for s in hs if _long(s) or joined(s)])
        if len(xs) < 2 or len(ys) < 2:
            return []
        h_edges: dict[tuple[int, int, int], list[Seg]] = {}
        v_edges: dict[tuple[int, int, int], list[Seg]] = {}
        for s in segs:
            r = _seg_rect(s)
            if s.horiz:
                i = _near(ys, s.pos)
                cov = _cover(xs, r[0], r[2]) if i is not None else []
                if len(cov) < 2:
                    continue
                for a, b in zip(cov, cov[1:]):
                    h_edges.setdefault((i, a, b), []).append(s)
            else:
                j = _near(xs, s.pos)
                top = r[1]
                # 页顶切开的续表：竖线从被裁掉的上一行下沿才开始画，横线却画在页边上
                if top < 0.09 * self.raw.height and ys[0] <= 1 and top - ys[0] < 0.09 * self.raw.height:
                    top = ys[0]
                cov = _cover(ys, top, r[3]) if j is not None else []
                if len(cov) < 2:
                    continue
                for a, b in zip(cov, cov[1:]):
                    v_edges.setdefault((j, a, b), []).append(s)
        if len(h_edges) < 2 or len(v_edges) < 2:
            return []
        nx = len(xs)
        parent = list(range(len(ys) * nx))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        comp_segs: dict[int, list[Seg]] = {}
        for (i, a, b), ss in h_edges.items():
            union(i * nx + a, i * nx + b)
        for (j, a, b), ss in v_edges.items():
            union(a * nx + j, b * nx + j)
        for (i, a, b), ss in h_edges.items():
            comp_segs.setdefault(find(i * nx + a), []).extend(ss)
        for (j, a, b), ss in v_edges.items():
            comp_segs.setdefault(find(a * nx + j), []).extend(ss)
        tables = []
        for root, ss in comp_segs.items():
            t = self._table(root, ss, h_edges, v_edges, xs, ys, nx, find)
            if t:
                tables.append(t)
        tables.sort(key=lambda t: (round(t.y0), t.x0))
        return tables

    def _table(self, root, ss, h_edges, v_edges, xs, ys, nx, find):
        rects = [_seg_rect(s) for s in ss]
        if self._region is None:
            # 同一页上下几张表的竖线都合进同一个 xs：别的表的竖线落在本表宽度内，
            # 会把本表的格子切成窄条（「渠」「道号」分成两格）。只用本表范围里的线段重算。
            bx0, bx1 = min(r[0] for r in rects), max(r[2] for r in rects)
            own = [s.pos for s in ss if not s.horiz]
            if any(bx0 + 1 < x < bx1 - 1 and all(abs(x - v) > 3.5 for v in own) for x in xs):
                self._region = (bx0, min(r[1] for r in rects), bx1, max(r[3] for r in rects))
                # 重算会改写 _vs/_hs（只剩本表范围的线段），外层后面几张表还要用整页的
                saved = self._vs, self._hs
                try:
                    return self._pick(self._tables(), rects)
                finally:
                    self._region = None
                    self._vs, self._hs = saved
        ix0 = min(r[0] for r in rects)
        iy0 = min(r[1] for r in rects)
        ix1 = max(r[2] for r in rects)
        iy1 = max(r[3] for r in rects)
        ci = [i for i, y in enumerate(ys) if iy0 - 1 <= y <= iy1 + 1]
        cj = [j for j, x in enumerate(xs) if ix0 - 1 <= x <= ix1 + 1]
        if len(ci) < 2 or len(cj) < 2:
            return None
        # 文字整体比框线下移了一行的表格（框线比文字多画一行）：顶上、底下没有一个字的
        # 网格行是空框，去掉，否则表头判到空行上，真正的表头被当成正文第一行
        lx, rx = xs[cj[0]], xs[cj[-1]]
        top, bottom = ys[ci[0]], ys[ci[-1]]
        area = (rx - lx) * (bottom - top)
        pictures = [(im, (im.x1 - im.x0) * (im.y1 - im.y0)) for im in self.raw.imgs
                    if min(im.x1 - im.x0, im.y1 - im.y0) >= 24
                    and lx - 0.5 <= im.x0 < im.x1 <= rx + 0.5
                    and top - 0.5 <= im.y0 < im.y1 <= bottom + 0.5
                    and (im.x1 - im.x0) * (im.y1 - im.y0) <= 0.6 * self.raw.width * self.raw.height]

        def blank(k: int) -> bool:
            y0, y1 = ys[ci[k]], ys[ci[k + 1]]
            if any(lx <= ch.cx <= rx and not ch.c.isspace() for ch in self._chars_in(y0, y1)):
                return False
            # 图片尚未放入 Cell，首尾图行不能按无字裁掉。只认表框内的独立内容图；
            # 大面积跨行底图、整页背景及跨表图片不能把真实空边框变成数据行。
            return not any(min(y1, im.y1) - max(y0, im.y0) > 2
                           and (y0 - 0.5 <= im.y0 and im.y1 <= y1 + 0.5 or image_area <= 0.6 * area)
                           for im, image_area in pictures)
        while len(ci) > 3 and blank(0):
            ci = ci[1:]
        while len(ci) > 3 and blank(len(ci) - 2):
            ci = ci[:-1]

        def filled_cols(k: int) -> int:
            return len({_locate(xs, cj, ch.cx) for ch in self._chars_in(ys[ci[k]], ys[ci[k + 1]])
                        if lx <= ch.cx <= rx and not ch.c.isspace()})
        # 首行只在一格里写了一句（「格式：JSON」），下一行才是各栏表头：首行是表格的
        # 说明文字，留给正文输出
        if len(ci) > 4 and filled_cols(0) == 1 and filled_cols(1) >= 3:
            ci = ci[1:]
        ridx = {i: k for k, i in enumerate(ci)}
        cidx = {j: k for k, j in enumerate(cj)}
        H, W = len(ci) - 1, len(cj) - 1
        hset = set()
        vset = set()
        for (i, a, b) in h_edges:
            if find(i * nx + a) == root and i in ridx:
                for k in range(a, b):
                    if k in cidx:
                        hset.add((ridx[i], cidx[k]))
        for (j, a, b) in v_edges:
            if find(a * nx + j) == root and j in cidx:
                for k in range(a, b):
                    if k in ridx and ridx[k] < H:   # 修掉空行后最后一条横线以下的不算
                        vset.add((ridx[k], cidx[j]))
        # Word 导出 PDF 的表格边框是一格格填充的窄条，竖线按网格行分段画。逐网格行
        # 记下哪个列边界真的画了竖线——表头里被合并的列（几种字段共用一个表头，如
        # 「参数类型」一栏配 是/否 两列）在表头区一段竖线都没有。
        vstroke = set()
        # 每行有字的那一段：页顶切开的续表第一行从页边算起，竖线只画在有字的那截
        band_top = []
        for k in range(H):
            top, bot = ys[ci[k]], ys[ci[k + 1]]
            inrow = [ch.y0 for ch in self._chars_in(top, bot) if not ch.c.isspace()
                     and xs[cj[0]] <= ch.cx <= xs[cj[-1]]]
            band_top.append(max(top, min(inrow, default=top) - 4))
        for s in self._vs:
            j = _near(xs, s.pos, 0.8)
            if j is None or j not in cidx:
                continue
            for k in range(H):
                # 盖住这一行大半就算画了：页顶被裁掉的续表，竖线从裁切处才开始画
                top, bot = band_top[k], ys[ci[k + 1]]
                if min(s.a1, bot) - max(s.a0, top) >= 0.7 * (bot - top) - 1:
                    vstroke.add((cidx[j], k))

        def hset_at(r, c):
            return r < H and (r, c) in hset

        x_left, x_right = xs[cj[0]], xs[cj[-1]]
        hbars = [s.pos for s in self._hs
                 if s.width >= _RULE_MIN and s.a0 <= x_left + 2 and s.a1 >= x_right - 2]

        def hbar(gi):
            """第 gi 条全局横线是不是一条通长的粗线。"""
            return any(abs(v - ys[gi]) <= 1.0 for v in hbars)

        def vopen(r, c):
            return c == W - 1 or c + 1 not in cidx or (r, c) not in vset
        filled = [[False] * W for _ in range(H)]
        for (r, c) in hset:
            for rr in (r - 1, r):
                if 0 <= rr < H:
                    filled[rr][c] = True
        for (r, c) in vset:
            for cc in (c - 1, c):
                if 0 <= cc < W:
                    filled[r][cc] = True
        # 有些 PDF 的横线分段画不连续（某行缺一段），网格会出现虚线般的空缝。
        # 没有竖线分开的相邻格子，且分隔它们的横线在两边别处都画了 → 是同一行的断线，补上。
        for r in range(H):
            for c in range(W - 1):
                if H > r + 1 and vopen(r, c):
                    filled[r][c] |= vopen(r + 1, c) and hset_at(r, c) and hset_at(r + 1, c)
        nfill = sum(v for row in filled for v in row)
        # 至少 2×2 才可能是表格；1 行的横条是分隔线/背景条，1 列的竖条是左侧色带。
        # 例外：贴着页顶、四周有框、分成好几栏的一行——跨页表格落到下一页的最后一行。
        edge = ys[ci[0]] <= 0.09 * self.raw.height
        if W < 2 or (H < 2 and not (edge and W >= 3 and self.cont_top is None
                                    and all((0, c) in vset or c == 0 for c in range(W)))):
            return None
        if nfill < 4 and nfill < 0.5 * H * W:
            return None
        # 表头网格行数：按表头文字判定（Word 导出的表格表头与正文的框线形状完全一样，
        # 几何信号分不出来），判不出来再退回框线形状。
        T = _head_rows(self.raw.chars, xs, cj, ci, ys) if H > 1 else 0
        # 固定行的表格（每行一个格背、格与格之间留缝）里，短横线只在两端相接、上下都
        # 没有框线，多半是表格外的一段下划线/分隔线，不算表头。
        if T <= 0 and H > 1:
            T = _rule_rows(ci, ys, hbar)
        if T <= 0 and H > 1:
            T = _top_rows(hset_at, lambda r, c: r in ridx and (r, c) in vset, W, H)
        if (self.cont_top is not None and ys[ci[0]] <= self.cont_top) or H < 2:
            T = 0
        if T >= H:
            return None
        x0, x1, y0, y1 = xs[cj[0]], xs[cj[-1]], ys[ci[T]], ys[ci[-1]]
        # 字心落在表边框内一寸内都算，纵向上不许越过相邻格子的顶边：表格上方的
        # "格式：JSON"说明行字号大、字框向下压进表框，不能因此被收进来。
        chars = [ch for ch in self._chars_in(y0 - 1, y1 + 1) if x0 - 1 <= ch.cx <= x1 + 1]
        # 表头：网格最上面 T 行里的文字。表头格里文字常是竖排（每字一行、行很短），
        # 表头词也只在表头出现；横线、竖线都分不出表头（Word 导出的表格表头与正文的
        # 框线形状完全一样）。
        hband = [ch for ch in self._chars_in(ys[ci[0]] - 1, ys[ci[T]] + 1)
                 if x0 - 1 <= ch.cx <= x1 + 1]
        # 表头字符按 x 分格（竖排表头每个字各自一格），各自合并成整段文字
        hcols: dict[int, list[Char]] = {}
        for ch in hband:
            if ch.c.isspace():
                continue
            c = min(max(_locate(xs, cj, ch.cx) - cj[0], 0), W - 1)
            hcols.setdefault(c, []).append(ch)
        rows = [ys[i] for i in ci[T:]]
        # 栏的左界：表头第一行的每串字，以及数据行里对齐的文字起点。单元格右对齐、
        # 居中或有缩进，表头第一行的起点才是栏名的真正左界，列号（竖线位置）靠不住。
        body = [ln for ln in _rows_of([ch for ch in self._chars_in(ys[ci[T]] - 1, y1 + 1)
                                       if x0 - 1 <= ch.cx <= x1 + 1 and not ch.c.isspace()])
                if len(ln) > 1]
        # 单元格内可用右边界：右侧是竖线或表格外框
        right_of = [xs[j] for j in cj]
        # 表头文字按列归并：表格本身带竖排表头（“序/号”各占一格）时按格拼，
        # 普通横排表头则按列中心对齐，一个表头跨几列就合成一格。
        # 表头区自带的一条细线（表头格之间的小竖线）不能把表头字切成行，去掉再成行
        hlines = _head_lines(hband, xs[cj[0]:cj[-1] + 1])
        firsts = sorted({round(x0, 1) for x0 in
                         [f for ln in body for f in _starts_of(ln)] + _head_firsts(hlines)})
        if self.raw.scan and T == 1 and (0, 0) in vstroke and (W, 0) in vstroke:
            # 扫描的单行网格表头已有完整左右边框，按真正贯穿表头的竖线分格。
            # OCR 的上下折行常有字号、行距和词首抖动；沿用文字层的词首推栏会丢半个词。
            header_cells = _ruled_head_cells(hband, xs, cj, right_of, vstroke, W)
        else:
            header_cells = (_head_cells(hlines, xs, cj, right_of, vstroke, W, firsts)
                            if T > 0 else [])
        if not chars and not header_cells:
            return None
        if not chars:
            return None
        buckets: dict[tuple[int, int], list[Char]] = {}
        for ch in chars:
            # 字心落在表格左边或右边之外：属于相邻的表格，本表不收
            if ch.cx < xs[cj[0]] - 0.5 or ch.cx > xs[cj[-1]] + 0.5:
                continue
            c = min(max(_locate(xs, cj, ch.cx) - cj[0], 0), W - 1)
            r = min(max(_locate(ys, ci, ch.cy) - T, 0), H - 1)
            # 横向压在两列交界线上的字归左列：字框越过中线、字心仍在左列，只是字宽
            # （如 "AppId" 的 "d"）越界；字心已过中线、字框压在线上的是两列重复的文字
            # （Word 表格横向合并后，合并格里的字在两个格里各画一份），只保留一份。
            j = cj[c]
            left, right = xs[j], xs[j + 1] if j + 1 < len(xs) else x1
            if right - xs[j] > 2 and ch.cx > right + 0.2 and ch.x1 > right + 1:
                c += 1
            elif xs[j] - left > 2 and ch.cx < left - 0.2 and ch.x0 < left - 1:
                c -= 1
            buckets.setdefault((r, c), []).append(ch)
        # 正文行里，某条竖线在别的正文行都画了、唯独这一行没画：这一行的两格是横向
        # 合并的一格（Word 嵌套参数表里，上级参数名横跨「参数名」「子参数名」两栏）。
        # 不合并的话 requestTimestamp 会被竖线位置切成 requestTi | mestamp。
        # 正文里一条都没画的竖线是只在表头分开的栏，不按这个规则并。
        real = {k for k in range(1, W) if any((k, rr) in vstroke for rr in range(T, H))}
        runs: dict[tuple[int, int], int] = {}
        for r in range(H - T):
            start = 0
            for k in range(1, W + 1):
                if k == W or k not in real or (k, r + T) in vstroke:
                    if k - start > 1:
                        runs[(r, start)] = k - start
                        for c in range(start + 1, k):
                            if (r, c) in buckets:
                                buckets.setdefault((r, start), []).extend(buckets.pop((r, c)))
                    start = k
        cells = []
        for (r, c), chs in sorted(buckets.items()):
            ls = _cell_lines(make_lines(chs))
            cs = runs.get((r, c), 1)
            cells.append(Cell(r, c, lines=ls, right=right_of[c + cs] - 0.5))
        span_cells, visited = span_merge(H, W, filled)
        extra = {(r, c): (rs, cs) for (r, c, rs, cs) in span_cells}

        def span_of(r, c):
            if visited[r][c]:
                return extra.get((r, c), (1, 1))
            rs, cs = 1, 1
            while r + rs < H and not filled[r + rs][c] and not visited[r + rs][c]:
                rs += 1
            while c + cs < W and not filled[r][c + cs] and not visited[r][c + cs]:
                cs += 1
            return rs, cs

        for cell in cells:
            cell.rowspan, cell.colspan = span_of(cell.row, cell.col)
            cell.colspan = max(cell.colspan, runs.get((cell.row, cell.col), 1))
        # 相邻两列表头拆开、正文行合并（被合并的列在正文里没有竖线）时，PDF 常在
        # 两个格里各画一份合并后的文字。内容相同且首尾对齐的相邻格只留左格，
        # 两格并成横向合并的一格。
        # 中间画了竖线的是内容碰巧相同的两格（「参数名称」「参数说明」都写 AppId），不并。
        dup: set[int] = set()
        for i, a in enumerate(cells):
            for b in cells[i + 1:]:
                if (b.row == a.row and b.col == a.col + a.colspan and a.lines and b.lines
                        and a.rowspan == b.rowspan and len(a.lines) == len(b.lines)
                        and not any((b.col, a.row + T + k) in vstroke for k in range(a.rowspan))
                        and all(x.text.strip() == y.text.strip()
                                for x, y in zip(a.lines, b.lines))):
                    a.colspan += b.colspan
                    dup.add(id(b))
                    break
        cells = [c for c in cells if id(c) not in dup]
        # 有合并的单元格只保留左上角那个，其余格子视为被吞掉
        keep = []
        for cell in cells:
            if not any(o is not cell and o.row <= cell.row < o.row + o.rowspan
                       and o.col <= cell.col < o.col + o.colspan for o in cells):
                keep.append(cell)
        return Table(x0, y0, x1, y1, [xs[j] for j in cj], rows, keep,
                     header_rows=T, header_cells=header_cells, header_h=y0 - ys[ci[0]])

def _rows_of(chars: list[Char], gap: float = None) -> list[list[Char]]:
    """把一串字按字心聚成视觉上的几行，行内按 x 排。

    不能用字框底部：中英混排时 y1 差 1.2pt（英文下伸部 g 与汉字），比表头里
    两行之间的距离还大，同一行的字会被拆成两行。字心居中、同一行字号一致，
    改用字心所在的等宽带聚类；两行之间至少差半个字高。
    同一行里纵向错开不到 `gap` 的（「是 否 必」这种上下半格）仍算一行。
    """
    gap = _ROW_HALF if gap is None else gap
    rows: list[list[Char]] = []
    tops: list[float] = []     # 各行首字的字心；字按字心从上往下来，新行的首字只会更靠下
    for ch in sorted(chars, key=lambda c: c.cy):
        # 从上往下找第一个接得上的行，不能拿每行最后一个字比：竖排栏名（「域 名 描」
        # 与「述」）上下隔一个字高，会把它后面的字都拽进同一行。
        # 首字在 cy - gap 以上的行都接不上，二分跳过（放宽一点，仍用原条件判）
        for k in range(bisect_left(tops, ch.cy - gap - 1e-6), len(rows)):
            if abs(ch.cy - rows[k][0].cy) < gap:
                rows[k].append(ch)
                break
        else:
            rows.append([ch])
            tops.append(ch.cy)
    return [sorted(row, key=lambda c: c.x0) for row in rows]


def _words_of(row: list[Char]) -> list[list[Char]]:
    """一行里按字框间隙切词：间隙超过半个字高才算断开。"""
    words: list[list[Char]] = []
    for ch in row:
        if words and ch.x0 - words[-1][-1].x1 <= ch.size * _WORD_GAP:
            words[-1].append(ch)
        else:
            words.append([ch])
    return words


def _head_cell(chars: list[Char], xs, cj, right_of) -> Cell:
    """一串字拼成一个表头格：列号取首尾字所在列，跨几列就是 colspan。"""
    a = _col_of(chars[0], xs, cj)
    b = max(_col_of(ch, xs, cj) for ch in chars)
    line = _join_head(chars) or chars
    lines = [Line(line, min(c.x0 for c in line), min(c.y0 for c in line),
                  max(c.x1 for c in line), max(c.y1 for c in line),
                  max(line, key=lambda c: c.y1).base, max(c.size for c in line))]
    return Cell(0, a, lines=lines or [_mkline(chars)], colspan=b - a + 1,
                right=right_of[b + 1] - 0.5)


def _join_head(chars: list[Char]) -> list[Char]:
    """把一个表头格里的字接成一行，去掉折行。

    竖排或折成两行的栏名（「序」+「号」、「域名描」+「述」）在格子里只是排版，
    读出来应当是一个词。列与列之间没有标点、也不留空格，所以能直接接上。
    """
    rows = [[ch for ch in ln if not ch.c.isspace()] for ln in _rows_of(chars)]
    return [ch for ln in rows if ln for ch in ln]


def _starts_of(line: list[Char]) -> list[float]:
    """一行里每串字的起点（按字框间隙切开，间隙超过三倍字号才算断开）。"""
    out = [line[0].x0]
    for a, b in zip(line, line[1:]):
        if b.x0 - a.x1 > b.size * 3:
            out.append(b.x0)
    return out


def _head_lines(hband: list[Char], edges: list[float]) -> list[list[Char]]:
    """表头带里的文字按行排好，只留表格顶部那几行。

    表格上方的标题、正文常和表框只隔几 pt，光按「表框到第一条横线」切会把它们
    当成表头。表头各行之间行距是正常的一行字距；再往上遇到行距大出一截的，或者
    行宽超过表格大半（正文行）的，就是表格外的文字，不要。
    """
    rows = [ln for ln in _rows_of([ch for ch in hband if not ch.c.isspace()])
            if any(_is_cjk(ch.c) or ch.c.isalnum() for ch in ln)]
    if not rows:
        return []
    sizes = [ch.size for row in rows for ch in row]
    size = max(set(sizes), key=sizes.count)

    def wide(row: list[Char]) -> bool:
        """跨了好几栏的一行是数据行或正文，不是表头。"""
        return len({_near(edges, wd[0].x0, wd[0].size * 0.5) for wd in _words_of(row)
                    if _near(edges, wd[0].x0, wd[0].size * 0.5) is not None}) > 2

    keep = [rows[-1]]
    for row in reversed(rows[:-1]):
        # 行距变宽就是出了表头；中间的正文宽行跨过去继续往上数（表框上下的正文会
        # 夹在表头带里），宽行本身不要
        gap = abs(keep[-1][0].cy - row[0].cy)
        if gap > size * 1.75:
            break
        if not wide(row):
            keep.append(row)
        elif gap > size * 1.3:
            continue
    return list(reversed(keep))


def _head_firsts(hlines: list[list[Char]]) -> list[float]:
    """表头第一行里每串字的起始 x。

    数据行常把同一串字写成右对齐、居中或带缩进，表头第一行的起点才是这一栏的
    真正左界。
    """
    if not hlines:
        return []
    firsts: list[float] = []
    for wd in _words_of(sorted(hlines[0], key=lambda c: c.x0)):
        if not firsts or wd[0].x0 - firsts[-1] > wd[0].size * 2:
            firsts.append(wd[0].x0)
    return firsts


def _ruled_head_cells(chars: list[Char], xs, cj, right_of, vstroke, W) -> list[Cell]:
    """完整扫描表头按实际竖线收字，缺竖线处保留合并格，不猜表头词。"""
    borders = [0] + [c for c in range(1, W) if (c, 0) in vstroke] + [W]
    out = []
    for a, b in zip(borders, borders[1:]):
        band = [c for c in chars if not c.c.isspace() and xs[cj[a]] <= c.cx < xs[cj[b]]]
        if not band:
            continue
        cell = _head_cell(_join_head(band), xs, cj, right_of)
        cell.col, cell.colspan = a, b - a
        cell.right = right_of[b] - 0.5
        out.append(cell)
    return out


def _head_cells(hlines: list[list[Char]], xs, cj, right_of, vstroke, W,
                firsts: list[float] | None = None) -> list[Cell]:
    """把表头区的文字拼成表头格。

    表头常常上下错开、左右错着写：「序号」「长度」两字分在两行，「域名描述」折成
    「域名描」+「述」，「是否必选」拆成「是否」+「必选」，横跨多列的表头底下的
    数据行还会在表头的几个格里各画一份同样的字。所以不能按「行序、词序」逐片
    接格，改成先定栏、再按栏收字：

    1. 定栏：每串字的起点算一条左界，但左右两侧都有竖线、且右侧竖线离字太远的
       起点不算——那是表格里填满整格的一句数据，不是栏名（合并格常这样写）。
       字跨了好几列、起点后面又没有栏的，竖线一条条都算左界，横排多列表头由此
       保持成好几列。
    2. 收字：每串字落进它起点所在一栏，串里的字只收字心在本栏内的——压到下一栏
       起点或过了列中线的字属于下一栏。
    3. 收拾：同一栏里整串重复两遍的只留一遍；末尾一行和首行完全一样的是跨栏文字
       画进来的副本，去掉。

    格按栏的先后排好，`_head_cell` 负责补空格，读起来就是「域名描述」「是否必选」。
    """
    rows = _rows_of([ch for ln in hlines for ch in ln if not ch.c.isspace()])
    if not rows:
        return []
    # 每串字：起点、结尾、字心范围、串本身
    spans = []                                   # (起点 x, 结尾 x, 串)
    for row in rows:
        for wd in _words_of(row):
            spans.append((wd[0].x0, max(ch.x1 for ch in wd), wd))
    # 栏的左界：表头每串字的起点，加上数据行里对齐的文字起点（`firsts`）。表头第一
    # 行的起点最靠得住，其余起点只有右边确实有一栏的宽度（或本身就是一句跨栏文字）
    # 才算数，否则就是同一栏里写歪的字。
    # 表头区里真有串字从这个起点写起（结尾也压在附近）：栏名，数据行的缩进起点不算
    words_x = [x for row in rows for wd in _words_of(row) for x in (wd[0].x0,)]

    # 候选左界：表头区每串字的起点、数据行对齐的起点（`firsts`）。表头区里真有串
    # 字从这个起点写起的（锚定）直接算一栏；其余是数据行被缩进、右对齐写歪的起点，
    # 只有和已定的栏拉开一个多字宽才另算一栏。
    words = [wd[0].x0 for row in rows for wd in _words_of(row)]
    cand = sorted({round(x, 1) for x in words + list(firsts or [])})
    page_w = xs[-1] if len(xs) > 1 else W
    # 字号：表头字一般一样大，取表头区里出现最多的字号当基准
    sizes = [wd[0].size for row in rows for wd in _words_of(row)]
    size = max(set(sizes), key=sizes.count) if sizes else 8.0
    # 锚定起点（表头区里真有串字从这里起）和空白起点（数据行写歪、缩进的起点）
    # 分开收：只有锚定起点才算栏，空白起点要跟全组锚定起点都比过才算数
    anchors = [x for x in cand if any(abs(w - x) <= 0.6 for w in words)]
    starts: list[float] = []
    for x in cand:
        if x < xs[cj[0]] - 0.5:
            continue                              # 表格左边框之外
        if any(abs(w - x) <= 0.6 for w in words):
            # 数据行的起点会在真实栏名起点附近抖动，尤其是 OCR；它们是同一个锚点。
            # 若各留一条边界，会在首字内部切出零点几 pt 的假栏，收字时整串表头被丢掉。
            starts.append(round(min(words, key=lambda w: abs(w - x)), 1))
            continue
        if not starts:
            continue                              # 表头一字没写，左边的缩进起点不是栏
        prev = max([e for e in starts if e <= x], default=None)
        if prev is None:
            continue
        nxt = min([f for f in cand if f > x + 0.6], default=page_w)
        # 一路顶到表格右侧的大空档是一句跨栏说明；紧挨着某个锚定起点（1.2 个字宽
        # 以内）的是折行后的后半截、或右对齐写歪的字，都不另算一栏
        if nxt - x > 90 or x - prev < size * 1.2:
            continue
        if any(0 <= a - x < (size * 1.2 if a - x < size else 3) for a in anchors):
            continue
        # 紧跟在一串表头字后面、首尾都落在一个字宽以内的短起点，是这串字折行后
        # 的后半截（「是否」+「必选」写成了两串）
        # 折行重排的文字会和后面几栏的表头交错，所以只认「起点落在本串首尾之间
        # 那一个半字宽内」的起点，不按栏宽推
        fold = [(min(c.x0 for c in wd), max(c.x1 for c in wd))
                for row in rows for wd in _words_of(row)]
        if any(a - 0.6 <= x < e + size * 1.5 for a, e in fold):
            continue
        # 夹在两个窄锚定栏名（40pt 以内）之间的起点，是同一栏表头里折行写歪的字
        lo = max([a for a in anchors if a <= x], default=None)
        hi = min([a for a in anchors if a > x], default=None)
        if lo is not None and hi is not None and hi - lo < 40:
            continue
        starts.append(x)
    lefts = sorted({round(x, 1) for x in starts})
    if not lefts:
        return []

    def col(x: float) -> int:
        """x 落在第几栏（栏按 `lefts` 划，栏尾是下一栏起点）。"""
        n = 0
        for i, e in enumerate(lefts):
            if x + 0.06 >= e:              # lefts 舍到 0.1，原起点可能小 0.05
                n = i
        return n

    buckets: dict[int, list[Char]] = {}
    for x0, x1, wd in spans:
        c = col(x0)
        end = lefts[c + 1] if c + 1 < len(lefts) else 1e9
        keep = [ch for ch in wd if ch.x1 <= end + 0.4 or ch.cx < end - 0.01]
        if keep:
            buckets.setdefault(c, []).extend(keep)

    if not buckets:
        return []
    out: list[dict] = []
    for c in sorted(buckets):
        chars = [ch for ch in buckets[c] if not ch.c.isspace()]
        if not chars:
            continue
        lines = [[ch for ch in ln if not ch.c.isspace()]
                 for ln in _rows_of(chars)]
        lines = [ln for ln in lines if ln]
        # 末尾一行和首行一字不差：跨栏文字在几个格里各画了一份，去掉副本
        if len(lines) > 1 and [ch.c for ch in lines[-1]] == [ch.c for ch in lines[0]]:
            lines.pop()
        text = [ch for ln in lines for ch in ln]
        if not text:
            continue
        out.append({"chars": text})
    cells = [_head_cell(g["chars"], xs, cj, right_of) for g in out]
    return cells


def _col_of(ch: Char, xs, cj) -> int:
    """字心落在第几列（相对本表的列号）。"""
    return min(max(_locate(xs, cj, ch.cx) - cj[0], 0), len(cj) - 2)


def _cell_lines(lines: list[Line]) -> list[Line]:
    """单元格内的行整理：竖排单字表头（参/数/类/型）合并成一行。"""
    # 逐字纵向排布时字距只有正常行距的一半，行高远小于字距且不压叠；
    # 而"参数/说明"这种折行单元格的行高约等于字距。正常两行中文字之间也至少隔半个字高。
    # 不能按"每行只有一个字"判断：表头经常被网格线拆成两个"双字格"。
    if len(lines) < 2:
        return lines
    steps = [b.base - a.base for a, b in zip(lines, lines[1:])]
    tall = max(ln.y1 - ln.y0 for ln in lines)
    size = max(ln.size for ln in lines)
    # 竖排表头上方常有一条无线格的"格式：JSON"说明行，字距特别大：
    # 相邻两格中较大的那个仍小于 1.5 倍字号的视为竖排表头，否则是普通折行文本。
    adj = sorted(max(a, b) for a, b in zip(steps, steps[1:])) if len(steps) > 1 else []
    step = adj[len(adj) // 2] if adj else steps[0]
    if all(t > 1.5 * tall for t in steps) and step < 1.5 * size:
        chars = [ch for ln in lines for ch in ln.chars]
        return [_mkline(chars)]
    return lines

def _locate(grid, idx, v):
    k = 0
    for pos, g in enumerate(idx):
        if grid[g] <= v:
            k = pos
    return k

def span_merge(H: int, W: int, filled: list[list[bool]]) -> tuple[list, list[list[bool]]]:
    """网格中被线完整包围的相邻空格，按最大矩形合并成一个单元格。"""
    visited = [[False] * W for _ in range(H)]
    out = []
    for r in range(H):
        for c in range(W):
            if visited[r][c] or filled[r][c]:
                continue
            # 向右、向下尽量扩，要求新加入的格子都被线包住且矩形内部无洞
            cw = 0
            while c + cw < W and not filled[r][c + cw]:
                cw += 1
            rh = 1
            while r + rh < H and all(not filled[r + rh][cc] for cc in range(c, c + cw)):
                rh += 1
            if cw > 1 or rh > 1:
                for rr in range(r, r + rh):
                    for cc in range(c, c + cw):
                        visited[rr][cc] = True
                out.append((r, c, rh, cw))
    return out, visited
