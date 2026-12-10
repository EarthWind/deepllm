"""05 · 高频词降采样（1310 §2.3 式 5）与短语（1310 §4 式 6、表 3）"""
import math as _m
from lib import *

P = []
P.append(header("两个数据侧的小技巧：丢掉大部分高频词，把固定搭配并成一个词",
                "左：降采样公式与它带来的提速 / 提准（1310 §2.3、表 1）；右：用词频统计找短语，再把短语当成一个 token 训练（1310 §4）",
                5, "训练技巧 · 1310 §2.3 / §4"))

# ---------- left: subsampling ----------
lx, ly, lw, lh = 60, 172, 740, 680
P.append(rect(lx, ly, lw, lh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 22, ly + 34, "高频词降采样：每个词 w_{i} 以概率 P(w_{i}) 被丢掉", 17, weight=800, fill=ORANGE))
P.append(text(lx + 22, ly + 82, "P(w_{i}) = 1 − √( t / f(w_{i}) )", 24, family=MATH))
P.append(text(lx + 360, ly + 82, "f = 词频，t 通常取 10⁻⁵", 15, fill=MUTED))

# curve
cx0, cy0, cw, ch = lx + 90, ly + 330, lw - 150, 200
P.append(line(cx0, cy0, cx0 + cw, cy0, INK, 1.2))
P.append(line(cx0, cy0, cx0, cy0 - ch, INK, 1.2))
lo, hi = -6, -1


def X(f):
    return cx0 + (_m.log10(f) - lo) / (hi - lo) * cw


def Y(p):
    return cy0 - p * ch


for e in range(lo, hi + 1):
    P.append(line(X(10 ** e), cy0, X(10 ** e), cy0 + 5, INK, 1))
    P.append(ctext(X(10 ** e), cy0 + 20, f"10^{{{e}}}", 13, fill=MUTED))
for p in (0, 0.5, 1.0):
    P.append(line(cx0 - 5, Y(p), cx0, Y(p), INK, 1))
    P.append(text(cx0 - 10, Y(p) + 5, f"{p:.1f}", 12.5, fill=MUTED, anchor="end"))
    if p:
        P.append(line(cx0, Y(p), cx0 + cw, Y(p), "#EEF2F7", 1))
pts = []
n = 120
for i in range(n + 1):
    f = 10 ** (lo + (hi - lo) * i / n)
    pts.append((X(f), Y(max(0.0, 1 - _m.sqrt(1e-5 / f)))))
P.append(path("M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts), ORANGE, 2.6))
P.append(line(X(1e-5), cy0, X(1e-5), Y(1.0), FAINT, 1.2, dash="5 4"))
P.append(text(X(1e-5) + 6, Y(1.0) + 16, "f = t", 13, fill=MUTED))
for f in (1e-4, 1e-3, 1e-2):
    p = 1 - _m.sqrt(1e-5 / f)
    P.append(circle(X(f), Y(p), 5, ORANGE, ORANGE, 1))
    P.append(text(X(f) - 4, Y(p) + 22, f"{p:.2f}", 13, fill=ORANGE, weight=700, anchor="middle"))
P.append(ctext(cx0 + cw / 2, cy0 + 44, "词频 f（对数刻度）", 13.5, fill=INK))
P.append(text(cx0 - 60, cy0 - ch - 16, "丢弃概率", 13.5))
P.append(text(cx0 + 10, Y(0.62), ["f ≤ t：", "全部保留", "（公式 ≤ 0，", "自己推）"], 13, fill=MUTED, lh=1.4))
P.append(text(X(1e-2) - 40, Y(1.0) - 10, "the / a / in 这类词几乎全丢", 13, fill=ORANGE, weight=700, anchor="end"))

P.append(text(lx + 22, ly + 414, "为什么能丢", 15, weight=800))
P.append(text(lx + 22, ly + 444, ["· “France”和“Paris”一起出现很有信息量；和“the”一起出现几乎没有，",
                                  "　因为几乎每句话都有“the”",
                                  "· 高频词的向量看过几百万次之后就不怎么变了",
                                  "· 公式是经验选的：狠砍 f > t 的词，同时保持词频的先后顺序"], 14.5, lh=1.6))
P.append(rect(lx + 22, ly + 566, lw - 44, 96, ORANGE_LL, ORANGE, 1.3, 10))
P.append(text(lx + 40, ly + 594, "效果：训练快 2–10 倍（§1），低频词向量更准（1310 表 1，不降采样 → 10⁻⁵）", 14.5, weight=700, fill=ORANGE))
P.append(text(lx + 40, ly + 624, "NEG-5：38 → 14 分钟，59% → 60%　　NEG-15：97 → 36 分钟，61% → 61%", 14.5, family=FONT))
P.append(text(lx + 40, ly + 650, "HS-Huffman：41 → 21 分钟，47% → 55%", 14.5))

# ---------- right: phrases ----------
rx = lx + lw + 20
rw = W - 60 - rx
P.append(rect(rx, ly, rw, lh, BLUE_LL, BLUE, 1.4, 12))
P.append(text(rx + 22, ly + 34, "短语：经常一起出现、很少分开出现的词并成一个 token", 17, weight=800, fill=BLUE))
P.append(text(rx + 22, ly + 64, "“Air Canada”不是 Air + Canada，“Boston Globe”是一份报纸，单词向量加起来表示不了", 14, fill=INK))
P.append(text(rx + 22, ly + 118, "score(w_{i}, w_{j}) = ( count(w_{i} w_{j}) − δ ) / ( count(w_{i}) × count(w_{j}) )", 19, family=MATH))
P.append(text(rx + 22, ly + 152, "超过阈值的二元组变成短语；δ 是折扣系数，防止由很罕见的词拼出大量短语（式 6）", 13.5, fill=MUTED))

# passes
py0 = ly + 190
P.append(text(rx + 22, py0 + 10, "跑 2–4 遍，阈值逐遍降低，就能长出更长的短语（示意）", 15, weight=800))
passes = [("原文", ["new", "york", "times", "says", "this", "is"], []),
          ("第 1 遍", ["new_york", "times", "says", "this", "is"], [0]),
          ("第 2 遍", ["new_york_times", "says", "this", "is"], [0])]
for i, (lab, toks, hl) in enumerate(passes):
    y = py0 + 32 + i * 58
    P.append(text(rx + 22, y + 27, lab, 14, weight=700, fill=MUTED))
    x = rx + 100
    for j, t_ in enumerate(toks):
        wdt = estimate_width(t_, 15) * 1.12 + 24
        on = j in hl
        P.append(rect(x, y + 6, wdt, 34, ORANGE_LL if on else "#FFFFFF", ORANGE if on else LINE, 1.4 if on else 1, 6))
        P.append(ctext(x + wdt / 2, y + 23, t_, 15, fill=ORANGE if on else INK, weight=700 if on else 400, family=MONO))
        x += wdt + 8
P.append(text(rx + 22, py0 + 222, "“this is”分数低，保持两个词；“New York Times”“Toronto Maple Leafs”被替换成唯一 token", 13.5, fill=INK))

# phrase analogy results
ry2 = ly + 428
P.append(rect(rx + 22, ry2, rw - 44, 238, "#FFFFFF", LINE, 1.2, 10))
P.append(text(rx + 40, ry2 + 30, "短语类比测试（3218 题，五类）：Montreal : Montreal Canadiens :: Toronto : ?", 14.5, weight=700))
P.append(text(rx + 40, ry2 + 56, "表 3：Skip-gram 300 维，约 10 亿词新闻数据，窗口 5", 13, fill=MUTED))
res = [("NEG-5", 24, 27), ("NEG-15", 27, 42), ("HS-Huffman", 19, 47)]
bx0 = rx + 170
scale = 6.0
for i, (n, a, b) in enumerate(res):
    y = ry2 + 72 + i * 38
    P.append(text(rx + 40, y + 22, n, 14.5, weight=700, family=MONO))
    P.append(rect(bx0, y + 4, a * scale, 15, FAINT, "none", 0, 3))
    P.append(text(bx0 + a * scale + 8, y + 17, f"{a}%", 12.5, fill=MUTED))
    P.append(rect(bx0, y + 21, b * scale, 15, BLUE, "none", 0, 3))
    P.append(text(bx0 + b * scale + 8, y + 34, f"{b}%", 12.5, fill=BLUE, weight=700))
lgx = bx0 + 47 * scale + 70
P.append(rect(lgx, ry2 + 84, 14, 14, FAINT, "none", 0, 2))
P.append(text(lgx + 20, ry2 + 96, "不降采样", 13))
P.append(rect(lgx, ry2 + 108, 14, 14, BLUE, "none", 0, 2))
P.append(text(lgx + 20, ry2 + 120, "10⁻⁵ 降采样", 13, fill=BLUE, weight=700))
P.append(text(rx + 40, ry2 + 220, "最好成绩 72%：330 亿词、HS、1000 维、整句作上下文；数据降到 60 亿词时为 66%", 14, weight=700, fill=BLUE))

P.append(footer(5))
render("05-subsampling-and-phrases", "".join(P))
