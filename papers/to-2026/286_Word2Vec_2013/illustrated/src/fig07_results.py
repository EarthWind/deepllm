"""07 · 结果：架构对比（1301 表 3）、大规模训练（1301 表 6）、输出层与降采样（1310 表 1），以及其他关键数字"""
from lib import *

P = []
P.append(header("结果：更简单的模型，在更多数据上赢了",
                "灰 = 之前的语言模型；蓝 = CBOW / Skip-gram；橙 = 1310 的训练技巧。准确率都是语义—句法类比测试（精确匹配）",
                7, "实验 · 1301 §4 / 1310 §3"))

ty, th = 172, 494
pw = (W - 120 - 2 * 18) / 3

# ---------- (a) Table 3 ----------
ax = 60
P.append(rect(ax, ty, pw, th, "#FFFFFF", LINE, 1.2, 12))
P.append(text(ax + 22, ty + 34, "① 同样数据比架构（1301 表 3）", 17, weight=800))
P.append(text(ax + 22, ty + 58, "640 维，LDC 语料 3.2 亿词、8.2 万词表", 13, fill=MUTED))
rows = [("RNNLM", 9, 36, MUTED), ("NNLM", 23, 53, MUTED), ("CBOW", 24, 64, BLUE), ("Skip-gram", 55, 59, BLUE)]
bx0 = ax + 130
sc = (pw - 200) / 70
for i, (n, sem, syn, col) in enumerate(rows):
    y = ty + 84 + i * 80
    P.append(text(ax + 22, y + 30, n, 15.5, weight=700, fill=col if col == BLUE else INK))
    P.append(rect(bx0, y + 6, sem * sc, 22, ORANGE if col == BLUE else mix(ORANGE, "#FFFFFF", 0.55), "none", 0, 3))
    P.append(text(bx0 + sem * sc + 8, y + 23, f"语义 {sem}%", 13, fill=ORANGE, weight=700))
    P.append(rect(bx0, y + 34, syn * sc, 22, BLUE if col == BLUE else mix(BLUE, "#FFFFFF", 0.55), "none", 0, 3))
    P.append(text(bx0 + syn * sc + 8, y + 51, f"句法 {syn}%", 13, fill=BLUE, weight=700))
P.append(text(ax + 22, ty + th - 50, ["CBOW 句法最好；Skip-gram 语义远超其他（55% vs 24%）", "RNNLM 的词向量直接连着非线性隐藏层，表现最差"], 13.5, lh=1.5))

# ---------- (b) Table 6 ----------
bx = ax + pw + 18
P.append(rect(bx, ty, pw, th, "#FFFFFF", LINE, 1.2, 12))
P.append(text(bx + 22, ty + 34, "② DistBelief 上用 60 亿词训练（1301 表 6）", 17, weight=800))
P.append(text(bx + 22, ty + 58, "总准确率；训练成本 = 天数 × CPU 核数", 13, fill=MUTED))
rows = [("NNLM 100 维", 50.8, "14 天 × 180 核", "≈ 2520 核·天", MUTED),
        ("CBOW 1000 维", 63.7, "2 天 × 140 核", "≈ 280 核·天", BLUE),
        ("Skip-gram 1000 维", 65.6, "2.5 天 × 125 核", "≈ 313 核·天", BLUE)]
sc2 = (pw - 60) / 80
for i, (n, acc, c1, c2, col) in enumerate(rows):
    y = ty + 84 + i * 104
    P.append(text(bx + 22, y + 18, n, 15.5, weight=700, fill=col if col == BLUE else INK))
    P.append(rect(bx + 22, y + 30, acc * sc2, 28, col if col == BLUE else FAINT, "none", 0, 4))
    P.append(text(bx + 30 + acc * sc2, y + 51, f"{acc}%", 16, weight=800, fill=col if col == BLUE else INK))
    P.append(text(bx + 22, y + 84, c1, 14))
    P.append(text(bx + 160, y + 84, c2 + "（自己算）", 13, fill=MUTED))
P.append(text(bx + 22, ty + th - 50, ["NNLM 1000 维“训练时间太长，没能跑完”（表 6 注）", "同样的数据，word2vec 准 13–15 个点，成本约 1/8"], 13.5, lh=1.5))

# ---------- (c) 1310 Table 1 scatter ----------
cx = bx + pw + 18
P.append(rect(cx, ty, pw, th, "#FFFFFF", LINE, 1.2, 12))
P.append(text(cx + 22, ty + 34, "③ 输出层与降采样（1310 表 1）", 17, weight=800, fill=ORANGE))
P.append(text(cx + 22, ty + 58, "Skip-gram 300 维，10 亿词；横轴训练时间，纵轴总准确率", 13, fill=MUTED))
gx0, gy0, gw, gh = cx + 70, ty + 396, pw - 110, 290


def X(m):
    return gx0 + m / 100 * gw


def Y(a):
    return gy0 - (a - 44) / (64 - 44) * gh


P.append(line(gx0, gy0, gx0 + gw, gy0, INK, 1.2))
P.append(line(gx0, gy0, gx0, gy0 - gh, INK, 1.2))
for m in (0, 25, 50, 75, 100):
    P.append(ctext(X(m), gy0 + 18, str(m), 12, fill=MUTED))
for a in (45, 50, 55, 60):
    P.append(text(gx0 - 8, Y(a) + 4, f"{a}%", 12, fill=MUTED, anchor="end"))
    P.append(line(gx0, Y(a), gx0 + gw, Y(a), "#EEF2F7", 1))
P.append(ctext(gx0 + gw / 2, gy0 + 40, "训练时间（分钟）", 13))
pts = [("NEG-5", 38, 59, 14, 60), ("NEG-15", 97, 61, 36, 61), ("HS", 41, 47, 21, 55), ("NCE-5", 38, 53, None, None)]
for n, t0, a0, t1, a1 in pts:
    P.append(circle(X(t0), Y(a0), 6, "#FFFFFF", FAINT, 2))
    if t1 is not None:
        P.append(path(f"M{X(t0) - 7},{Y(a0)} L{X(t1) + 9},{Y(a1)}", ORANGE, 1.6, arrow=True, dash="5 4"))
        P.append(circle(X(t1), Y(a1), 7, ORANGE, ORANGE, 1))
        P.append(text(X(t1) - 10, Y(a1) - 12, f"{n} {a1}%", 13, fill=ORANGE, weight=700, anchor="middle"))
    if n == "NEG-15":
        P.append(text(X(t0) + 4, Y(a0) - 16, f"{n} {a0}%", 12.5, fill=MUTED, anchor="end"))
    else:
        P.append(text(X(t0) + 10, Y(a0) + 18, f"{n} {a0}%", 12.5, fill=MUTED))
P.append(text(cx + 22, ty + th - 26, "空心 = 不降采样；橙色实心 = 10⁻⁵ 降采样：更快，也不更差", 13.5))

# ---------- bottom stat cards ----------
cy = 690
stats = [("11.0% → 53.3%", "公开词向量 vs Skip-gram（1301 表 4）", "Collobert-Weston 50 维 vs Skip-gram 300 维、7.83 亿词", BLUE),
         ("58.9%", "MSR 句子补全新纪录（1301 表 7）", "Skip-gram + RNNLM；此前最好 55.4%", BLUE),
         ("72%", "短语类比准确率（1310 §4.1）", "330 亿词、HS、1000 维；60 亿词时 66%", ORANGE),
         ("23.2% → 50.4%", "维度和数据要一起加（1301 表 2）", "CBOW：50 维 / 0.24 亿词 → 600 维 / 7.83 亿词", INK)]
cw = (W - 120 - 3 * 18) / 4
for i, (big, lab, sub, col) in enumerate(stats):
    x = 60 + i * (cw + 18)
    P.append(rect(x, cy, cw, 124, "#FFFFFF", LINE, 1.2, 12))
    P.append(text(x + 20, cy + 46, big, 28, weight=800, fill=col))
    P.append(text(x + 20, cy + 80, lab, 14.5, weight=700))
    P.append(text(x + 20, cy + 106, sub, 12.5, fill=MUTED))

P.append(footer(7))
render("07-results", "".join(P))
