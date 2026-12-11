"""06 · 软对齐：仿论文图 3 (a)(d) 画示意热图，讲非单调对齐、the man → l' homme、与 Graves 2013 的区别（§5.2.1，§6.1）"""
from lib import *

P = []
P.append(header("软对齐：把 α_{ij} 画出来，就是一张对齐矩阵",
                "仿论文图 3 的布局画的示意热图：格子颜色越深 = α_{ij} 越大。数值是示意，不是论文的真实权重（论文用灰度，白 = 1）",
                6, "定性分析 · §5.2.1 / §6.1 / 图 3"))

ty = 172


def heat(x0, y0, src, tgt, M, cell, hl_rows=(), hl_cols=()):
    out = []
    for j, s in enumerate(src):
        cx = x0 + j * cell + cell / 2
        out.append(text(cx + 4, y0 - 8, s, 12.5, fill=ORANGE if j in hl_cols else INK, weight=700 if j in hl_cols else 400,
                        rotate=-90, family=FONT))
    for i, t in enumerate(tgt):
        cy = y0 + i * cell + cell / 2
        out.append(text(x0 - 8, cy + 4, t, 12.5, fill=ORANGE if i in hl_rows else INK, weight=700 if i in hl_rows else 400,
                        anchor="end"))
        for j in range(len(src)):
            v = M.get((i, j), 0.0)
            out.append(f'<rect x="{x0 + j * cell}" y="{y0 + i * cell}" width="{cell}" height="{cell}" '
                       f'fill="{mix("#FFFFFF", ORANGE, min(1, v * 1.05))}" stroke="#F1F5F9" stroke-width="1"/>')
    out.append(rect(x0, y0, len(src) * cell, len(tgt) * cell, "none", LINE, 1.2, 0))
    return "".join(out)


# ---------- (a) ----------
ax, aw = 60, 600
P.append(rect(ax, ty, aw, 660, "#FFFFFF", LINE, 1.2, 12))
P.append(text(ax + 22, ty + 34, "(a) 形容词和名词换了顺序", 17, weight=800))
P.append(text(ax + 22, ty + 58, "仿论文图 3(a)；横轴英语源句，纵轴生成的法语译文", 13, fill=MUTED))
srcA = ["The", "agreement", "on", "the", "European", "Economic", "Area", "was", "signed", "in", "August", "1992", ".", "<end>"]
tgtA = ["L'", "accord", "sur", "la", "zone", "économique", "européenne", "a", "été", "signé", "en", "août", "1992", ".", "<end>"]
MA = {(0, 0): .6, (0, 1): .2, (1, 1): .9, (2, 2): .7, (3, 3): .6, (3, 6): .3, (4, 6): .7, (4, 5): .2,
      (5, 5): .75, (5, 4): .2, (6, 4): .95, (7, 7): .6, (7, 8): .3, (8, 7): .45, (8, 8): .5, (9, 8): .9,
      (10, 9): .7, (10, 10): .15, (11, 10): .95, (12, 11): .95, (13, 12): .5, (13, 11): .15, (14, 13): .6}
cellA = 26
gxA, gyA = ax + 150, ty + 160
P.append(heat(gxA, gyA, srcA, tgtA, MA, cellA, hl_rows=(4, 5, 6), hl_cols=(4, 5, 6)))
# outline the reordered block
P.append(rect(gxA + 4 * cellA, gyA + 4 * cellA, 3 * cellA, 3 * cellA, "none", INK, 2, 3))
P.append(text(gxA, gyA + 15 * cellA + 30, ["方框：zone 先对上 Area，跳过 European、Economic；",
                                           "然后一次往回看一个词，补完 économique européenne"], 13, lh=1.5))
P.append(text(gxA, gyA + 15 * cellA + 80, "其余部分大体沿对角线：英法语序多数是单调的", 13, fill=MUTED))

# ---------- (d) ----------
dx, dw = 680, 400
P.append(rect(dx, ty, dw, 660, "#FFFFFF", LINE, 1.2, 12))
P.append(text(dx + 22, ty + 34, "(d) the man → l' homme", 17, weight=800))
P.append(text(dx + 22, ty + 58, "仿论文图 3(d) 的句尾一段", 13, fill=MUTED))
srcD = ["family", ",", "\"", "the", "man", "said", ".", "<end>"]
tgtD = ["famille", "\"", ",", "a", "dit", "l'", "homme", ".", "<end>"]
MD = {(0, 0): .95, (1, 2): .5, (1, 1): .3, (2, 1): .5, (2, 2): .3, (3, 5): .6, (3, 4): .2, (4, 5): .7,
      (5, 3): .45, (5, 4): .45, (6, 4): .9, (7, 6): .7, (8, 7): .8}
cellD = 30
gxD, gyD = dx + 110, ty + 160
P.append(heat(gxD, gyD, srcD, tgtD, MD, cellD, hl_rows=(5,), hl_cols=(3, 4)))
P.append(rect(gxD - 70, gyD + 5 * cellD, 70 + 8 * cellD, cellD, "none", ORANGE, 2.2, 3))
P.append(text(dx + 22, gyD + 9 * cellD + 40, ["l' 这一行同时看 the 和 man。", "只看 the 定不下是 le、la、les",
                                             "还是 l'，得看到后面的 man", "才能定下来（§5.2.1）"], 13, lh=1.5))
P.append(text(dx + 22, gyD + 9 * cellD + 150, ["硬对齐只能把 the 对 l'、man 对 homme，", "帮不上忙（§5.2.1）"], 13, fill=MUTED, lh=1.5))

# legend
lgx, lgy = dx + 22, ty + 630
P.append(text(lgx, lgy + 2, "α（示意）", 12, fill=MUTED))
for k in range(10):
    P.append(rect(lgx + 70 + k * 18, lgy - 10, 18, 14, mix("#FFFFFF", ORANGE, k / 9), "none", 0, 0))
P.append(text(lgx + 66, lgy + 20, "0", 11, fill=MUTED))
P.append(text(lgx + 70 + 180, lgy + 20, "1", 11, fill=MUTED, anchor="end"))

# ---------- right notes ----------
rx, rw = 1100, 440
y = ty
P.append(rect(rx, y, rw, 200, ORANGE_LL, ORANGE, 1.3, 12))
P.append(text(rx + 20, y + 32, "软对齐比硬对齐多了什么", 15.5, weight=800, fill=ORANGE))
P.append(text(rx + 20, y + 62, ["· 一个目标词可以同时参考几个源词（the + man）",
                                "· 源短语和目标短语长度不同也能自然处理，",
                                "　不必把词对到“空”（[NULL]）上（§5.2.1）",
                                "· α 由网络直接算出，可微，和翻译一起训练；",
                                "　不是传统 SMT 里要推断的隐变量（§3.1）"], 13.5, lh=1.6))

y = ty + 216
P.append(rect(rx, y, rw, 250, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 20, y + 32, "和 Graves（2013）的区别（§6.1）", 15.5, weight=800))
P.append(text(rx + 20, y + 62, ["Graves 在手写合成里也让输出去对齐输入：用高斯",
                                "混合核算 annotation 的权重，核的位置、宽度、混合",
                                "系数由对齐模型预测，且位置只能单调往前走。"], 13.5, lh=1.6))
# mini sketch: monotonic vs free
mx, my = rx + 30, y + 150
P.append(text(mx, my, "单调（Graves 2013）", 12.5, fill=MUTED, weight=700))
for k in range(5):
    P.append(rect(mx + k * 26, my + 12 + k * 10, 24, 8, mix("#FFFFFF", INK, 0.55), "none", 0, 2))
P.append(text(mx + 210, my, "可前可后（本文）", 12.5, fill=ORANGE, weight=700))
order = [0, 1, 4, 3, 2]
for k, o in enumerate(order):
    P.append(rect(mx + 210 + o * 26, my + 12 + k * 10, 24, 8, ORANGE, "none", 0, 2))
P.append(text(rx + 20, y + 238, "示意：每行一个目标词，色块是它看的源位置", 12, fill=MUTED))

y = ty + 482
P.append(rect(rx, y, rw, 178, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 20, y + 32, "为什么翻译需要“可前可后”", 15.5, weight=800))
P.append(text(rx + 20, y + 62, ["机器翻译常要（长距离）调序才能得到合乎语法",
                                "的译文，论文举的例子是英译德；只能单调前移",
                                "是很大的限制。代价是：每个目标词都要给源句",
                                "每个词算权重（第 4 张的 T_{x} × T_{y}）。"], 13.5, lh=1.6))

P.append(footer(6))
render("06-soft-alignment", "".join(P))
