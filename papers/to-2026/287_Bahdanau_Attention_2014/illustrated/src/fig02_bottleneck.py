"""02 · 定长向量瓶颈：问题陈述 + 重画论文图 2（BLEU 随句长变化，四条曲线为图中读数）"""
from lib import *

P = []
P.append(header("定长向量瓶颈：句子越长，RNNencdec 越差",
                "灰 = RNNencdec（整句压成一个 c）；橙 = RNNsearch（每步重新取上下文）。曲线是从论文图 2 目测的读数，不是原始数据",
                2, "动机 · §1 / §5.1 / 图 2"))

ty, th = 172, 660

# ================= left: problem =================
lx, lw = 60, 560
P.append(rect(lx, ty, lw, th, PANEL, LINE, 1.4, 12))
P.append(text(lx + 24, ty + 36, "问题：长短句子都挤进同样大的 c", 18, weight=800))
P.append(text(lx + 24, ty + 62, "RNNencdec 的编码器、解码器各 1000 个隐藏单元（§4.2）", 13.5, fill=MUTED))


def sentence(y, n, label):
    out = [text(lx + 24, y + 15, label, 13.5, weight=700, fill=MUTED)]
    x0 = lx + 110
    cw_ = min(14, 300 / n)
    for k in range(n):
        out.append(rect(x0 + k * cw_, y, cw_ - 2, 22, BLUE_L, BLUE, 0.8, 2))
    end = x0 + n * cw_
    out.append(arrow(end + 6, y + 11, lx + 430, y + 11, FAINT, 1.6))
    out.append(rect(lx + 436, y - 6, 92, 34, FAINT, FAINT, 1, 7))
    out.append(ctext(lx + 482, y + 11, "c", 17, fill="#FFFFFF", weight=800, family=MATH))
    return "".join(out)


P.append(sentence(ty + 92, 10, "10 词"))
P.append(sentence(ty + 140, 50, "50 词"))
P.append(text(lx + 436, ty + 198, "同样大小", 13, fill=MUTED, weight=600))

P.append(text(lx + 24, ty + 236, "已有证据", 15.5, weight=800))
P.append(text(lx + 24, ty + 262, ["Cho 等（2014b）发现：基本编码器–解码器的性能",
                                  "随输入句长增加而迅速下降（§1）。"], 14, lh=1.5))
P.append(text(lx + 24, ty + 330, "本文的猜想", 15.5, weight=800))
P.append(text(lx + 24, ty + 356, ["把源句所有必要信息压进一个定长向量，可能就是",
                                  "瓶颈；比训练语料里的句子更长时尤其难（§1）。"], 14, lh=1.5))
P.append(text(lx + 24, ty + 424, "改法", 15.5, weight=800, fill=ORANGE))
P.append(text(lx + 24, ty + 450, ["把句子编码成一串向量，解码时按需挑选，",
                                  "不必把整句信息挤进一个向量（§1）。"], 14, lh=1.5))

P.append(rect(lx + 20, ty + 506, lw - 40, 134, "#FFFFFF", LINE, 1.2, 10))
P.append(text(lx + 38, ty + 534, "长句实例（§5.2.2，测试集里的 Disney 句子）", 14, weight=800))
P.append(text(lx + 38, ty + 560, ["RNNencdec-50 生成大约 30 个词之后开始偏离原意，",
                                  "后面还漏掉了右引号；RNNsearch-50 整句译对。",
                                  "附录 C 表 3 还给出 3 个 30 词以上长句的对照。"], 13.5, lh=1.55))

# ================= right: chart =================
cx, cw = 640, 900
P.append(rect(cx, ty, cw, th, "#FFFFFF", LINE, 1.2, 12))
P.append(text(cx + 24, ty + 36, "论文图 2 重画：测试集 BLEU 随句长的变化", 18, weight=800))
P.append(text(cx + 24, ty + 62, "全测试集（news-test-2014，3003 句，含有未知词的句子）。曲线为图中读数，约每 5 词取一点", 13.5, fill=MUTED))

gx0, gy0, gw, gh = cx + 80, ty + 570, cw - 220, 450


def X(L):
    return gx0 + L / 60 * gw


def Y(b):
    return gy0 - b / 30 * gh


for b in range(0, 31, 5):
    P.append(line(gx0, Y(b), gx0 + gw, Y(b), "#EEF2F7", 1))
    P.append(text(gx0 - 10, Y(b) + 5, str(b), 13, fill=MUTED, anchor="end"))
for L in range(0, 61, 10):
    P.append(line(X(L), gy0, X(L), gy0 + 6, INK, 1))
    P.append(ctext(X(L), gy0 + 22, str(L), 13, fill=MUTED))
P.append(line(gx0, gy0, gx0 + gw, gy0, INK, 1.3))
P.append(line(gx0, gy0, gx0, gy0 - gh, INK, 1.3))
P.append(ctext(gx0 + gw / 2, gy0 + 48, "源句长度（词）", 14, weight=600))
P.append(text(gx0 - 48, gy0 - gh / 2, "BLEU", 14, weight=600, rotate=-90, anchor="middle"))

# training length limits
for L, lab in ((30, "-30 模型训练句长上限"), (50, "-50 模型训练句长上限")):
    P.append(line(X(L), gy0, X(L), gy0 - gh, FAINT, 1.2, dash="4 4"))
    P.append(text(X(L) + 6, gy0 - gh + 14, lab, 12, fill=MUTED))

# curves: readings from Fig. 2 (approximate)
s50 = [(0, 12.5), (2, 18), (5, 21), (7, 23.3), (10, 24.7), (15, 26.2), (20, 27), (25, 27.6), (29, 27.8),
       (35, 26.6), (40, 26.8), (45, 26.9), (50, 26.2), (53, 27.5), (55, 26.5), (59, 26.5)]
s30 = [(0, 17), (2, 20.3), (5, 21.5), (7, 24.5), (10, 25.2), (15, 26.6), (20, 27), (25, 26), (30, 23.5),
       (35, 19.5), (40, 15.5), (45, 12.5), (47, 10.5), (50, 9.7), (53, 9.3), (55, 8), (59, 7.5)]
e50 = [(0, 15.5), (2, 17.5), (5, 18.6), (7, 20.6), (10, 21.2), (14, 22.4), (20, 22.5), (23, 21.8), (26, 20.4),
       (30, 19.3), (35, 17), (38, 15.8), (40, 14), (43, 12.3), (45, 10.5), (50, 8.9), (55, 7.3), (59, 6.5)]
e30 = [(0, 13), (2, 17.2), (5, 19.5), (7, 21), (10, 21), (14, 21.8), (17, 21.5), (20, 20.5), (23, 19.6),
       (26, 17.5), (30, 14.8), (35, 10), (38, 8), (40, 6.5), (45, 4.8), (50, 3.4), (55, 2), (59, 1.8)]


def curve(pts, col, sw, dash=None):
    d = "M" + " L".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in pts)
    return path(d, col, sw, dash=dash)


P.append(curve(e30, MUTED, 2.4, "7 5"))
P.append(curve(e50, MUTED, 2.6))
P.append(curve(s30, ORANGE, 2.4, "7 5"))
P.append(curve(s50, ORANGE, 3.2))

# end labels
P.append(text(X(59) + 8, Y(26.5) + 5, "RNNsearch-50", 13, fill=ORANGE, weight=800))
P.append(text(X(59) + 8, Y(7.5) - 4, "RNNsearch-30", 13, fill=ORANGE, weight=700))
P.append(text(X(59) + 8, Y(6.5) + 14, "RNNencdec-50", 13, fill=MUTED, weight=700))
P.append(text(X(59) + 8, Y(1.8) + 4, "RNNencdec-30", 13, fill=MUTED, weight=700))

# annotations
P.append(rect(X(40), Y(24.6), 190, 50, ORANGE_LL, ORANGE, 1.2, 8))
P.append(arrow(X(52), Y(24.6), X(53), Y(26.4), ORANGE, 1.4))
P.append(text(X(40) + 12, Y(24.6) + 20, ["50 词以上也不掉（§5.1）", "约 26–27.5（图中读数）"], 12.5, fill=ORANGE, weight=700, lh=1.4))
P.append(rect(X(8), Y(10.5), 178, 50, "#FFFFFF", MUTED, 1.2, 8))
P.append(arrow(X(8) + 178, Y(10.5) + 25, X(34.5), Y(10.6), MUTED, 1.4))
P.append(text(X(8) + 12, Y(10.5) + 20, ["RNNencdec 随长度急降", "20 词后两条灰线一路下滑"], 12.5, fill=INK, weight=700, lh=1.4))
P.append(text(gx0 + 12, gy0 - 14, "短句（< 10 词）四个模型差不多：都在 12–25 之间（图中读数）", 12.5, fill=MUTED))

P.append(text(cx + cw - 24, ty + th - 16, "论文图例写作 RNNenc-30 / RNNenc-50", 12, fill=FAINT, anchor="end"))

P.append(footer(2))
render("02-fixed-vector-bottleneck", "".join(P))
