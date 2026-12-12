"""06 · 句向量与长句：重画论文图 2（PCA，点位为图中读数）与图 3（BLEU 随句长 / 词频排名，曲线为图中读数）"""
from lib import *

P = []
P.append(header("句向量有意义，长句也不怕：论文图 2 与图 3",
                "蓝 / 橙 = 图 2 里的两组短语；橙 = LSTM，灰 = 基线 SMT。上：隐藏状态的 PCA 投影（§3.8）；下：按句长 / 词频排名排序的 BLEU（§3.7）。点位与曲线均为图中读数",
                6, "分析 · §3.7 / §3.8 / 图 2 / 图 3 / 表 3"))

ty = 172
pw = (W - 120 - 20) / 2
ph1 = 330
ph2 = H - 50 - (ty + ph1 + 16)


def scatter(x0, y0, title, sub, pts, xr, yr, groups_note):
    out = [rect(x0, y0, pw, ph1, "#FFFFFF", LINE, 1.2, 12),
           text(x0 + 22, y0 + 32, title, 16.5, weight=800),
           text(x0 + 22, y0 + 54, sub, 12.5, fill=MUTED)]
    gx, gy, gw, gh = x0 + 50, y0 + 70, pw - 80, ph1 - 128
    out.append(rect(gx, gy, gw, gh, "#FFFFFF", LINE, 1, 4))
    X = lambda v: gx + (v - xr[0]) / (xr[1] - xr[0]) * gw
    Y = lambda v: gy + gh - (v - yr[0]) / (yr[1] - yr[0]) * gh
    for v in (xr[0], 0, xr[1]):
        out.append(ctext(X(v), gy + gh + 14, f"{v:g}", 11.5, fill=FAINT))
    for v in (yr[0], 0, yr[1]):
        out.append(text(gx - 6, Y(v) + 4, f"{v:g}", 11.5, fill=FAINT, anchor="end"))
    for px, py, lab, grp, *left in pts:
        col = BLUE if grp == 0 else ORANGE
        out.append(circle(X(px), Y(py), 5, "#FFFFFF", col))
        if left and left[0] == 2:
            out.append(text(X(px) + 10, Y(py) + 24, lab, 13, fill=col, weight=600))
        elif left:
            out.append(text(X(px) - 10, Y(py) + 5, lab, 13, fill=col, weight=600, anchor="end"))
        else:
            out.append(text(X(px) + 10, Y(py) + 5, lab, 13, fill=col, weight=600))
    out.append(text(x0 + 22, y0 + ph1 - 12, groups_note, 12.5, fill=INK))
    return "".join(out)


left_pts = [(0.6, 3.0, "Mary admires John", 0), (2.1, 2.0, "Mary is in love with John", 0), (4.4, 0.0, "Mary respects John", 0),
            (-7.0, -0.7, "John admires Mary", 1), (-6.0, -2.0, "John is in love with Mary", 1), (-6.3, -4.9, "John respects Mary", 1)]
right_pts = [(-1.0, 14.0, "I was given a card by her in the garden", 0), (-2.4, 10.0, "In the garden , she gave me a card", 0, 1),
             (1.2, 8.2, "She gave me a card in the garden", 0), (-2.0, -5.0, "She was given a card by me in the garden", 1),
             (-6.4, -7.3, "In the garden , I gave her a card", 1, 2), (2.4, -15.5, "I gave her a card in the garden", 1)]
P.append(scatter(60, ty, "图 2 左：词序决定位置", "同样三个词，换主宾就落到另一团（词袋模型做不到）", left_pts, (-8, 10), (-6, 4),
                 "蓝 = Mary 是主语，橙 = John 是主语；两团内部结构相似"))
P.append(scatter(60 + pw + 20, ty, "图 2 右：主动 / 被动几乎不变", "“她给我卡”的四种说法聚在一起，与“我给她卡”分开", right_pts, (-15, 20), (-20, 15),
                 "蓝 = 她 → 我，橙 = 我 → 她；语态和状语位置的影响小于语义"))


def chart(x0, y0, title, sub, xs, xlabels, lstm, base, xr, note):
    out = [rect(x0, y0, pw, ph2, "#FFFFFF", LINE, 1.2, 12),
           text(x0 + 22, y0 + 32, title, 16.5, weight=800),
           text(x0 + 22, y0 + 54, sub, 12.5, fill=MUTED)]
    gx, gy, gw, gh = x0 + 60, y0 + 76, pw - 110, ph2 - 150
    X = lambda v: gx + (v - xr[0]) / (xr[1] - xr[0]) * gw
    Y = lambda b: gy + gh - (b - 20) / 22 * gh
    for b in (20, 25, 30, 35, 40):
        out.append(line(gx, Y(b), gx + gw, Y(b), "#EEF2F7", 1))
        out.append(text(gx - 8, Y(b) + 4, str(b), 12, fill=MUTED, anchor="end"))
    out.append(line(gx, gy + gh, gx + gw, gy + gh, INK, 1.2))
    for v, lab in zip(xs, xlabels):
        out.append(ctext(X(v), gy + gh + 16, lab, 12, fill=MUTED))
    out.append(text(gx - 44, gy + gh / 2, "BLEU", 12.5, weight=600, rotate=-90, anchor="middle"))
    for ys, col, sw in ((base, MUTED, 2.2), (lstm, ORANGE, 2.8)):
        d = "M" + " L".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(xs, ys))
        out.append(path(d, col, sw))
        for a, b in zip(xs, ys):
            out.append(circle(X(a), Y(b), 3.5, col, col))
    out.append(text(gx + gw - 4, gy + 14, "LSTM（34.8）", 13, fill=ORANGE, weight=800, anchor="end"))
    out.append(text(gx + gw - 4, gy + 32, "基线 SMT（33.3）", 13, fill=MUTED, weight=700, anchor="end"))
    out.append(text(x0 + 22, y0 + ph2 - 18, note, 12.5, fill=INK))
    return "".join(out)


y2 = ty + ph1 + 16
# Fig. 3 left: categorical x positions labelled by sentence length (first point at length ~4 omitted)
P.append(chart(60, y2, "图 3 左：按句长排序", "横轴是排序后的测试句，刻度标实际句长（词）；最左端一个极短句的点略去",
               list(range(8)), ["7", "8", "12", "17", "22", "28", "35", "79"],
               [31.2, 24.0, 33.8, 33.2, 34.7, 35.8, 36.4, 34.2], [27.7, 23.5, 31.1, 31.2, 33.2, 33.9, 33.6, 34.0], (-0.3, 7.3),
               "论文：35 词以下没有退化，最长的句子只有轻微下降"))
P.append(chart(60 + pw + 20, y2, "图 3 右：按平均词频排名排序", "越往右，句子里的罕见词越多",
               [100, 200, 500, 1000, 1500, 2000, 2500, 3000], ["", "", "500", "1000", "1500", "2000", "2500", "3000"],
               [40.4, 39.1, 38.6, 36.9, 36.4, 35.0, 32.5, 28.8], [37.0, 35.3, 34.7, 33.8, 33.8, 34.2, 32.2, 30.2], (0, 3200),
               "罕见词最多的一端 LSTM 低于 SMT（图中读数）；可能与 80k 词表有关（我们的推断）"))

P.append(footer(6))
render("06-representations-and-long-sentences", "".join(P))
