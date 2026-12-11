"""01 · 方法总览：RNN Encoder–Decoder（一个 c）对比 RNNsearch（每步一个 c_i，按论文图 1 重画）"""
from lib import *

P = []
P.append(header("方法总览：从“整句一个 c”到“每个目标词一个 c_{i}”",
                "灰 = 基线 RNN Encoder–Decoder（Cho 2014a / Sutskever 2014，§2.1）；蓝 = 双向 RNN 编码器与 annotation；橙 = 对齐 / 注意力（§3）",
                1, "全流程 · §2.1 / §3 / 图 1"))

ty, th = 172, 470


def node(cx, cy, lab, kind="gray", w=62, h=40, size=16):
    if kind == "blue":
        f, s, c = BLUE_L, BLUE, BLUE
    elif kind == "orange":
        f, s, c = ORANGE_L, ORANGE, ORANGE
    elif kind == "ink":
        f, s, c = "#FFFFFF", INK, INK
    else:
        f, s, c = PANEL2, FAINT, INK
    return rect(cx - w / 2, cy - h / 2, w, h, f, s, 1.5, 8) + ctext(cx, cy, lab, size, fill=c, weight=700, family=MATH)


# ================= left: RNN Encoder–Decoder =================
lx, lw = 60, 600
P.append(rect(lx, ty, lw, th, PANEL, LINE, 1.4, 12))
P.append(text(lx + 24, ty + 36, "RNN Encoder–Decoder（RNNencdec）", 19, weight=800, fill=MUTED))
P.append(text(lx + 24, ty + 62, "编码器读完整句，只把最后的状态交给解码器", 14, fill=MUTED))

# encoder
ex = [lx + 70 + k * 100 for k in range(4)]
ey, xy_ = ty + 360, ty + 430
labs = ["x_{1}", "x_{2}", "x_{3}", "x_{Tx}"]
hl = ["h_{1}", "h_{2}", "h_{3}", "h_{Tx}"]
for k in range(4):
    P.append(ctext(ex[k], xy_, labs[k], 17, fill=INK, family=MATH, weight=600))
    P.append(arrow(ex[k], xy_ - 18, ex[k], ey + 22, INK, 1.4))
    P.append(node(ex[k], ey, hl[k]))
    if k < 3:
        P.append(arrow(ex[k] + 32, ey, ex[k + 1] - 34, ey, INK, 1.4))
P.append(text(ex[0] - 30, ey - 36, "编码器 h_{t} = f(x_{t}, h_{t−1})（式 1）", 13, fill=MUTED))

# c
cxp, cyp = lx + 470, ty + 250
P.append(rect(cxp - 48, cyp - 26, 96, 52, FAINT, FAINT, 1, 10))
P.append(ctext(cxp, cyp, "c", 24, fill="#FFFFFF", weight=800, family=MATH))
P.append(poly_arrow([(ex[3] + 32, ey), (cxp, ey), (cxp, cyp + 28)], INK, 1.6))
P.append(text(cxp + 56, cyp - 4, ["定长向量", "c = h_{Tx}"], 13.5, fill=MUTED))

# decoder
dx = [lx + 110 + k * 110 for k in range(3)]
dy, oy = ty + 160, ty + 100
for k in range(3):
    P.append(node(dx[k], dy, f"s_{{{k + 1}}}", "ink"))
    P.append(ctext(dx[k], oy, f"y_{{{k + 1}}}", 17, family=MATH, weight=600))
    P.append(arrow(dx[k], dy - 22, dx[k], oy + 14, INK, 1.4))
    if k < 2:
        P.append(arrow(dx[k] + 32, dy, dx[k + 1] - 34, dy, INK, 1.4))
    P.append(path(f"M{cxp - 48},{cyp - 4} C{dx[k] + 40},{cyp} {dx[k]},{dy + 60} {dx[k]},{dy + 23}", FAINT, 1.6, arrow=True))
P.append(text(dx[2] + 46, dy - 6, ["解码器：每一步", "都用同一个 c（式 2–3）"], 13, fill=MUTED))

# ================= right: RNNsearch =================
rx, rw = 680, 860
P.append(rect(rx, ty, rw, th, BLUE_LL, BLUE, 1.6, 12))
P.append(text(rx + 24, ty + 36, "RNNsearch（本文）", 19, weight=800, fill=BLUE))
P.append(text(rx + 24, ty + 62, "按论文图 1 重画", 14, fill=INK))

cols = [rx + 90 + k * 110 for k in range(4)]
xl = ["x_{1}", "x_{2}", "x_{3}", "x_{Tx}"]
yx, yb, yf = ty + 440, ty + 382, ty + 326
for k in range(4):
    P.append(ctext(cols[k], yx, xl[k], 17, family=MATH, weight=600))
    P.append(arrow(cols[k], yx - 18, cols[k], yb + 22, INK, 1.2))
    P.append(node(cols[k], yb, f"←h_{{{['1', '2', '3', 'Tx'][k]}}}", "blue", w=72, size=15))
    P.append(node(cols[k], yf, f"→h_{{{['1', '2', '3', 'Tx'][k]}}}", "blue", w=72, size=15))
    if k < 3:
        P.append(arrow(cols[k + 1] - 37, yb, cols[k] + 38, yb, BLUE, 1.4))
        P.append(arrow(cols[k] + 37, yf, cols[k + 1] - 38, yf, BLUE, 1.4))
P.append(text(cols[3] + 50, yf + 5, "前向", 13, fill=BLUE, weight=700))
P.append(text(cols[3] + 50, yb + 5, "后向", 13, fill=BLUE, weight=700))
P.append(text(cols[3] + 46, yb + 34, ["annotation", "h_{j} =", "[→h_{j}; ←h_{j}]"], 13, fill=BLUE, weight=600))

# alpha into plus
pcx, pcy = cols[1] + 55, ty + 214
P.append(plus_node(pcx, pcy, 15, ORANGE))
alph = ["α_{i,1}", "α_{i,2}", "α_{i,3}", "α_{i,Tx}"]
wid = [1.4, 3.6, 2.0, 1.2]
for k in range(4):
    P.append(path(f"M{cols[k]},{yf - 22} L{pcx + (k - 1.5) * 6},{pcy + 15}", ORANGE, wid[k], arrow=True))
    lxp = cols[k] + (pcx - cols[k]) * 0.35
    lyp = (yf - 22) + (pcy + 15 - (yf - 22)) * 0.35
    P.append(text(lxp + (8 if k >= 2 else -8), lyp, alph[k], 14, fill=ORANGE, weight=700, family=MATH,
                  anchor="start" if k >= 2 else "end"))
P.append(text(pcx + 24, pcy + 5, "c_{i}", 17, fill=ORANGE, weight=800, family=MATH))

# decoder
sx, sy = pcx, ty + 132
spx = sx - 140
P.append(node(sx, sy, "s_{i}", "ink"))
P.append(node(spx, sy, "s_{i−1}", "ink", w=70))
P.append(arrow(spx + 36, sy, sx - 34, sy, INK, 1.6))
P.append(arrow(pcx, pcy - 16, sx, sy + 22, ORANGE, 2))
P.append(ctext(sx, ty + 50 + 26, "", 1))
P.append(ctext(sx, sy - 66, "y_{i}", 17, family=MATH, weight=700))
P.append(arrow(sx, sy - 22, sx, sy - 52, INK, 1.4))
P.append(text(spx - 66, sy + 6, "y_{i−1}", 17, family=MATH, weight=700, anchor="end"))
P.append(arrow(spx - 62, sy, spx - 37, sy, INK, 1.4))
# score uses s_{i-1}
P.append(path(f"M{spx},{sy + 22} C{spx},{sy + 80} {pcx - 70},{pcy + 50} {pcx - 34},{pcy + 34}", ORANGE, 1.4,
              arrow=True, dash="5 4"))
P.append(text(rx + 18, sy + 64, ["用 s_{i−1}", "给每个 h_{j}", "打分 e_{ij}", "（第 4 张）"], 13, fill=ORANGE, weight=600))

# right text column
tx = rx + 560
P.append(rect(tx, ty + 90, 276, 360, "#FFFFFF", LINE, 1.2, 10))
items = [("① 编码", BLUE, ["双向 RNN 正反各读一遍，", "每个源词得到 annotation h_{j}", "（2n = 2000 维，第 3 张）"]),
         ("② 对齐", ORANGE, ["e_{ij} = a(s_{i−1}, h_{j})，", "softmax 得 α_{ij}，", "c_{i} = Σ_{j} α_{ij} h_{j}（第 4 张）"]),
         ("③ 解码", INK, ["s_{i} = f(s_{i−1}, y_{i−1}, c_{i})，", "p(y_{i} | …) = g(y_{i−1}, s_{i}, c_{i})", "（式 4，第 5 张）"])]
for k, (h_, col, body) in enumerate(items):
    yy = ty + 122 + k * 110
    P.append(text(tx + 18, yy, h_, 16, fill=col, weight=800))
    P.append(text(tx + 18, yy + 26, body, 13.5, lh=1.45))

# ================= bottom: three differences =================
by = 678
P.append(text(60, by, "三处改动（其余部分两种模型相同：同样数据、同样训练流程，§4）", 16, weight=800))
cards = [("上下文向量", "c（整句一个）", "c_{i}（每个目标词一个）", "式 2 中所有 y_{t} 共用 c；式 4 换成 c_{i}"),
         ("编码器输出", "只用最后状态 h_{Tx}", "保留整排 annotation h_{1…Tx}", "信息分散在整个序列里，按需取用（§3.1）"),
         ("对齐", "没有显式对齐", "前馈网络 a 打分，和翻译一起训练", "对齐不是隐变量，梯度可以直接回传（§3.1）")]
cw = (W - 120 - 2 * 18) / 3
for k, (t_, a, b, note) in enumerate(cards):
    x = 60 + k * (cw + 18)
    P.append(rect(x, by + 14, cw, 142, "#FFFFFF", LINE, 1.2, 12))
    P.append(text(x + 20, by + 48, t_, 16, weight=800))
    P.append(text(x + 20, by + 80, "RNNencdec", 13, fill=MUTED, weight=700))
    P.append(text(x + 120, by + 80, a, 14.5, fill=MUTED))
    P.append(text(x + 20, by + 110, "RNNsearch", 13, fill=ORANGE if k != 1 else BLUE, weight=700))
    P.append(text(x + 120, by + 110, b, 14.5, fill=ORANGE if k != 1 else BLUE, weight=700))
    P.append(text(x + 20, by + 140, note, 13, fill=MUTED))

P.append(footer(1))
render("01-method-overview", "".join(P))
