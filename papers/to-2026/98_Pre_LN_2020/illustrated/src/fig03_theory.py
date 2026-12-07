"""03 · 理论：三个引理串成定理 1（§3.3）。下方两张小图按引理 2 与定理 1 的公式绘制（理论曲线，非实测）。"""
import math
from lib import *

P = []
P.append(header("LayerNorm 把梯度除以输入尺度：Post-LN 的输入不变，Pre-LN 的输入随深度变大",
                "简化设定：单头、W^{Q} = W^{K} = 0（注意力均匀）、矩阵均为 d×d、Xavier 初始化、高斯输入。只描述初始化时刻",
                3, "理论 · §3.3"))

steps = [
    ("引理 1", "ReLU 砍掉一半能量",
     ["X ~ N(0, σ^{2}I)", "E‖ReLU(X)‖^{2} = ½σ^{2}d"], INK, PANEL),
    ("引理 2", "隐状态尺度",
     ["Post-LN：E‖x^{post,5}‖^{2} = 1.5d", "Pre-LN：(1+l/2)d ≤ E‖x_{l}‖^{2} ≤ (1+3l/2)d"], INK, PANEL),
    ("引理 3", "LN 的 Jacobian",
     ["‖J_{LN}(x)‖_{2} = O(√d / ‖x‖_{2})", "输入放大 k 倍，梯度缩小 k 倍"], ORANGE, ORANGE_LL),
    ("定理 1", "最后一层 FFN 的梯度",
     ["Post-LN：‖∂L/∂W^{2,L}‖_{F} ≤ O(d√ln d)", "Pre-LN：≤ O(d√(ln d / L))"], ORANGE, ORANGE_LL),
]
x0, y0, bw, bh, gp = 60, 176, 350, 150, 26
for i, (k, t, body, col, fill) in enumerate(steps):
    x = x0 + i * (bw + gp)
    P.append(rect(x, y0, bw, bh, fill, col if col == ORANGE else LINE, 1.5, 12))
    P.append(tag(x + 18, y0 + 16, k, col if col == ORANGE else INK, size=14))
    P.append(text(x + 108, y0 + 34, t, 17, weight=700, fill=col))
    P.append(text(x + 18, y0 + 84, body, 15.5 if i != 1 else 14, family=FONT, lh=1.9))
    if i < 3:
        P.append(arrow(x + bw + 3, y0 + bh / 2, x + bw + gp - 3, y0 + bh / 2, INK, 1.8))

# ---------------- bottom-left: lemma 2 curves ----------------
def axes(ax, ay, aw, ah, xs, xlab, ylab, ymax, yticks):
    out = [line(ax, ay + ah, ax + aw, ay + ah, INK, 1.3), line(ax, ay, ax, ay + ah, INK, 1.3)]
    for v in yticks:
        yy = ay + ah * (1 - v / ymax)
        out.append(line(ax, yy, ax + aw, yy, LINE, 0.8))
        out.append(text(ax - 8, yy + 4, f"{v:g}", 12.5, fill=MUTED, anchor="end"))
    for v in xs:
        xx = ax + aw * (v - xs[0]) / (xs[-1] - xs[0])
        out.append(text(xx, ay + ah + 20, str(v), 12.5, fill=MUTED, anchor="middle"))
    out.append(text(ax + aw / 2, ay + ah + 42, xlab, 13, fill=MUTED, anchor="middle"))
    out.append(text(ax - 40, ay - 20, ylab, 13.5, fill=MUTED, weight=600))
    return "".join(out)


ax, ay, aw, ah = 120, 470, 560, 270
P.append(rect(60, 364, 700, 480, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, 396, "① 引理 2：最后一个 LN 的输入有多大", 16.5, weight=700))
P.append(axes(ax, ay, aw, ah, list(range(0, 13, 2)), "层号 l", "E‖x‖^{2} / d", 20, [0, 5, 10, 15, 20]))


def X(l):
    return ax + aw * l / 12


def Y(v):
    return ay + ah * (1 - v / 20)


band_top = [(X(l / 4), Y(1 + 1.5 * l / 4)) for l in range(0, 49)]
band_bot = [(X(l / 4), Y(1 + 0.5 * l / 4)) for l in range(48, -1, -1)]
pts = band_top + band_bot
P.append(f'<path d="M{" L".join(f"{a:.1f},{b:.1f}" for a, b in pts)} Z" fill="{BLUE_L}" stroke="none"/>')
P.append(path(" ".join(f"{'M' if i == 0 else 'L'}{a:.1f},{b:.1f}" for i, (a, b) in enumerate(band_top)), BLUE, 2.4))
P.append(path(" ".join(f"{'M' if i == 0 else 'L'}{a:.1f},{b:.1f}" for i, (a, b) in enumerate(band_bot)), BLUE, 1.4,
              dash="5 5"))
P.append(path(f"M{X(0.5)},{Y(1.5)} L{X(12)},{Y(1.5)}", INK, 2.6))
P.append(text(X(0.6), Y(17.5), "Pre-LN：(1+l/2)d … (1+3l/2)d", 14.5, weight=700, fill=BLUE))
P.append(text(X(0.6), Y(15.4), "随深度线性增长（蓝色带）", 13.5, fill=BLUE))
P.append(text(X(7), Y(1.5) - 12, "Post-LN：恒为 1.5d", 14.5, weight=700, fill=INK))

# ---------------- bottom-right: theorem 1 ----------------
bx, by, bw2, bh2 = 860, 470, 620, 270
P.append(rect(800, 364, 740, 480, "#FFFFFF", LINE, 1.2, 12))
P.append(text(820, 396, "② 定理 1：最后一层梯度上界随层数 L 怎么变（相对值）", 16.5, weight=700))
P.append(axes(bx, by, bw2, bh2, [1, 4, 8, 12, 16, 20, 24], "层数 L", "梯度上界（Post-LN = 1）", 1.2,
              [0, 0.4, 0.8, 1.2]))


def BX(L):
    return bx + bw2 * (L - 1) / 23


def BY(v):
    return by + bh2 * (1 - v / 1.2)


P.append(path(f"M{BX(1)},{BY(1)} L{BX(24)},{BY(1)}", INK, 2.6))
d = " ".join(f"{'M' if i == 0 else 'L'}{BX(L):.1f},{BY(1 / math.sqrt(L)):.1f}"
             for i, L in enumerate([1 + k * 0.25 for k in range(93)]))
P.append(path(d, BLUE, 2.8))
P.append(text(BX(14), BY(1) - 12, "Post-LN：O(d√ln d)，与 L 无关", 14.5, weight=700))
P.append(text(BX(9), BY(1 / math.sqrt(9)) - 18, "Pre-LN：∝ 1/√L", 14.5, weight=700, fill=BLUE))

P.append(rect(820, 790, 700, 40, ORANGE_LL, "none", 0, 8))
P.append(text(840, 816, "√L 的来源：Final LN 的输入 ‖x_{L+1}‖ ∝ √L（引理 2）× Jacobian √d/‖x‖（引理 3）", 14,
              weight=700, fill=ORANGE))
P.append(rect(80, 790, 660, 40, PANEL2, "none", 0, 8))
P.append(text(100, 816, "Post-LN：每层末尾的 LN 把尺度拉回 √d，进入 FFN 后再加约 d/2", 14, fill=INK))

P.append(footer(3))
render("03-gradient-theory", "".join(P))
