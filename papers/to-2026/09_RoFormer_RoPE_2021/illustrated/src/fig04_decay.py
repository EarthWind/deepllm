"""04 · 远程衰减：式 35–37 的 Abel 变换上界，以及按论文公式重算的图 2（自己算，d = 128）"""
import cmath
from lib import *

P = []
P.append(header("远程衰减：相对距离越大，内积的“上界”越小",
                "橙 = 衰减曲线（按论文公式自己算）。衰减的是一个与内容无关的上界因子，不是每个注意力分数本身",
                4, "性质 · §3.3 + §3.4.3"))

D = 128
TH = [10000 ** (-2 * i / D) for i in range(D // 2)]


def bound(r):
    s, tot = 0, 0.0
    for t in TH:
        s += cmath.exp(1j * r * t)
        tot += abs(s)
    return tot / (D / 2)


V = [bound(r) for r in range(257)]

# ---------- left: derivation ----------
lx, ly, lw, lh = 60, 172, 600, 548
P.append(rect(lx, ly, lw, lh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 22, ly + 34, "推导（§3.4.3）", 17, weight=700))
steps = [
    ("① 两两分组写成复数（式 35）", ["(R_{m}q)^{T}(R_{n}k) = Re[ Σ_{i=0}^{d/2−1} q_{[2i:2i+1]} k^{*}_{[2i:2i+1]} e^{i(m−n)θi} ]"]),
    ("② 记号", ["h_{i} = q_{[2i:2i+1]} k^{*}_{[2i:2i+1]}（只依赖内容）", "S_{j} = Σ_{i=0}^{j−1} e^{i(m−n)θi}（只依赖距离），h_{d/2} = 0，S_{0} = 0"]),
    ("③ Abel 变换（分部求和，式 36）", ["Σ h_{i}(S_{i+1} − S_{i}) = − Σ S_{i+1}(h_{i+1} − h_{i})"]),
    ("④ 取绝对值放缩（式 37）", ["|Σ …| ≤ Σ |S_{i+1}| |h_{i+1} − h_{i}|", "　　 ≤ ( max_{i} |h_{i+1} − h_{i}| ) · Σ_{i} |S_{i+1}|"]),
]
y = ly + 72
for t, ls in steps:
    P.append(text(lx + 22, y, t, 15, weight=700, fill=INK))
    P.append(text(lx + 36, y + 30, ls, 14.5, family=MATH, lh=1.65))
    y += 30 + 24 * (len(ls) - 1) + 52
P.append(rect(lx + 22, ly + 440, lw - 44, 90, ORANGE_LL, ORANGE, 1.2, 8))
P.append(text(lx + 40, ly + 470, ["前一个因子只跟 q、k 的内容有关；后一个因子 (1/(d/2)) Σ|S_{i}|", "只跟相对距离 m − n 有关。论文用图 2 说明它随距离下降，",
                                 "并据此称 RoPE 具有远程衰减性质。"], 14, lh=1.6))

# ---------- right: chart ----------
rx, ry, rw, rh = 680, 172, 860, 548
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 22, ry + 34, "重画图 2：相对上界 (1/(d/2)) Σ_{i=1}^{d/2} |S_{i}| 随相对距离的变化", 16, weight=700))
P.append(text(rx + 22, ry + 58, "自己算，按论文公式复现：d = 128，θ_{i} = 10000^{−2i/d}（论文图中未写 d；d = 128 时形状与数值和原图最吻合）", 12.5, fill=MUTED))
px0, px1, py0, py1 = rx + 80, rx + rw - 40, ry + 470, ry + 92
X = lambda r: px0 + r / 256 * (px1 - px0)
Y = lambda v: py0 - v / 35 * (py0 - py1)
for v in range(0, 36, 5):
    P.append(line(px0, Y(v), px1, Y(v), LINE, 1, dash="3 3" if v else None))
    P.append(text(px0 - 10, Y(v) + 4, str(v), 12, anchor="end", fill=MUTED, family=MONO))
for r in range(0, 257, 50):
    P.append(text(X(r), py0 + 20, str(r), 12, anchor="middle", fill=MUTED, family=MONO))
P.append(text((px0 + px1) / 2, py0 + 44, "相对距离 |m − n|", 13, anchor="middle", fill=MUTED))
# paper window shading
P.append(rect(X(8), Y(20.5), X(256) - X(8), Y(6.5) - Y(20.5), ORANGE_LL, "none", 0, 0, opacity=0.7))
P.append(text(X(256) - 8, Y(20.5) - 8, "论文图 2 的显示范围：纵轴约 7–20，横轴约 8–256（图中读数）", 12, anchor="end", fill=ORANGE, weight=600))
d = "M" + " L".join(f"{X(r):.1f},{Y(v):.1f}" for r, v in enumerate(V))
P.append(path(d, ORANGE, 2.2))
for r in (0, 5, 50, 150, 250):
    P.append(circle(X(r), Y(V[r]), 4, ORANGE, "#FFFFFF", 1.5))
labs = {0: (14, -6, "r = 0：32.5（= (d/2+1)/2）"), 5: (12, -4, "r = 5：20.8"), 50: (6, -22, "r = 50：12.6"),
        150: (6, 34, "r = 150：7.6"), 250: (-10, 34, "r = 250：6.5")}
for r, (dx, dy, s) in labs.items():
    P.append(text(X(r) + dx, Y(V[r]) + dy, s, 12.5, weight=700, fill=INK, anchor="end" if r == 250 else "start"))
P.append(text(rx + 22, ry + rh - 18, "整体下降、局部振荡：与原图一致。r = 0 时所有相位都是 1，S_{j} = j，平均值最大（自己算）", 12.5, fill=MUTED))

# ---------- bottom: caveats ----------
by = 736
P.append(rect(60, by, W - 120, 108, PANEL, "none", 0, 12))
P.append(text(84, by + 32, "怎么读这个“衰减”（配套导读 §4）", 15.5, weight=700))
cav = [("衰减的是上界", ["不等式只说内积的绝对值不超过", "“内容因子 × 距离因子”"]),
       ("单个分数会振荡", ["每个平面的旋转都保持范数，没有", "乘小于 1 的系数；cos 是周期函数"]),
       ("内容可以抵消", ["h_{i} 由模型学出，可以放大某些频率；", "真实注意力仍取决于内容与训练"])]
for i, (t, ls) in enumerate(cav):
    x = 84 + i * 492
    P.append(text(x, by + 62, t, 14.5, weight=800, fill=ORANGE if i == 0 else INK))
    P.append(text(x + 130, by + 62, ls, 13, lh=1.5))
P.append(footer(4))
render("04-long-term-decay", "".join(P))
