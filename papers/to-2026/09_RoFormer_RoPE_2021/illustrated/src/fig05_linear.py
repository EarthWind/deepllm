"""05 · 线性注意力：式 17–19；为什么加法式相对位置放不进去；Performer + RoPE（§4.4，图 3 右）"""
from lib import *

GRAY = "#94A3B8"
P = []
P.append(header("线性注意力：RoPE 只转 φ(q)、φ(k)，所以能放进不算 N×N 矩阵的注意力",
                "蓝 = 旋转；橙 = 用了 RoPE 的实验结果；灰 = 加法式做法与无 RoPE 基线。线性注意力的公式与 Performer 实验均出自 §3.3 与 §4.4",
                5, "性质 + 实验 · §3.3 + §4.4"))

# ---------- left: Eq 17 / 18 ----------
lx, ly, lw, lh = 60, 172, 500, 520
P.append(rect(lx, ly, lw, lh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 22, ly + 34, "从一般形式到线性注意力", 17, weight=700))
P.append(text(lx + 22, ly + 70, "式 17　Attn_{m} = Σ_{n} sim(q_{m}, k_{n}) v_{n} / Σ_{n} sim(q_{m}, k_{n})", 14.5, family=MATH))
P.append(text(lx + 22, ly + 96, "标准注意力：sim = exp(q_{m}^{T}k_{n}/√d)，要算每一对 → O(N^{2})", 13, fill=MUTED))
# N x N grid
P.append(grid(lx + 40, ly + 116, 6, 6, 18, lambda r, c: "#E2E8F0", "#FFFFFF", 1.2))
P.append(text(lx + 40 + 54, ly + 246, "N×N 分数矩阵", 12, anchor="middle", fill=MUTED, weight=600))
P.append(text(lx + 170, ly + 140, ["softmax 必须先有整张 N×N 分数，", "才能逐行归一化。"], 13.5, lh=1.55))
P.append(line(lx + 22, ly + 270, lx + lw - 22, ly + 270, LINE, 1.2))
P.append(text(lx + 22, ly + 302, "式 18　Attn_{m} = Σ_{n} ϕ(q_{m})^{T}φ(k_{n}) v_{n} / Σ_{n} ϕ(q_{m})^{T}φ(k_{n})", 14.5, family=MATH))
P.append(text(lx + 22, ly + 330, ["ϕ、φ 通常非负：Katharopoulos 等取 elu(x) + 1；", "Shen 等对 q、k 分别做 softmax。"], 13, lh=1.55, fill=MUTED))
P.append(rect(lx + 22, ly + 380, lw - 44, 56, PANEL, "none", 0, 8))
P.append(ctext(lx + lw / 2, ly + 408, "ϕ(q_{m})^{T} · [ Σ_{n} φ(k_{n}) v_{n}^{T} ]", 17, family=MATH, weight=600))
P.append(text(lx + 22, ly + 466, ["结合律：先把所有 k、v 累加成一个 d×d 矩阵，", "再与每个 q 相乘 → O(N)，**从不形成 N×N 矩阵**。"], 13.5, lh=1.55))

# ---------- middle: Eq 19 ----------
mx, my, mw, mh = 580, 172, 500, 520
P.append(rect(mx, my, mw, mh, BLUE_LL, BLUE, 1.4, 12))
P.append(text(mx + 22, my + 34, "RoPE 版本（式 19）", 17, weight=700, fill=BLUE))
P.append(rect(mx + 22, my + 54, mw - 44, 130, "#FFFFFF", BLUE, 1.2, 8))
P.append(ctext(mx + mw / 2, my + 88, "Σ_{n} ( R_{Θ,m} ϕ(q_{m}) )^{T} ( R_{Θ,n} φ(k_{n}) ) v_{n}", 16.5, family=MATH, weight=600, fill=BLUE))
P.append(line(mx + 60, my + 116, mx + mw - 60, my + 116, INK, 1.4))
P.append(ctext(mx + mw / 2, my + 146, "Σ_{n} ϕ(q_{m})^{T} φ(k_{n})", 16.5, family=MATH, weight=600))
P.append(text(mx + mw - 34, my + 172, "分母不转", 12.5, anchor="end", fill=MUTED, weight=700))
P.append(text(mx + 34, my + 172, "分子：先转再点积", 12.5, fill=BLUE, weight=700))
items = [("为什么能放进去", ["旋转作用在每个 token 自己的向量上，", "R_{Θ,n}φ(k_{n}) 仍可先与 v_{n} 累加，结合律不受影响。"], BLUE),
         ("为什么分母不转", ["旋转后点积可能为负，分母有变成 0 的风险；", "论文保持分母不变，避免除以 0。"], INK),
         ("代价", ["分子里会有负项，各 v 的权重不再严格是概率；", "论文认为仍能表示各 value 的重要性。"], INK)]
y = my + 228
for t, ls, col in items:
    P.append(text(mx + 22, y, t, 15, weight=800, fill=col))
    P.append(text(mx + 22, y + 28, ls, 13.5, lh=1.55))
    y += 98

# ---------- right: additive incompatible + experiment ----------
rx, ry, rw, rh = 1100, 172, 440, 190
P.append(rect(rx, ry, rw, rh, PANEL, LINE, 1.2, 12))
P.append(text(rx + 22, ry + 34, "加法式相对位置为什么不行（§1、§3.3）", 15.5, weight=700))
P.append(grid(rx + 26, ry + 60, 5, 5, 18, lambda r, c: mix(GRAY, "#FFFFFF", 0.35 + 0.12 * abs(r - c)), "#FFFFFF", 1.2))
P.append(text(rx + 26 + 45, ry + 168, "+ b_{m−n}", 13, anchor="middle", fill=GRAY, weight=700, family=MATH))
P.append(text(rx + 136, ry + 72, ["T5 偏置、Shaw、Transformer-XL 等", "都要给**每一对 (m, n)** 的分数加一项；", "线性注意力根本不算这张矩阵，",
                                  "无处可加。RoPE 则只改 q、k 本身。"], 13, lh=1.6))

ex, ey, ew, eh = 1100, 380, 440, 312
P.append(rect(ex, ey, ew, eh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(ex + 22, ey + 32, "Performer + RoPE，Enwik8（图 3 右）", 15.5, weight=700))
px0, px1, py0, py1 = ex + 60, ex + ew - 24, ey + 250, ey + 76
X = lambda k: px0 + k / 100 * (px1 - px0)
Y = lambda v: py0 - (v - 0.9) / 2.5 * (py0 - py1)
for v in (1.0, 1.5, 2.0, 2.5, 3.0):
    P.append(line(px0, Y(v), px1, Y(v), LINE, 1, dash="3 3"))
    P.append(text(px0 - 8, Y(v) + 4, f"{v:.1f}", 11.5, anchor="end", fill=MUTED, family=MONO))
for k in (0, 20, 40, 60, 80, 100):
    P.append(text(X(k), py0 + 18, str(k), 11.5, anchor="middle", fill=MUTED, family=MONO))
P.append(line(px0, py0, px1, py0, LINE, 1.2))
P.append(text(px1, py0 + 36, "训练步数（K）", 12, anchor="end", fill=MUTED))
P.append(text(px0 - 40, py1 - 14, "LM loss", 12, fill=MUTED))
WO = [(0.3, 3.28), (3, 3.1), (5, 2.95), (6, 2.8), (8, 2.4), (10, 2.2), (15, 1.9), (20, 1.73), (30, 1.56), (40, 1.47), (60, 1.37), (80, 1.33), (96, 1.31)]
WR = [(0.3, 3.13), (3, 2.6), (6, 2.3), (10, 2.0), (15, 1.72), (20, 1.55), (30, 1.4), (40, 1.33), (60, 1.26), (80, 1.22), (96, 1.21)]


def curve(pts, col):
    d = "M" + " L".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in pts)
    return path(d, col, 2.4)


P.append(curve(WO, GRAY))
P.append(curve(WR, ORANGE))
P.append(text(X(96), Y(1.31) - 10, "w/o RoPE ≈ 1.31", 12.5, anchor="end", fill=MUTED, weight=700))
P.append(text(X(96), Y(1.21) + 20, "w/ RoPE ≈ 1.21", 12.5, anchor="end", fill=ORANGE, weight=700))
P.append(text(ex + 22, ey + eh - 14, "曲线按原图描点（图中读数，非论文给出的数值）", 11.5, fill=MUTED))

# ---------- bottom: setup ----------
by = 710
P.append(rect(60, by, W - 120, 134, PANEL, "none", 0, 12))
P.append(text(84, by + 32, "实验设置（§4.4.1）与结论（§4.4.2）", 15.5, weight=700))
cols = [("数据", ["Enwik8：英文维基，含标记、", "特殊字符与其他语言文本"]),
        ("模型", ["12 层字符级 Performer", "768 维 · 12 头"]),
        ("训练", ["lr 1e-4 · batch 128", "最大长度固定 1024"]),
        ("对照", ["其余设置完全相同，", "只差有无 RoPE"]),
        ("结论", ["RoPE 收敛更快，同样步数下 loss 更低；", "同时保留线性复杂度"])]
xs = [84, 380, 640, 880, 1120]
for (t, ls), x in zip(cols, xs):
    P.append(text(x, by + 66, t, 14, weight=800, fill=ORANGE if t == "结论" else INK))
    P.append(text(x, by + 92, ls, 13.5, lh=1.5))
P.append(footer(5))
render("05-linear-attention", "".join(P))
