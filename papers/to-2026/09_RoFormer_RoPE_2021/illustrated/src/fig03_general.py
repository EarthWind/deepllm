"""03 · 一般形式：d/2 个二维子空间、块对角 R（式 14–16）、逐元素实现（式 34）、多频率谱（自己算）"""
from lib import *

P = []
P.append(header("一般形式：把 d 维拆成 d/2 个平面，每个平面用不同转速旋转",
                "蓝 = 旋转块；橙 = 频率 θ_{i} 与波长。R 是块对角正交矩阵，实际计算不用矩阵乘，只需逐元素乘 cos、sin",
                3, "方法 · §3.2.2 + §3.4.2"))

TINTS = [BLUE, "#3B82F6", "#60A5FA", "#93C5FD"]

# ---------- left: block-diagonal R ----------
lx, ly, lw, lh = 60, 172, 500, 350
P.append(rect(lx, ly, lw, lh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 22, ly + 32, "式 15：块对角旋转矩阵 R^{d}_{Θ,m}（示意 d = 8）", 15.5, weight=700))
gx, gy, c = lx + 40, ly + 80, 26
for r in range(8):
    for col in range(8):
        blk = r // 2
        inb = col // 2 == blk
        f = mix(TINTS[blk], "#FFFFFF", 0.78) if inb else "#F8FAFC"
        P.append(f'<rect x="{gx + col * c}" y="{gy + r * c}" width="{c}" height="{c}" fill="{f}" stroke="#FFFFFF" stroke-width="1.5"/>')
        if not inb:
            P.append(ctext(gx + col * c + c / 2, gy + r * c + c / 2, "0", 11, fill=FAINT))
for b in range(4):
    x, y = gx + b * 2 * c, gy + b * 2 * c
    P.append(rect(x, y, 2 * c, 2 * c, "none", TINTS[b], 1.8, 3))
    P.append(text(gx + 8 * c + 24, y + c + 5, f"第 {b + 1} 块：转 mθ_{{{b + 1}}}", 13.5, fill=INK, weight=600))
P.append(text(lx + 22, ly + 314, ["每个 2×2 块就是第 2 页的旋转，第 i 块转 mθ_{i}；", "块与块之间全是 0，互不干扰（论文图 1）"], 13.5, lh=1.5, fill=INK))
P.append(text(lx + 22, ly + 62, "Θ = { θ_{i} = 10000^{−2(i−1)/d} }，i = 1, …, d/2；d 须为偶数", 14, family=MATH, weight=700, fill=ORANGE))

# ---------- middle: Eq 16 + Eq 34 ----------
mx, my, mw, mh = 580, 172, 520, 350
P.append(rect(mx, my, mw, mh, BLUE_LL, BLUE, 1.4, 12))
P.append(text(mx + 22, my + 32, "代入注意力（式 16）", 15.5, weight=700, fill=BLUE))
P.append(text(mx + 22, my + 68, "q_{m}^{T}k_{n} = (R_{Θ,m}W_{q}x_{m})^{T}(R_{Θ,n}W_{k}x_{n})", 16.5, family=MATH, weight=600))
P.append(text(mx + 22, my + 102, "　　　= x_{m}^{T}W_{q}^{T} R_{Θ,n−m} W_{k}x_{n}", 16.5, family=MATH, weight=600))
P.append(text(mx + 22, my + 132, ["R_{Θ,n−m} = (R_{Θ,m})^{T}R_{Θ,n}：绝对位置合并成相对位置。", "R 是正交矩阵，不改范数，论文称这保证编码过程的稳定。"], 13.5, lh=1.55))
P.append(line(mx + 22, my + 176, mx + mw - 22, my + 176, BLUE_L, 1.4))
P.append(text(mx + 22, my + 204, "高效实现（式 34）：R 很稀疏，不必做矩阵乘", 15.5, weight=700, fill=BLUE))
colx = [mx + 40, mx + 150, mx + 290, mx + 400]
cols = [["x_{1}", "x_{2}", "x_{3}", "x_{4}", "⋮"], ["cos mθ_{1}", "cos mθ_{1}", "cos mθ_{2}", "cos mθ_{2}", "⋮"],
        ["−x_{2}", "x_{1}", "−x_{4}", "x_{3}", "⋮"], ["sin mθ_{1}", "sin mθ_{1}", "sin mθ_{2}", "sin mθ_{2}", "⋮"]]
for j, (x, vals) in enumerate(zip(colx, cols)):
    w = 64 if j in (0, 2) else 96
    for r, v in enumerate(vals):
        y = my + 222 + r * 22
        if v != "⋮":
            fill = mix(TINTS[r // 2], "#FFFFFF", 0.8) if j in (0, 2) else (ORANGE_LL)
            P.append(rect(x, y, w, 20, fill, "none", 0, 3))
        P.append(ctext(x + w / 2, y + 10, v, 12.5, family=MATH, fill=ORANGE if j in (1, 3) and v != "⋮" else INK))
P.append(ctext(mx + 124, my + 266, "⊗", 18, weight=700))
P.append(ctext(mx + 270, my + 266, "+", 20, weight=700))
P.append(ctext(mx + 374, my + 266, "⊗", 18, weight=700))
P.append(text(mx + 22, my + 342, "R x = x ⊗ cos + rotate(x) ⊗ sin：多两次逐元素乘，代价 O(d)", 13, fill=MUTED, weight=600))

# ---------- right: pairing layouts ----------
rx, ry, rw, rh = 1120, 172, 420, 350
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 22, ry + 32, "两种配对方式（实现细节，非论文内容）", 15.5, weight=700))


def strip(x, y, pairs_of, lab, sub):
    out = [text(x, y - 12, lab, 14, weight=700), text(x + 380, y - 12, sub, 12, fill=MUTED, anchor="end")]
    for k in range(8):
        col = TINTS[pairs_of[k]]
        out.append(rect(x + k * 46, y, 42, 34, mix(col, "#FFFFFF", 0.75), col, 1.4, 5))
        out.append(ctext(x + k * 46 + 21, y + 17, f"x_{{{k + 1}}}", 14, family=MATH, weight=700))
    return "".join(out)


P.append(strip(rx + 22, ry + 82, [0, 0, 1, 1, 2, 2, 3, 3], "论文式 34：相邻配对", "(x_{1},x_{2}), (x_{3},x_{4}) …"))
P.append(strip(rx + 22, ry + 170, [0, 1, 2, 3, 0, 1, 2, 3], "许多实现：前半 / 后半配对", "(x_{1},x_{5}), (x_{2},x_{6}) …"))
P.append(text(rx + 22, ry + 238, ["同色两格组成一个旋转平面。后者即常见的", "rotate_half：cat(−x_{后半}, x_{前半})。", "两者只差一个固定的维度置换：从头训练时数学等价；",
                                  "但已训练权重是按其中一种排布学出来的，", "**加载 checkpoint 时不能混用**（配套导读 §7）。"], 13, lh=1.55))

# ---------- bottom: spectrum ----------
bx, by, bw, bh = 60, 540, W - 120, 306
P.append(rect(bx, by, bw, bh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(bx + 22, by + 32, "多频率谱：每个平面一圈要走多少个 token（自己算：d = 128，θ_{i} = 10000^{−2(i−1)/d}，波长 λ_{i} = 2π/θ_{i}）", 15.5, weight=700))
px0, px1, py0, py1 = bx + 90, bx + 1040, by + 270, by + 62
X = lambda i: px0 + (i - 1) / 63 * (px1 - px0)
Y = lambda lv: py0 - lv / 5 * (py0 - py1)
for e in range(6):
    yy = Y(e)
    P.append(line(px0 - 6, yy, px1 + 10, yy, LINE, 1, dash="3 3" if e else None))
    P.append(text(px0 - 12, yy + 4, ["1", "10", "100", "1K", "10K", "100K"][e], 12, anchor="end", fill=MUTED, family=MONO))
P.append(text(px0 - 60, py1 - 10, "λ（token，对数轴）", 12, fill=MUTED))
for i in range(1, 65):
    lam = 2 * math.pi * 10000 ** (2 * (i - 1) / 128)
    lv = math.log10(lam)
    P.append(rect(X(i) - 5.5, Y(lv), 11, py0 - Y(lv), ORANGE if i in (1, 17, 33, 49, 64) else ORANGE_L, "none", 0, 1))
for i in (1, 17, 33, 49, 64):
    P.append(text(X(i), py0 + 20, f"i={i}", 12, anchor="middle", fill=MUTED, family=MONO))
y512 = Y(math.log10(512))
P.append(line(px0 - 6, y512, px1 + 10, y512, BLUE, 1.6, dash="6 4"))
P.append(text(px0 + 6, y512 - 8, "512 = BERT 实验的最大序列长度", 12.5, fill=BLUE, weight=700))
tbl = [("i = 1", "θ = 1", "λ ≈ 6.28"), ("i = 17", "θ = 0.1", "λ ≈ 62.8"), ("i = 33", "θ = 0.01", "λ ≈ 628"),
       ("i = 49", "θ = 0.001", "λ ≈ 6,283"), ("i = 64", "θ ≈ 1.15×10^{−4}", "λ ≈ 54,410")]
tx = bx + 1090
P.append(text(tx, by + 70, "关键点（自己算）", 14, weight=700))
for k, (a, b, c2) in enumerate(tbl):
    y = by + 100 + k * 26
    P.append(text(tx, y, a, 13, family=MONO, fill=MUTED))
    P.append(text(tx + 70, y, b, 13, family=MATH))
    P.append(text(tx + 380, y, c2, 13, family=MATH, weight=700, fill=ORANGE, anchor="end"))
P.append(text(tx, by + 248, ["前几个平面几个 token 就转一圈，管近处；", "最后几个平面一圈 5 万多 token，管远处。"], 13, lh=1.55))
P.append(footer(3))
render("03-general-form", "".join(P))
