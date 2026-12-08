"""02 · 门控在做什么：单个隐单元的响应面（自己画的示意）与 y = x0·x1 玩具实验（配套代码第 3 节）"""
from lib import *
import math

P = []
P.append(header("门控在做什么：每个隐单元从“折线”变成“两个线性函数相乘”",
                "论文不解释为什么有效。本页是帮助理解的示意：输入取二维 x = (x₀, x₁)，画出一个隐单元的输出随输入怎样变化",
                2, "核心机制 · §2 式 6（示意）"))

def sig(z):
    return 1 / (1 + math.exp(-z))

def heat(x0, y0, size, fn, n=28, title="", sub="", col_pos=BLUE, col_neg="#9CA3AF", vmax=4.0):
    out = [rect(x0 - 2, y0 - 2, size + 4, size + 4, "none", LINE, 1.2, 4)]
    c = size / n
    for i in range(n):
        for j in range(n):
            u = -2 + 4 * (j + 0.5) / n
            v = 2 - 4 * (i + 0.5) / n
            z = fn(u, v)
            t = max(-1.0, min(1.0, z / vmax))
            fill = mix("#FFFFFF", col_pos, t) if t >= 0 else mix("#FFFFFF", col_neg, -t)
            out.append(f'<rect x="{x0 + j * c:.1f}" y="{y0 + i * c:.1f}" width="{c + 0.4:.1f}" height="{c + 0.4:.1f}" fill="{fill}"/>')
    out.append(line(x0, y0 + size / 2, x0 + size, y0 + size / 2, "#FFFFFF", 0.8, opacity=0.7))
    out.append(line(x0 + size / 2, y0, x0 + size / 2, y0 + size, "#FFFFFF", 0.8, opacity=0.7))
    out.append(text(x0 + size / 2, y0 - 44, title, 16, weight=800, anchor="middle"))
    out.append(text(x0 + size / 2, y0 - 20, sub, 14, family=MATH, anchor="middle", fill=MUTED))
    return "".join(out)

w = (1.0, 1.0)
v = (1.0, -1.0)
dot = lambda a, b: a[0] * b[0] + a[1] * b[1]
lx, ly = 60, 178
P.append(rect(lx, ly, 1000, 520, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 22, ly + 34, "一个隐单元的输出（w = (1, 1)，v = (1, −1)，横轴 x₀、纵轴 x₁，范围 [−2, 2]）", 16, weight=700))
size = 260
y0 = ly + 140
P.append(heat(lx + 50, y0, size, lambda a, b: max(0.0, dot((a, b), w)), title="ReLU 单元", sub="max(0, x·w)", col_pos="#475569"))
P.append(heat(lx + 370, y0, size, lambda a, b: dot((a, b), w) * dot((a, b), v), title="Bilinear 单元", sub="(x·w)(x·v) = x₀² − x₁²"))
P.append(heat(lx + 690, y0, size, lambda a, b: (lambda z: z * sig(z))(dot((a, b), w)) * dot((a, b), v), title="SwiGLU 单元", sub="Swish(x·w)·(x·v)"))
P.append(text(lx + 50 + size / 2, y0 + size + 34, ["一个半平面上的斜坡：", "只看 x 在 w 方向上的投影"], 13.5, anchor="middle", lh=1.5))
P.append(text(lx + 370 + size / 2, y0 + size + 34, ["马鞍面：两个方向的投影相乘，", "一个单元就有二次交互"], 13.5, anchor="middle", lh=1.5, fill=BLUE))
P.append(text(lx + 690 + size / 2, y0 + size + 34, ["Swish 那一路接近 0 时，", "整个单元被“关掉”"], 13.5, anchor="middle", lh=1.5, fill=BLUE))
P.append(text(lx + 22, ly + 506, "颜色：蓝 / 深灰 = 正，浅灰 = 负，白 = 0。ReLU 单元只有非负输出。", 12.5, fill=MUTED))

# right: toy experiment
rx, ry, rw = 1080, 178, 460
P.append(rect(rx, ry, rw, 520, PANEL, LINE, 1.2, 12))
P.append(text(rx + 22, ry + 34, "玩具实验：拟合 y = x₀ · x₁", 16, weight=700))
P.append(text(rx + 22, ry + 60, ["配套代码第 3 节；参数都是 30 个", "（ReLU 隐层 10，门控隐层 6），SGD 训练"], 13, fill=MUTED, lh=1.5))
bars = [("ReLU", 0.0727, "#94A3B8"), ("Bilinear", 0.0000, BLUE), ("SwiGLU", 0.0002, BLUE)]
bx, by0 = rx + 120, ry + 130
for i, (n, m, col) in enumerate(bars):
    y = by0 + i * 70
    P.append(text(rx + 22, y + 28, n, 15, weight=700, fill=INK if i == 0 else BLUE))
    wbar = max(3, 260 * m / 0.08)
    P.append(rect(bx, y + 8, wbar, 30, col, col, 1, 4))
    P.append(text(bx + wbar + 10, y + 30, f"{m:.4f}", 15, weight=700, fill=INK if i == 0 else BLUE))
P.append(text(rx + 22, ry + 360, "测试 MSE（3 个种子中位数）", 13, fill=MUTED))
P.append(text(rx + 22, ry + 400, ["Bilinear 用一个单元就能精确写出", "x₀x₁ = ¼[(x₀+x₁)² − (x₀−x₁)²]；", "ReLU 只能用很多折线去拼。"], 14, lh=1.55))
P.append(text(rx + 22, ry + 494, "这是示意，不是论文实验", 13, weight=700, fill=MUTED))

# bottom
by = 718
P.append(rect(60, by, W - 120, 120, BLUE_LL, BLUE, 1.2, 12))
P.append(text(84, by + 34, "两个直观的角度（论文没有给出，这里只作理解辅助）", 15.5, weight=700, fill=BLUE))
P.append(text(84, by + 66, ["· 乘法交互：每个隐单元是两个投影的乘积，FFN 能直接表示“特征 A 且特征 B”这类组合，而不必靠很多 ReLU 单元拼出来。",
                            "· 输入相关的放行：门路的值随输入变化，接近 0 时这一维被关掉，相当于对每个 token 动态选择用哪些隐单元。"], 14, lh=1.65))
P.append(footer(2))
render("02-gating-mechanism", "".join(P))
