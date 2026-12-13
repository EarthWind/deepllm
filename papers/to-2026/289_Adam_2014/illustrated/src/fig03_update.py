"""03 · 更新规则：步长上界（信赖域）、尺度不变、SNR 与自动退火（§2.1）"""
from lib import *

P = []
P.append(header("更新规则：每步 Δ = α · m̂ / √v̂，大小由 α 决定，不由梯度大小决定",
                "橙 = Adam 的有效步长；蓝 = 梯度统计量；灰 = 对比（SGD、理论上界）。ε 取 0 讨论（§2.1）；数值自己算",
                3, "更新规则 · §2.1"))

ty = 172
cw = (W - 120 - 40) / 3
th = 470

# ---------- col 1: bounds ----------
x = 60
P.append(rect(x, ty, cw, th, "#FFFFFF", LINE, 1.2, 12))
P.append(step_badge(x + 34, ty + 32, 1, ORANGE))
P.append(text(x + 58, ty + 38, "步长有上界：一个“信赖域”", 17, weight=800))
P.append(text(x + 24, ty + 82, "|Δ_{t}| ≤ α · (1 − β₁) / √(1 − β₂)", 18, family=MATH, fill=ORANGE, weight=700))
P.append(text(x + 24, ty + 106, "当 (1−β₁) > √(1−β₂)：只在最极端的稀疏情形出现", 13, fill=MUTED))
P.append(text(x + 24, ty + 140, "|Δ_{t}| ≤ α", 18, family=MATH, fill=ORANGE, weight=700))
P.append(text(x + 24, ty + 164, "其余情形；常见情形 |m̂/√v̂| ≈ 1，因为 |E[g]|/√E[g²] ≤ 1", 13, fill=MUTED))
# bars
rows = [("稠密噪声梯度，最大步", 1.006, BLUE),
        ("999 个零后来一个梯度（β₂=0.999）", 2.515, ORANGE),
        ("理论上界（β₂=0.999）", 3.162, FAINT),
        ("同上，β₂=0.99：恰为上界", 1.000, ORANGE)]
bx0, bw = x + 24, cw - 110
sc = bw / 3.4
for k, (lab, v, col) in enumerate(rows):
    yy = ty + 200 + k * 50
    P.append(text(bx0, yy, lab, 13.5))
    P.append(rect(bx0, yy + 8, v * sc, 18, col, "none", 0, 3))
    P.append(text(bx0 + v * sc + 8, yy + 23, f"{v:.3f}α", 13, weight=800, fill=col if col != FAINT else MUTED))
for k in range(4):
    P.append(line(bx0 + sc, ty + 204 + k * 50, bx0 + sc, ty + 230 + k * 50, MUTED, 1.4, dash="3 3"))
P.append(text(bx0 + sc - 4, ty + 410, "虚线 = α", 12, fill=MUTED, anchor="middle"))
P.append(text(x + 24, ty + 440, ["α 设定了“当前梯度估计还可信”的范围，所以往往能", "事先估出 α 的量级（例如已知最优点大概在哪个区域）"], 13, lh=1.5, fill=MUTED))

# ---------- col 2: scale invariance ----------
x = 60 + cw + 20
P.append(rect(x, ty, cw, th, "#FFFFFF", LINE, 1.2, 12))
P.append(step_badge(x + 34, ty + 32, 2, BLUE))
P.append(text(x + 58, ty + 38, "对梯度缩放不变", 17, weight=800))
P.append(text(x + 24, ty + 84, "g → c·g　⇒　m̂ → c·m̂，v̂ → c²·v̂", 17, family=MATH, fill=BLUE))
P.append(text(x + 24, ty + 122, "(c·m̂) / √(c²·v̂) = m̂ / √v̂", 19, family=MATH, fill=ORANGE, weight=700))
P.append(text(x + 24, ty + 160, "同一条梯度序列乘以 c，跑 Adam 后的 θ（自己算）：", 13.5, weight=600))
cases = [("c = 10⁻³", "−0.025571", ORANGE), ("c = 1", "−0.025571", ORANGE), ("c = 10³", "−0.025571", ORANGE),
         ("c = 10⁻⁹", "−0.001820", FAINT)]
for k, (a, b, col) in enumerate(cases):
    yy = ty + 196 + k * 40
    P.append(chip(x + 24, yy - 20, 110, 30, a, size=14, fill=PANEL if col == FAINT else ORANGE_LL,
                  stroke=LINE if col == FAINT else ORANGE, color=INK))
    P.append(text(x + 150, yy, "θ = " + b, 16, family=MATH, weight=700, fill=col if col != FAINT else MUTED))
P.append(text(x + 150, ty + 350, "↑ c = 10⁻⁹ 时梯度已接近 ε，ε 开始主导，不变性失效", 13, fill=MUTED))
P.append(rect(x + 20, ty + 370, cw - 40, 86, PANEL, LINE, 1.1, 8))
P.append(text(x + 38, ty + 396, ["对比 SGD：Δ = −η·g，梯度放大 1000 倍，步子也放大", "1000 倍，学习率得跟着重调。Adam 每个坐标自动归一化，",
                                 "论文称之为“对梯度的对角缩放不变”（摘要）"], 13.5, lh=1.5))

# ---------- col 3: SNR ----------
x = 60 + 2 * (cw + 20)
P.append(rect(x, ty, cw, th, ORANGE_LL, ORANGE, 1.4, 12))
P.append(step_badge(x + 34, ty + 32, 3, ORANGE))
P.append(text(x + 58, ty + 38, "信噪比小 → 步子小：自动退火", 17, weight=800, fill=ORANGE))
P.append(text(x + 24, ty + 82, "论文把 m̂ / √v̂ 称为信噪比 SNR（“略微滥用术语”）", 13.5))
P.append(text(x + 24, ty + 108, "梯度 ~ N(μ, 1)，2000 步平均 |Δ|/α（自己算）：", 13.5, weight=600))
snr = [(1.0, 0.722), (0.3, 0.313), (0.1, 0.205), (0.0, 0.189)]
bx0, bw = x + 110, cw - 200
for k, (mu, v) in enumerate(snr):
    yy = ty + 140 + k * 46
    P.append(text(x + 24, yy + 20, f"μ = {mu:.1f}", 15, family=MATH, weight=600))
    P.append(rect(bx0, yy + 4, v / 0.8 * bw, 24, mix(ORANGE, "#FFFFFF", 0.15 + 0.6 * (1 - v)), "none", 0, 4))
    P.append(text(bx0 + v / 0.8 * bw + 8, yy + 22, f"{v:.3f}α", 14, weight=800, fill=ORANGE))
P.append(text(x + 24, ty + 344, ["方向越不确定（m̂ 相对 √v̂ 越小），步子越小。",
                                 "接近最优点时 SNR 通常趋于 0，步子自动变小，",
                                 "相当于一种不用手调的学习率退火（§2.1）。"], 14, lh=1.6))
P.append(text(x + 24, ty + 448, "μ=0 时仍有 0.19α：β₁=0.9 的 m 只平均约 10 步，噪声没平均干净", 12.5, fill=MUTED))

# ---------- bottom ----------
by = ty + th + 20
bh = H - 60 - by
P.append(rect(60, by, W - 120, bh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(84, by + 36, "合起来看：Adam 的每一步“走多远”由 α 定，“往哪走、走得多坚决”由 m̂ 与 √v̂ 的比值定", 17, weight=800))
pairs = [("方向", "m̂：近期梯度的平均，平滑掉 minibatch 噪声（动量）", BLUE),
         ("尺度", "√v̂：近期梯度的均方根，每个坐标各自归一化（RMSProp）", INK),
         ("幅度", "α：约束每步的最大移动，与梯度量纲无关", ORANGE)]
iw = (W - 168 - 2 * 16) / 3
for k, (a, b, col) in enumerate(pairs):
    xx = 84 + k * (iw + 16)
    P.append(tag(xx, by + 62, a, fill=col, size=14))
    P.append(text(xx, by + 116, b, 13.5))
P.append(text(84, by + bh - 20, "注意：这些上界都是对单个坐标说的；n 维参数向量整体的 L2 步长最多约 α·√n（自己算）", 13, fill=MUTED))

P.append(footer(3))
render("03-update-rule", "".join(P))
