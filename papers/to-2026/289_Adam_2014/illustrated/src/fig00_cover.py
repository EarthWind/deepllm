"""00 · 封面：一句话贡献 + “梯度 → 两条滑动平均 → 校正 → 归一化步长”的视觉锚点 + 关键数字"""
from lib import *

P = []
P.append(text(60, 92, "论文方法图解 · 共 8 张", 17, fill=MUTED, weight=700))
P.append(text(60, 150, "Adam", 48, weight=800))
P.append(tag(222, 116, "自适应矩估计优化器", fill=ORANGE, size=16, h=30, pad=12))
P.append(text(60, 204, "给每个参数各配一个步长：用梯度的一阶矩定方向，二阶矩定尺度", 23, weight=600))
P.append(text(60, 238, "Diederik P. Kingma、Jimmy Lei Ba · Adam: A Method for Stochastic Optimization", 13.5, fill=MUTED))
P.append(text(60, 258, "arXiv:1412.6980（首次公开 2014-12-22；本图解依据 v9，2017-01-30）· ICLR 2015", 13.5, fill=MUTED))

P.append(rect(60, 282, 660, 222, PANEL, LINE, 1.4, 12))
P.append(text(84, 316, "一句话", 15, weight=700))
P.append(text(84, 352, ["SGD 对所有参数用同一个学习率，梯度大小差几个数量级时很难调。",
                        "Adam 对梯度 g 维护两条指数滑动平均：**m**（均值）和 **v**（g² 的均值），",
                        "先做**偏差校正**消掉“从 0 起步”的偏置，再按 **m̂ / √v̂** 更新。",
                        "每步大小约等于 α，与梯度尺度无关；噪声大时自动走小步。",
                        "默认 **α=0.001，β₁=0.9，β₂=0.999，ε=10⁻⁸**，多数问题几乎不用调。"], 16.5, lh=1.6))

P.append(text(60, 536, "目录", 15, weight=700, fill=MUTED))
toc = ["01 方法总览：算法 1 的七行", "02 偏差校正：为什么除以 1−βᵗ",
       "03 更新规则：信赖域、尺度不变、SNR", "04 优化器家谱：从 SGD 到 AdaMax",
       "05 收敛分析与 AdaMax", "06 实验：逻辑回归、MLP、CNN、VAE",
       "07 论文之后：AMSGrad、AdamW、大模型"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 340, 564 + row * 26, t, 14.5))

# ---------------- right: visual ----------------
rx, ry, rw, rh = 770, 60, 770, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "同一个梯度流，分两路估计，再合成一步", 18, weight=700))
P.append(text(rx + 24, ry + 64, "示意图。蓝 = 梯度与一阶矩 m；橙 = 本文关键部件；所有运算逐元素", 13.5, fill=MUTED))

gx, gy = rx + 40, ry + 250
P.append(box(gx, gy, 120, 74, "g_{t}", 26, fill=BLUE_LL, stroke=BLUE, color=BLUE, sub="随机梯度", sub_size=13))
# two branches
P.append(box(rx + 230, ry + 130, 190, 80, "m_{t}", 24, fill=BLUE_L, stroke=BLUE, color=BLUE, sub="β₁=0.9 平均 g：方向", sub_size=13))
P.append(box(rx + 230, ry + 370, 190, 80, "v_{t}", 24, fill=PANEL2, stroke=INK, color=INK, sub="β₂=0.999 平均 g²：尺度", sub_size=13))
P.append(poly_arrow([(gx + 120, gy + 30), (rx + 195, gy + 30), (rx + 195, ry + 170), (rx + 226, ry + 170)], BLUE, 2))
P.append(poly_arrow([(gx + 120, gy + 44), (rx + 195, gy + 44), (rx + 195, ry + 410), (rx + 226, ry + 410)], INK, 2))
# bias correction
P.append(box(rx + 460, ry + 130, 120, 80, "m̂", 26, fill=ORANGE_LL, stroke=ORANGE, color=ORANGE, sub="÷ (1−β₁ᵗ)", sub_size=13))
P.append(box(rx + 460, ry + 370, 120, 80, "v̂", 26, fill=ORANGE_LL, stroke=ORANGE, color=ORANGE, sub="÷ (1−β₂ᵗ)", sub_size=13))
P.append(arrow(rx + 420, ry + 170, rx + 456, ry + 170, ORANGE, 2))
P.append(arrow(rx + 420, ry + 410, rx + 456, ry + 410, ORANGE, 2))
P.append(text(rx + 460, ry + 112, "偏差校正", 13.5, fill=ORANGE, weight=700))
# step
sx, sy = rx + 610, ry + 236
P.append(rect(sx, sy, 136, 108, ORANGE, ORANGE, 1, 12))
P.append(ctext(sx + 68, sy + 38, "m̂ / √v̂", 22, fill="#FFFFFF", weight=800, family=MATH))
P.append(ctext(sx + 68, sy + 76, ["|Δ| ≈ α", "与梯度尺度无关"], 13, fill="#FFFFFF", weight=700))
P.append(poly_arrow([(rx + 580, ry + 170), (sx + 68, ry + 170), (sx + 68, sy - 4)], ORANGE, 2))
P.append(poly_arrow([(rx + 580, ry + 410), (sx + 68, ry + 410), (sx + 68, sy + 112)], ORANGE, 2))
P.append(text(rx + 40, ry + 492, "θ ← θ − α · m̂ / (√v̂ + ε)", 16, weight=700, family=MATH))
P.append(text(rx + 330, ry + 492, "两个额外向量，O(n) 计算", 13, fill=MUTED))

P.append(rect(rx + 24, ry + 528, rw - 48, 70, ORANGE_LL, ORANGE, 1.4, 10))
P.append(text(rx + 44, ry + 556, "Adam = 动量（m）+ RMSProp 式缩放（v）+ 偏差校正", 15.5, weight=600))
P.append(text(rx + 44, ry + 582, "作者的定位：结合 AdaGrad 擅长稀疏梯度、RMSProp 擅长非平稳目标的优点（§1）", 14, fill=MUTED))

# ---------------- bottom stat cards ----------------
cy = 716
stats = [("7 行", "算法 1 的循环体", "只用一阶梯度，额外状态 2 × 参数量", ORANGE),
         ("3.16×α", "不校正时第一步的大小", "(1−β₁)/√(1−β₂)，β₂=0.999（自己算）", ORANGE),
         ("O(√T)", "在线凸优化的 regret 界", "§4 定理 4.1（证明后被指出有误）", BLUE),
         ("2025", "ICLR 时间检验奖", "ICLR 2025 Test of Time Award 得主", INK)]
cw = (W - 120 - 3 * 20) / 4
for i, (big, lab, sub, col) in enumerate(stats):
    x = 60 + i * (cw + 20)
    P.append(rect(x, cy, cw, 124, "#FFFFFF", LINE, 1.2, 12))
    P.append(text(x + 22, cy + 52, big, 30, weight=800, fill=col))
    P.append(text(x + 22, cy + 84, lab, 15, weight=600))
    P.append(text(x + 22, cy + 110, sub, 13, fill=MUTED))

P.append(text(60, H - 22, SOURCE, 13, fill=FAINT))
P.append(text(W - 60, H - 22, f"00 / {TOTAL_PAGES:02d}", 15, fill=MUTED, weight=600, anchor="end"))
render("00-cover", "".join(P))
