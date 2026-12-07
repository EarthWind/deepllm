"""04 · 理论与实测（§3.4、图 3）+ 本仓库玩具代码的复现结果。
左栏为原文描述（原文只给出 Post-LN 约 1.6 这一个数值）；右栏折线为 code/pre_ln_minimal.py 的实际输出。"""
import math
from lib import *

P = []
P.append(header("实测与理论一致：Post-LN 最后一层梯度不随深度变，Pre-LN 随深度变小",
                "左：原文 §3.4 在真实 IWSLT 模型上的测量（10 个随机种子）；右：本仓库零依赖代码在论文简化设定下的复现",
                4, "验证 · §3.4"))

# ---------------- left: paper findings ----------------
lx, lw = 60, 640
items = [
    ("集中性假设", "初始化后各 batch 的隐状态范数满足", "(0.1, 0.125)-bounded，定理 1 的前提成立", INK),
    ("定理 1 · 图 3(c)(d)", "6-6 到 14-14 层：Post-LN 最后一层 W^{2} 的梯度", "**始终约 1.6**；Pre-LN 随层数增加而下降", ORANGE),
    ("推广理论 · 图 3(a)(b)", "6-6 模型：Post-LN 各层 FFN 的期望梯度", "随层号增大而增大；Pre-LN 各层几乎相同", INK),
    ("warm-up 之后", "Post-LN 经过 Adam warm-up 后，各层梯度", "都变得很小，可以承受大学习率", BLUE),
    ("固定小学习率（附录 H）", "Post-LN 用 1e-4、不做 warm-up 也能训练：", "27 个 epoch 验证 loss 约 4.3，收敛明显更慢", INK),
]
y = 180
for k, a, b, col in items:
    P.append(rect(lx, y, lw, 104, PANEL if col == INK else (ORANGE_LL if col == ORANGE else BLUE_LL),
                  LINE if col == INK else col, 1.2, 10))
    P.append(text(lx + 20, y + 32, k, 16, weight=700, fill=col))
    P.append(text(lx + 20, y + 62, [a, b], 14.5, lh=1.55))
    y += 118

# ---------------- right: toy reproduction ----------------
rx, rw = 740, 800
P.append(rect(rx, 180, rw, 560, "#FFFFFF", LINE, 1.3, 12))
P.append(text(rx + 22, 214, "复现：最后一层 ‖∂L/∂W^{2,L}‖_{F} 随层数 L（d = 48，3 个初始化 × 24 个样本）", 16, weight=700))
Ls = [2, 4, 6, 8, 12]
post = [3.480, 3.550, 3.564, 3.519, 3.489]
pre = [2.135, 1.719, 1.378, 1.262, 1.049]
ax, ay, aw, ah = rx + 80, 270, rw - 160, 360


def X(L):
    return ax + aw * (L - 1) / 12


def Y(v):
    return ay + ah * (1 - v / 4.5)


P.append(line(ax, ay + ah, ax + aw, ay + ah, INK, 1.3))
P.append(line(ax, ay, ax, ay + ah, INK, 1.3))
for v in (0, 1, 2, 3, 4):
    P.append(line(ax, Y(v), ax + aw, Y(v), LINE, 0.8))
    P.append(text(ax - 10, Y(v) + 4, str(v), 12.5, fill=MUTED, anchor="end"))
for L in Ls:
    P.append(text(X(L), ay + ah + 22, str(L), 12.5, fill=MUTED, anchor="middle"))
P.append(text(ax + aw / 2, ay + ah + 46, "层数 L", 13, fill=MUTED, anchor="middle"))
# 1/sqrt(L) reference through L = 6 point
c = pre[2] * math.sqrt(6)
d = " ".join(f"{'M' if i == 0 else 'L'}{X(L):.1f},{Y(c / math.sqrt(L)):.1f}"
             for i, L in enumerate([1.6 + k * 0.1 for k in range(109)]))
P.append(path(d, BLUE, 1.6, dash="6 6", opacity=0.7))
for series, col in ((post, INK), (pre, BLUE)):
    d = " ".join(f"{'M' if i == 0 else 'L'}{X(L):.1f},{Y(v):.1f}" for i, (L, v) in enumerate(zip(Ls, series)))
    P.append(path(d, col, 2.8))
    for L, v in zip(Ls, series):
        P.append(circle(X(L), Y(v), 6, "#FFFFFF", col, 2.4))
        P.append(text(X(L), Y(v) + (-14 if col == INK else 26), f"{v:.2f}", 12.5, fill=col, anchor="middle",
                      weight=600))
P.append(text(X(12.3), Y(3.55) + 5, "Post-LN", 15, weight=700))
P.append(text(X(12.3), Y(1.05) + 5, "Pre-LN", 15, weight=700, fill=BLUE))
P.append(text(X(5.6), Y(2.25), "虚线：∝ 1/√L", 13.5, fill=BLUE))

P.append(rect(rx + 22, 676, rw - 44, 48, PANEL2, "none", 0, 8))
P.append(text(rx + 40, 706, "Pre-LN × √L ≈ 3.0–3.6，基本恒定；同一脚本也复现了引理 2（Post-LN ≈ 1.5d，Pre-LN 每层约 +1.5d）", 13.5,
              fill=INK))

P.append(rect(rx, 758, rw, 82, ORANGE_LL, ORANGE, 1.3, 10))
P.append(text(rx + 20, 788, ["**没复现的部分**：图 3(a)(b) 的逐层趋势。单位置、随机标签的玩具模型里，残差与 FFN 的",
                             "Jacobian 抵消了附录 F 的 (2/3)^{(L−l)/2} 因子——这部分原文也只称为初步分析。"], 14, lh=1.6))

P.append(footer(4))
render("04-gradient-measurement", "".join(P))
