"""06 · warm-up 在防什么：更新幅度 ≈ 学习率 × 梯度（§3.4 的假设）。
左图学习率曲线按式 (1) + inverse sqrt 计算（lr_max = 5e-4，T_warmup = 4000）；Pre-LN 的 IWSLT 调度为常数 5e-4，
其衰减点在第 8 个 epoch，原文未给出对应步数，故图中只画前 16000 步的常数段。"""
import math
from lib import *

P = []
P.append(header("warm-up 在防什么：初始化时梯度太大，学习率就不能一上来就大",
                "左：两种调度按原文设置计算；右：原文 §3.4 的解释链。灰 = Post-LN；蓝 = Pre-LN；橙 = 关键机制",
                6, "机制 · §3.2–3.4"))

# ---------------- left: schedules ----------------
P.append(rect(60, 176, 720, 560, "#FFFFFF", LINE, 1.3, 12))
P.append(text(82, 210, "学习率调度（IWSLT，lr_{max} = 5e-4）", 17, weight=700))
ax, ay, aw, ah = 150, 260, 580, 360
P.append(line(ax, ay + ah, ax + aw, ay + ah, INK, 1.3))
P.append(line(ax, ay, ax, ay + ah, INK, 1.3))
T = 16000


def X(t):
    return ax + aw * t / T


def Y(v):
    return ay + ah * (1 - v / 6e-4)


for v in (0, 1e-4, 2e-4, 3e-4, 4e-4, 5e-4, 6e-4):
    P.append(line(ax, Y(v), ax + aw, Y(v), LINE, 0.8))
    P.append(text(ax - 10, Y(v) + 4, "0" if v == 0 else f"{v * 1e4:.0f}e-4", 12.5, fill=MUTED, anchor="end"))
for t in (0, 4000, 8000, 12000, 16000):
    P.append(text(X(t), ay + ah + 22, f"{t}", 12.5, fill=MUTED, anchor="middle"))
P.append(text(ax + aw / 2, ay + ah + 46, "训练步数", 13, fill=MUTED, anchor="middle"))
P.append(rect(X(0), ay, X(4000) - X(0), ah, ORANGE_LL, "none", 0, 0, opacity=0.8))
P.append(text(X(2000), ay + 26, "warm-up 区", 14, weight=700, fill=ORANGE, anchor="middle"))


def post(t):
    return 5e-4 * t / 4000 if t <= 4000 else 5e-4 * math.sqrt(4000 / t)


d = " ".join(f"{'M' if i == 0 else 'L'}{X(t):.1f},{Y(post(t)):.1f}" for i, t in enumerate(range(1, T + 1, 100)))
P.append(path(d, MUTED, 3))
P.append(path(f"M{X(0)},{Y(5e-4)} L{X(T)},{Y(5e-4)}", BLUE, 3))
P.append(text(X(9000), Y(5e-4) - 12, "Pre-LN：第 1 步就是 5e-4", 14.5, weight=700, fill=BLUE))
P.append(text(X(5200), Y(1.6e-4), "Post-LN：线性升温 4000 步，再按 1/√t 衰减", 14.5, weight=700, fill=MUTED))
P.append(rect(82, 668, 676, 50, PANEL2, "none", 0, 8))
P.append(text(100, 699, "式 (1)：lr(t) = t / T_{warmup} · lr_{max}；Pre-LN 在第 8 个 epoch 才乘 0.1（步数原文未给）", 13.5))

# ---------------- right: explanation chain ----------------
rx, rw = 820, 720
chain = [
    ("初始化时", "Post-LN 输出层附近的梯度大：最后一层 O(d√ln d)，且与层数无关", INK, PANEL),
    ("如果直接用大学习率", "更新幅度 ≈ 学习率 × 梯度，一开始就过大 → 训练不稳定、发散", ORANGE, ORANGE_LL),
    ("warm-up 的作用", "先用小步长走一段；Adam warm-up 结束后，各层梯度已经变得很小", INK, PANEL),
    ("Pre-LN", "梯度被 Final LN 额外除以 √L，各层也较均匀 → 第 1 步就能用 lr_{max}", BLUE, BLUE_LL),
]
y = 176
for i, (k, v, col, fill) in enumerate(chain):
    P.append(rect(rx, y, rw, 92, fill, col if col != INK else LINE, 1.4, 10))
    P.append(step_badge(rx + 32, y + 46, i + 1, col if col != INK else MUTED, 14))
    P.append(text(rx + 62, y + 38, k, 16.5, weight=700, fill=col))
    P.append(text(rx + 62, y + 68, v, 14.5))
    if i < 3:
        P.append(arrow(rx + 32, y + 94, rx + 32, y + 114, INK, 1.6))
    y += 116

P.append(rect(rx, 652, rw, 84, "#FFFFFF", LINE, 1.2, 10))
P.append(text(rx + 22, 682, ["两个旁证：① 固定 1e-4 小学习率也能训 Post-LN，只是慢（附录 H）；",
                             "② SGD 同样需要 warm-up，所以原因不只是 Adam 的方差（§3.2）"], 14.5, lh=1.6))

P.append(rect(60, 760, 1480, 80, ORANGE_LL, ORANGE, 1.3, 10))
P.append(text(84, 794, "边界：这是原文的**假设**（“we hypothesize”），证据是初始化时的梯度尺度和上面两个旁证；", 15, fill=INK))
P.append(text(84, 822, "理论没有刻画训练过程中的动态，后续 Admin 等工作对 Post-LN 难训给出了其他解释。", 15, fill=INK))

P.append(footer(6))
render("06-warmup-mechanism", "".join(P))
