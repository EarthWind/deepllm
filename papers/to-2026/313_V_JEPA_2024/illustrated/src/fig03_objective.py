"""03 · 训练目标：平凡解与 stop-grad/EMA、L1 下最优预测器是中位数（§3.1）、调度器多算 25%（附录 C）、论文与代码差别"""
import math
import random
from lib import *

P = []
P.append(header("训练目标：L1 + EMA + stop-grad，没有正则项",
                "左：为什么朴素目标会坍缩、§3.1 借自 BYOL 的理论动机；右：调度器按 112,500 步设计却只训 90,000 步，以及论文没写的实现细节",
                3, "03 · 目标与防坍缩"))
TOP = 176
LW = 720

# ---------------- A: naive vs modified ----------------
P.append(rect(60, TOP, LW, 230, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, TOP + 32, "① 朴素目标有平凡解（§3.1）", 17, weight=800))
P.append(rect(80, TOP + 50, LW - 40, 58, PANEL, LINE, 1, 8))
P.append(text(100, TOP + 85, "min ‖P_{φ}(E_{θ}(x), Δ_{y}) − E_{θ}(y)‖_{1}", 17, family=MATH, weight=700, fill=MUTED))
P.append(text(LW + 40, TOP + 85, "编码器输出常数 → 损失 = 0", 13.5, fill=ORANGE, weight=700, anchor="end"))
P.append(rect(80, TOP + 122, LW - 40, 58, BLUE_LL, BLUE, 1.4, 8))
P.append(text(100, TOP + 157, "min ‖P_{φ}(E_{θ}(x), Δ_{y}) − sg(Ē(y))‖_{1}", 17, weight=700, fill=INK))
P.append(text(LW + 40, TOP + 157, "实际使用（式 1）", 13.5, fill=BLUE, weight=700, anchor="end"))
P.append(text(80, TOP + 210, "sg = 停止梯度；Ē = E_{θ} 的 EMA（论文记作 E_{θ} 加横线）；L2 换成 L1：“more stable”", 13, fill=MUTED))

# ---------------- B: median argument ----------------
by = TOP + 246
P.append(rect(60, by, LW, 428, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, by + 32, "② 理论动机：L1 下最优预测器是条件中位数（§3.1）", 17, weight=800))
P.append(text(80, by + 64, "P^{⋆}(E_{θ}(x)) = median(Y | E_{θ}(x))", 16, family=MATH, weight=700, fill=BLUE))
P.append(text(80, by + 94, "∇_{θ} E‖P^{⋆}(E_{θ}(x)) − Y‖_{1} = ∇_{θ} MAD(Y | E_{θ}(x))", 16, family=MATH, weight=700, fill=BLUE))
P.append(text(80, by + 124, wrap("预测器最优时，编码器的梯度在减小“给定 x 的表示后，y 还剩多少不确定性”；要减小它，编码器就得多编码信息。常数表示让不确定性最大，所以不是最优解。", LW - 40, 13.5),
              13.5, fill=INK))
# dot plot
rng = random.Random(2)
ys = [rng.gauss(-1, 0.2) for _ in range(70)] + [rng.gauss(2, 0.2) for _ in range(30)]
ax0, ax1, ay = 110, LW + 10, by + 290
lo, hi = -2.0, 3.0
X = lambda v: ax0 + (v - lo) / (hi - lo) * (ax1 - ax0)
P.append(line(ax0, ay, ax1, ay, INK, 1.2))
for t in range(-2, 4):
    P.append(line(X(t), ay, X(t), ay + 6, INK, 1))
    P.append(ctext(X(t), ay + 20, f"{t:+d}" if t else "0", 12, fill=MUTED))
cnt = {}
for v in sorted(ys):
    b = round(v / 0.08)
    cnt[b] = cnt.get(b, 0) + 1
    P.append(circle(X(v), ay - 6 - (cnt[b] - 1) * 6.5, 3.2, mix(ORANGE_L, ORANGE, 0.6), "none", 0))
for val, lab, col, yoff in [(-0.97, "L1 最优 −0.97（中位数）", BLUE, -132), (-0.15, "L2 最优 −0.15（均值）", FAINT, -78)]:
    P.append(line(X(val), ay + 2, X(val), ay + yoff + 6, col, 2.2, dash="5 4" if col == FAINT else None))
    P.append(text(X(val) + 8, ay + yoff + 14, lab, 13.5, fill=col if col == BLUE else MUTED, weight=700))
P.append(text(80, by + 344, "示意（本文代码第 4 部分）：70% 的目标在 −1 附近，30% 在 +2 附近", 12.5, fill=MUTED))
P.append(text(80, by + 370, wrap("L1 的预测落在多数那一团上；L2 落在两团中间、哪一团都不像。论文的假设：EMA 让目标变得慢，预测器“跑得比编码器快”，能一直接近最优。原文用的词是 hypothesis，不是证明。", LW - 40, 13),
              13, fill=INK))

# ---------------- C: schedules ----------------
RX = 60 + LW + 20
RW = W - 60 - RX
P.append(rect(RX, TOP, RW, 380, "#FFFFFF", LINE, 1.2, 12))
P.append(text(RX + 20, TOP + 32, "③ 调度器多算 25%（附录 C）", 17, weight=800))
P.append(text(RX + 20, TOP + 54, "学习率、权重衰减、EMA 都按 112,500 步计算，只训 90,000 步（按官方调度器代码计算）", 12.5, fill=MUTED))


def lr_at(s):
    if s < 12000:
        return 2e-4 + s / 12000 * (6.25e-4 - 2e-4)
    p = (s - 12000) / (112500 - 12000)
    return max(1e-6, 1e-6 + (6.25e-4 - 1e-6) * 0.5 * (1 + math.cos(math.pi * p)))


def wd_at(s):
    return min(0.4, 0.4 + (0.04 - 0.4) * 0.5 * (1 + math.cos(math.pi * s / 112500)))


def ema_at(s):
    return 0.998 + s * 0.002 / 112500


gx0, gx1 = RX + 60, RX + RW - 30
series = [("学习率", lr_at, 0, 6.5e-4, BLUE, "7.5e-5（名义终点 1e-6）"),
          ("权重衰减", wd_at, 0, 0.42, INK, "0.366（名义终点 0.4）"),
          ("EMA 动量", ema_at, 0.998, 1.0, ORANGE, "0.9996（名义终点 1.0）")]
gh = 76
for i, (name, fn, vmin, vmax, col, end) in enumerate(series):
    gy0 = TOP + 82 + i * (gh + 26)
    P.append(text(RX + 20, gy0 + 14, name, 13, fill=col, weight=700))
    pts = []
    for k in range(0, 112501, 1500):
        xx = gx0 + k / 112500 * (gx1 - gx0)
        yy = gy0 + gh - (fn(k) - vmin) / (vmax - vmin) * (gh - 10)
        pts.append((xx, yy))
    cut = gx0 + 90000 / 112500 * (gx1 - gx0)
    solid = " ".join(f"{'M' if j == 0 else 'L'}{x:.1f},{y:.1f}" for j, (x, y) in enumerate(pts) if x <= cut + 0.1)
    dash = " ".join(f"{'M' if j == 0 else 'L'}{x:.1f},{y:.1f}" for j, (x, y) in enumerate([p for p in pts if p[0] >= cut - 0.1]))
    P.append(path(solid, col, 2.4))
    P.append(path(dash, col, 1.6, dash="5 4", opacity=0.5))
    P.append(line(gx0, gy0 + gh, gx1, gy0 + gh, LINE, 1))
    yv = gy0 + gh - (fn(90000) - vmin) / (vmax - vmin) * (gh - 10)
    P.append(circle(cut, yv, 4.5, col, col, 1))
    P.append(text(cut - 8, yv + 22 if i == 0 else yv - 10, end, 12, fill=col, weight=700, anchor="end"))
cut = gx0 + 90000 / 112500 * (gx1 - gx0)
P.append(line(cut, TOP + 76, cut, TOP + 352, INK, 1.2, dash="3 3"))
P.append(ctext(cut, TOP + 366, "90K：训练停止", 12, fill=INK, weight=700))
P.append(ctext(gx1, TOP + 366, "112.5K", 12, fill=MUTED))
P.append(ctext(gx0, TOP + 366, "0", 12, fill=MUTED))

# ---------------- D: paper vs code ----------------
dy = TOP + 396
P.append(rect(RX, dy, RW, 278, PANEL, LINE, 1.2, 12))
P.append(text(RX + 20, dy + 32, "④ 论文没写、但官方代码里有的", 17, weight=800))
rows = [("目标归一化", "y-encoder 输出先做 F.layer_norm 再挖块（train.py:426）"),
        ("损失", "mean(|z − h|^{loss_exp}) / loss_exp，配置 loss_exp = 1，即 L1"),
        ("正则项", "代码里有预测方差正则 reg_fn，但 reg_coeff = 0，等于关掉"),
        ("权重衰减", "附录写“线性增加”，代码是余弦曲线 CosineWDSchedule"),
        ("mask token", "附录写“共享向量”，代码里 short / long 各一个（num_mask_tokens = 2）"),
        ("批大小", "16 节点 × 8 卡 × 每卡 24 = 3072；300 epoch × 300 步 = 90,000 步")]
yy = dy + 62
for a, b in rows:
    P.append(chip(RX + 20, yy - 4, 100, 28, a, "#FFFFFF", LINE, INK, 12.5, 700))
    P.append(text(RX + 134, yy + 15, b, 13))
    yy += 35
P.append(footer(3))
render("03-objective-collapse", "".join(P))
