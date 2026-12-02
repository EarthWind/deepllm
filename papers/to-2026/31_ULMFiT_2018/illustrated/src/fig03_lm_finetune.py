"""03 · 目标任务 LM 微调：判别式微调（逐层学习率）+ 倾斜三角学习率 STLR"""
from lib import *

P = []
P.append(header("LM 微调：不同层不同学习率，学习率先快升、后慢降",
                "阶段 ② 用目标任务文本继续训练语言模型；两项新技巧在阶段 ③ 也继续使用（§3.2，Eq. 1–3，Figure 2，Table 6）",
                3, "阶段 ② 目标任务 LM 微调"))

ly, lh_ = 178, 470
# ---------------- left: discriminative fine-tuning ----------------
lx, lw = 60, 470
P.append(rect(lx, ly, lw, lh_, BLUE_LL, BLUE, 1.5, 14))
P.append(text(lx + 24, ly + 38, "判别式微调（Discriminative FT）", 19, weight=700, fill=BLUE))
P.append(text(lx + 24, ly + 64, "越靠底层越通用，改得越少；越靠顶层越专用，改得越多", 14, fill=MUTED))
P.append(rect(lx + 24, ly + 82, lw - 48, 92, "#FFFFFF", LINE, 1.2, 10))
P.append(text(lx + 44, ly + 112, "普通 SGD：θ_{t} = θ_{t−1} − η · ∇_{θ}J(θ)", 16, family=MATH))
P.append(text(lx + 44, ly + 146, "Discr：θˡ_{t} = θˡ_{t−1} − ηˡ · ∇_{θˡ}J(θ)", 16, family=MATH))
# bars
layers = [("Layer 3", 1.0), ("Layer 2", 1 / 2.6), ("Layer 1", 1 / 2.6 ** 2), ("Embedding", 1 / 2.6 ** 3)]
bx0, bmax = lx + 140, 250
for i, (nm, v) in enumerate(layers):
    y = ly + 200 + i * 52
    P.append(text(lx + 128, y + 24, nm, 15, anchor="end", weight=600))
    P.append(rect(bx0, y + 4, bmax * v, 30, mix(BLUE, "#FFFFFF", 0.15 + 0.2 * i), "none", 0, 6))
    lab = "η^{L}" if i == 0 else f"η^{{L}} / 2.6^{{{i}}}" if i > 1 else "η^{L} / 2.6"
    P.append(text(bx0 + bmax * v + 10, y + 25, lab, 14, family=MATH, fill=INK))
P.append(text(lx + 24, ly + 424, ["经验做法：先只微调最后一层，选出 η^{L}；", "再令 η^{l−1} = η^{l} / 2.6 逐层往下取。"], 14,
              lh=1.55, fill=INK))

# ---------------- middle: STLR ----------------
mx, mw = 560, 560
P.append(rect(mx, ly, mw, lh_, "#FFFFFF", LINE, 1.2, 14))
P.append(text(mx + 24, ly + 38, "倾斜三角学习率（STLR）", 19, weight=700, fill=ORANGE))
P.append(text(mx + 24, ly + 64, "前 10% 迭代线性升到 η_{max}，剩下 90% 线性降到 η_{max}/32", 14, fill=MUTED))
# axes
ax0, ay0, aw, ah = mx + 70, ly + 300, 450, 200
P.append(line(ax0, ay0, ax0 + aw, ay0, INK, 1.4))
P.append(line(ax0, ay0, ax0, ay0 - ah - 10, INK, 1.4))
T, cut_frac, ratio, eta = 1000, 0.1, 32, 0.01
cut = int(T * cut_frac)
pts = []
for t in range(0, T + 1, 5):
    p = t / cut if t < cut else 1 - (t - cut) / (cut * (1 / cut_frac - 1))
    e = eta * (1 + p * (ratio - 1)) / ratio
    pts.append((ax0 + aw * t / T, ay0 - ah * e / eta))
d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
P.append(path(d, ORANGE, 3))
cx_cut = ax0 + aw * cut_frac
P.append(line(cx_cut, ay0, cx_cut, ay0 - ah, ORANGE, 1.2, dash="4 4"))
P.append(text(cx_cut, ay0 + 22, "cut = ⌊T·cut_frac⌋", 13, fill=ORANGE, anchor="middle", weight=600))
P.append(text(ax0 + aw, ay0 + 22, "T（迭代）", 13, fill=MUTED, anchor="end"))
P.append(text(ax0 - 8, ay0 - ah + 5, "η_{max}", 13, fill=MUTED, anchor="end", family=MATH))
P.append(text(ax0 - 8, ay0 - ah / ratio + 5, "η_{max}/32", 12, fill=MUTED, anchor="end", family=MATH))
P.append(text(cx_cut + 14, ay0 - ah * 0.22, ["短而陡：", "快速跳到合适区域"], 13, fill=INK, lh=1.4))
P.append(text(ax0 + aw * 0.55, ay0 - ah * 0.62, "长而缓：慢慢精修参数", 13, fill=INK))
P.append(rect(mx + 24, ly + 340, mw - 48, 108, PANEL, LINE, 1.2, 10))
P.append(text(mx + 44, ly + 368, "p = t / cut（t < cut）；否则 p = 1 − (t − cut) / (cut·(1/cut_frac − 1))", 14,
              family=MATH))
P.append(text(mx + 44, ly + 400, "η_{t} = η_{max} · (1 + p·(ratio − 1)) / ratio", 15, family=MATH, weight=600))
P.append(text(mx + 44, ly + 432, "默认 cut_frac = 0.1，ratio = 32，η_{max} = 0.01", 14, fill=ORANGE, weight=600))

# ---------------- right: Table 6 ----------------
rx, rw = 1150, 390
P.append(rect(rx, ly, rw, lh_, "#FFFFFF", LINE, 1.2, 14))
P.append(text(rx + 24, ly + 38, "消融：怎样微调 LM", 19, weight=700))
P.append(text(rx + 24, ly + 64, "验证集错误率（%），Table 6", 14, fill=MUTED))
xs = [rx + 24, rx + 220, rx + 290, rx + 355]
for j, h in enumerate(["", "IMDb", "TREC-6", "AG"]):
    P.append(text(xs[j], ly + 104, h, 13, fill=MUTED, weight=600, anchor="start" if j == 0 else "middle"))
rows = [("不微调 LM", ["6.99", "6.38", "6.09"]), ("Full", ["5.86", "6.54", "5.61"]),
        ("Full + discr", ["5.55", "6.36", "5.47"]), ("Full + discr + stlr", ["5.00", "5.69", "5.38"])]
for r, (nm, vals) in enumerate(rows):
    yy = ly + 144 + r * 40
    hl = r == 3
    if hl:
        P.append(rect(rx + 14, yy - 26, rw - 28, 38, ORANGE_LL, ORANGE_LL, 1, 6))
    P.append(text(xs[0], yy, nm, 14, weight=700 if hl else 400, fill=ORANGE if hl else INK))
    for j, v in enumerate(vals):
        bad = r == 1 and j == 1
        P.append(text(xs[j + 1], yy, v, 14, anchor="middle", weight=700 if (hl or bad) else 400,
                      fill=ORANGE if hl else ("#B91C1C" if bad else INK)))
P.append(rect(rx + 24, ly + 320, rw - 48, 128, BLUE_LL, BLUE, 1.2, 10))
P.append(text(rx + 42, ly + 350, ["TREC-6 上普通 Full 微调反而变差", "（6.54 > 6.38，红字）；", "加上 discr 和 stlr 后才稳定获益。",
                                  "数据越大，LM 微调收益越明显。"], 14, lh=1.55))

# ---------------- bottom ----------------
cy = 676
cards = [("为什么不用固定或单调衰减的学习率", ["希望先快速收敛到适合任务的参数区域，再精修；", "固定或一路退火的学习率做不到“先快后稳”"], BLUE),
         ("与 Smith (2017) 三角学习率的区别", ["原版上升、下降对称并循环多次；", "STLR 只用一个周期，上升短、下降长"], ORANGE),
         ("对比余弦退火（§5）", ["大数据集上 cos 与 STLR 不相上下，", "小数据集上 STLR 更好（Table 7）"], INK)]
cw = (W - 120 - 2 * 20) / 3
for i, (t, lines, col) in enumerate(cards):
    x = 60 + i * (cw + 20)
    P.append(rect(x, cy, cw, 150, PANEL, LINE, 1.2, 12))
    P.append(text(x + 22, cy + 36, t, 17, weight=700, fill=col))
    P.append(text(x + 22, cy + 72, lines, 15, lh=1.6))

P.append(footer(3))
render("03-discr-and-stlr", "".join(P))
