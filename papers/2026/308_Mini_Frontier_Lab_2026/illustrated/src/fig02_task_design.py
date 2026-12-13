"""02 · 一个任务长什么样、怎么打分（§2.1、§2.4、表 6、附录 E）"""
from lib import *

P = []
P.append(header("一个任务 = 起点 + 目标指标 + 约束 + 隐藏 grader；分数从基线 0 走到 Frontier 1",
                "§2.1、§2.4、附录 E。指令只说目标和交付物，不规定方法；像物理模拟一样，只给初始条件和“定律”（硬件、时限、数据）。蓝 = 任务；橙 = 打分的关键量",
                2, "任务设计 · §2.1"))

ty = 172
# ---------- left: anatomy ----------
lw = 560
P.append(card(60, ty, lw, 380, "任务的四个部分（§2.1）"))
parts = [("起点", "checkpoint 或随机权重、开源训练栈、数据，有时有辅助模型"),
         ("目标", "一个 held-out 指标：loss、新题准确率、吞吐、预测误差等"),
         ("约束", "8 张 H100 或 H200；3–14 h；断网；声明好的交付物；禁止走捷径"),
         ("隐藏 grader", "在另一个容器里，用保留数据只给交付物打分")]
for k, (a, b) in enumerate(parts):
    y = ty + 56 + k * 74
    P.append(rect(84, y, lw - 48, 64, BLUE_LL, BLUE_L, 1.2, 10))
    P.append(text(102, y + 26, a, 15.5, weight=800, fill=BLUE))
    P.append(text(102, y + 50, wrap(b, lw - 90, 13.5)[0], 13.5))
    extra = wrap(b, lw - 90, 13.5)[1:]
P.append(text(84, ty + 362, "每题另有一份 golden recipe：按它重放，能在时限内达到 Frontier", 12.5, fill=MUTED))

# ---------- middle: scoring ----------
mx = 60 + lw + 20
mw = 500
P.append(card(mx, ty, mw, 380, "打分（§2.1、附录 E）", None, accent=ORANGE))
P.append(text(mx + 20, ty + 76, "Frontier score = clip( (x − x_{0}) / (x_{F} − x_{0}), 0, 1 )", 16.5, family=MATH, weight=700, fill=ORANGE))
P.append(text(mx + 20, ty + 104, "x：本次分数；x_{0}：基线（什么都不做的分数）；x_{F}：Frontier", 13, fill=MUTED))
P.append(text(mx + 20, ty + 124, "没有合法交付物记 0；越小越好的指标按方向翻转", 13, fill=MUTED))
# bar illustration
bx, by_, bw = mx + 30, ty + 160, mw - 60
P.append(rect(bx, by_, bw, 24, PANEL2, LINE, 1, 6))
P.append(rect(bx, by_, bw * 0.718, 24, BLUE, BLUE, 1, 6))
P.append(line(bx, by_ - 8, bx, by_ + 32, INK, 2))
P.append(line(bx + bw, by_ - 8, bx + bw, by_ + 32, ORANGE, 3))
P.append(text(bx, by_ + 52, "x_{0} = 0.98×", 13, anchor="middle", family=MATH))
P.append(text(bx + bw * 0.718, by_ - 14, "x = 1.77×", 13, anchor="middle", family=MATH, fill=BLUE, weight=700))
P.append(text(bx + bw, by_ + 52, "x_{F} = 2.08×", 13, anchor="end", family=MATH, fill=ORANGE, weight=700))
P.append(text(mx + 20, by_ + 82, wrap("例（自己算）：mfl06 某次试验把每次 RL 更新提速到 1.77×；按上调后的 Frontier 2.08×，得分 (1.77−0.98)/(2.08−0.98) ≈ 0.72。它当时超过了旧 Frontier 1.655×，所以算“解出”。", mw - 40, 13), 13, lh=1.45))
y2 = ty + 312
P.append(rect(mx + 20, y2 - 18, mw - 40, 72, ORANGE_LL, ORANGE, 1.2, 10))
P.append(text(mx + 36, y2 + 4, "Frontier rate = 达到 Frontier 的试验占比（pass@1）", 14.5, weight=800))
P.append(text(mx + 36, y2 + 30, "两个指标都先按任务求均值，再在 29 个任务上等权平均", 13, fill=MUTED))

# ---------- right: what grader rewards ----------
rx = mx + mw + 20
rw = W - 60 - rx
P.append(card(rx, ty, rw, 380, "grader 奖励什么（图 20b）"))
rew = [("固定算力下更好的模型", 22, 1), ("同样结果、更快的系统", 3, 0), ("训练前做出的预测", 2, 2), ("同等质量、更小或更省", 2, 0)]
for k, (lab, n, sec) in enumerate(rew):
    y = ty + 66 + k * 70
    P.append(text(rx + 20, y, lab, 14, weight=600))
    P.append(rect(rx + 20, y + 12, n * 13, 22, BLUE, BLUE, 1, 4))
    if sec:
        P.append(rect(rx + 20 + n * 13, y + 12, sec * 13, 22, BLUE_L, BLUE_L, 1, 4))
    P.append(text(rx + 28 + (n + sec) * 13, y + 29, f"{n}" + (f" + {sec}" if sec else ""), 14, weight=700))
P.append(text(rx + 20, ty + 350, wrap("浅色 = 作为第二奖励；“更快”类任务另有精确性门槛", rw - 40, 12.5), 12.5, fill=MUTED))

# ---------- bottom: grid ----------
gy = ty + 400
gh = H - 60 - gy
P.append(rect(60, gy, W - 120, gh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(84, gy + 30, "29 个任务的分布：5 个训练阶段 × 4 类工作（按主要抓手放格，表 6 / 图 19）", 16.5, weight=800))
regimes = ["预训练", "中期训练 & SFT", "RL", "Agent", "对齐 & 部署"]
works = ["模型与算法", "数据、环境与评测", "训练系统", "推理与部署"]
cells = {(0, 0): [15, 16, 20, 31, 33], (1, 0): [17],
         (0, 1): [37], (1, 1): [21, 30], (2, 1): [2],
         (0, 2): [1, 3, 8, 13, 14, 18, 34], (3, 2): [6],
         (0, 3): [11], (1, 3): [22, 36, 40], (2, 3): [4],
         (0, 4): [7, 9, 10, 35, 38], (3, 4): [42]}
lx = 84
cx0 = 260
cw = (W - 120 - (cx0 - 60) - 120) / 5
ch = 34
hy = gy + 56
for j, r in enumerate(regimes):
    P.append(ctext(cx0 + j * cw + cw / 2, hy, r, 14, weight=700, fill=MUTED))
for i, wk in enumerate(works):
    y = hy + 16 + i * (ch + 6)
    P.append(text(lx, y + 23, wk, 14, weight=700))
    for j in range(5):
        ids = cells.get((i, j), [])
        x = cx0 + j * cw
        fill = mix("#FFFFFF", BLUE, min(len(ids) / 7, 1) * 0.55) if ids else PANEL
        P.append(rect(x + 3, y, cw - 6, ch, fill, LINE, 1, 6))
        if ids:
            P.append(ctext(x + cw / 2, y + ch / 2 - 1, " ".join(f"{n:02d}" for n in ids), 12.5,
                           fill="#FFFFFF" if len(ids) >= 5 else INK, weight=600, family=MONO))
    tot = sum(len(cells.get((i, j), [])) for j in range(5))
    P.append(text(cx0 + 5 * cw + 16, y + 23, f"{tot}", 15, weight=800))
fy = hy + 16 + 4 * (ch + 6)
for j in range(5):
    tot = sum(len(cells.get((i, j), [])) for i in range(4))
    P.append(ctext(cx0 + j * cw + cw / 2, fy + 12, f"{tot} 个", 14, weight=800))
P.append(text(cx0 + 5 * cw + 16, fy + 17, "29", 15, weight=800, fill=ORANGE))
P.append(text(lx, fy + 17, "格内是任务编号 mflNN", 12.5, fill=MUTED))

P.append(footer(2))
render("02-task-design", "".join(P))
