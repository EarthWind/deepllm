"""05 · 组相对优势：结果监督 vs 过程监督，以及迭代 RL（§4.1.2–4.1.4，算法 1）"""
from lib import *

P = []
P.append(header("组相对优势怎么算：结果监督给整条回答一个分，过程监督按步骤给分",
                "§4.1.2–4.1.4。下面用 G = 4 个回答的小例子手算（奖励值为示意，数字由公式算出）。橙 = GRPO 的优势；灰 = 原始奖励",
                5, "核心机制 · §4.1.2–4.1.4"))

ty = 176
half = (W - 120 - 20) / 2

# ---------------- outcome supervision ----------------
P.append(card(60, ty, half, 470, "结果监督（Outcome Supervision，OS）", "奖励模型只给每个回答的结尾打一个分"))
r = [0.2, 0.9, 0.4, 0.9]
m = sum(r) / 4
sd = (sum((x - m) ** 2 for x in r) / 4) ** 0.5
A = [(x - m) / sd for x in r]
x0 = 84
y0 = ty + 96
P.append(text(x0, y0, "第 i 个回答（每格是一个 token）", 13, fill=MUTED, weight=600))
P.append(text(x0 + 470, y0, "奖励 r_{i}", 13, fill=MUTED, weight=600))
P.append(text(x0 + 570, y0, "Â_{i,t}（每个 token 相同）", 13, fill=MUTED, weight=600))
for i in range(4):
    y = y0 + 20 + i * 52
    P.append(text(x0, y + 26, f"o_{{{i+1}}}", 16, family=MATH, weight=700))
    a = A[i]
    col = mix("#FFFFFF", ORANGE, min(abs(a), 1.4) / 1.4 * 0.9) if a > 0 else mix("#FFFFFF", FAINT, min(abs(a), 1.4) / 1.4)
    for t in range(14):
        P.append(rect(x0 + 40 + t * 28, y + 8, 24, 26, col, "#FFFFFF", 1, 3))
    P.append(chip(x0 + 470, y + 6, 70, 30, f"{r[i]:.1f}", size=15, weight=700))
    P.append(text(x0 + 570, y + 28, f"{a:+.2f}", 17, weight=800, fill=ORANGE if a > 0 else MUTED, family=MONO))
P.append(text(x0, y0 + 248, f"mean(r) = {m:.2f}，std(r) = {sd:.2f}（总体标准差，与配套代码一致）", 14, family=MONO))
P.append(text(x0, y0 + 278, "Â_{i,t} = r̃_{i} = (r_{i} − mean(r)) / std(r)", 17, family=MATH, weight=700, fill=ORANGE))
P.append(text(x0, y0 + 316, wrap("高于组平均的回答整条加概率，低于的整条减概率。缺点：前面推对、最后一步算错，所有 token 也一起被罚。", half - 48, 13.5), 13.5, lh=1.5))

# ---------------- process supervision ----------------
x2 = 60 + half + 20
P.append(card(x2, ty, half, 470, "过程监督（Process Supervision，PS）", "过程奖励模型在每个推理步骤的结尾打分（沿用 Math-Shepherd）"))
steps = [[0.9, 0.8, 0.1], [0.9, 0.9, 0.9]]
flat = [v for s in steps for v in s]
mR = sum(flat) / len(flat)
sR = (sum((v - mR) ** 2 for v in flat) / len(flat)) ** 0.5
yb = ty + 96
P.append(text(x2 + 24, yb, "两个回答、各 3 步（每步 4 个 token），步骤分写在步末", 13, fill=MUTED, weight=600))
for i, sc in enumerate(steps):
    y = yb + 24 + i * 120
    P.append(text(x2 + 24, y + 30, f"o_{{{i+1}}}", 16, family=MATH, weight=700))
    norm = [(v - mR) / sR for v in sc]
    for j in range(3):
        adv = sum(norm[j:])
        col = mix("#FFFFFF", ORANGE, min(abs(adv), 2) / 2 * 0.9) if adv > 0 else mix("#FFFFFF", FAINT, min(abs(adv), 2) / 2)
        sx = x2 + 70 + j * 200
        for t in range(4):
            P.append(rect(sx + t * 42, y + 10, 38, 30, col, "#FFFFFF", 1, 3))
        P.append(text(sx + 84, y + 64, f"步 {j+1} 分 {sc[j]:.1f}", 12.5, fill=MUTED, anchor="middle"))
        P.append(text(sx + 84, y + 86, f"Â = {adv:+.2f}", 14, weight=800, fill=ORANGE if adv > 0 else MUTED, anchor="middle", family=MONO))
        P.append(line(sx + 168, y + 4, sx + 168, y + 46, INK, 1.4, dash="3 3"))
P.append(text(x2 + 24, yb + 270, "r̃_{i}^{index(j)} = (r_{i}^{index(j)} − mean(R)) / std(R)", 16, family=MATH, weight=700))
P.append(text(x2 + 24, yb + 302, "Â_{i,t} = Σ_{index(j) ≥ t} r̃_{i}^{index(j)}   （t 之后所有步骤的归一化分之和）", 16, family=MATH, weight=700, fill=ORANGE))
P.append(text(x2 + 24, yb + 340, ["o_{1} 第 3 步出错：第 3 步的 token 罚得最重（−2.22）；前两步做对，自身的正分抵掉一部分，",
 "但因为优势是对“之后所有步骤”求和，前缀仍然为负（−2.05、−1.54）。R = 本组所有回答所有步骤的分数。"], 13.5, lh=1.5))

# ---------------- iterative RL ----------------
by = ty + 490
bh = H - 50 - by
P.append(rect(60, by, W - 120, bh, PANEL, LINE, 1.2, 12))
P.append(text(84, by + 32, "迭代 GRPO（§4.1.4，算法 1）：策略变强后，旧奖励模型就不够用了", 16, weight=800))
flow = [("用当前策略采样", INK), ("由采样结果构造新的奖励模型训练集", INK), ("继续训练奖励模型（混入 10% 历史数据回放）", INK),
        ("参考模型 π_{ref} ← 当前策略", ORANGE), ("用新奖励模型继续 GRPO", ORANGE)]
fx = 84
fw = (W - 168 - 4 * 34) / 5
for i, (t, c) in enumerate(flow):
    xx = fx + i * (fw + 34)
    P.append(box(xx, by + 52, fw, 64, wrap(t, fw - 20, 13.5), 13.5, fill="#FFFFFF", stroke=c, color=c, weight=600))
    if i < 4:
        P.append(arrow(xx + fw + 4, by + 84, xx + fw + 30, by + 84))
P.append(text(84, by + 146, "论文做了 2 轮迭代（图 6）：第 1 轮提升最明显。每次探索后策略只更新 1 次，所以 π_{θold} = π_{θ}，clip 实际上不起作用（附录 A.1.5）。", 13.5, fill=MUTED))

P.append(footer(5))
render("05-group-advantage", "".join(P))
