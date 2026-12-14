"""04 · 从 PPO 到 GRPO：去掉价值模型，基线改为组内平均（§4.1.1，图 4，式 1–4）"""
from lib import *

P = []
P.append(header("从 PPO 到 GRPO：去掉和策略一样大的价值模型，基线改用同题一组回答的平均分",
                "§4.1.1，论文图 4 重画。橙 = GRPO 新增或改变的部分；灰 = PPO 中被删掉的部分；实线框 = 训练，虚线框 = 冻结",
                4, "核心机制 · §4.1.1"))

ty = 176


def model(x, y, w, h, name, trained=True, col=INK, fill="#FFFFFF", sub=None):
    return box(x, y, w, h, name, 15, fill=fill, stroke=col, color=col, dash=None if trained else "6 4",
               sub=sub, sub_size=12)


# ---------------- PPO row ----------------
ph = 248
P.append(rect(60, ty, W - 120, ph, "#FFFFFF", LINE, 1.2, 12))
P.append(text(84, ty + 34, "PPO", 22, weight=800, fill=MUTED))
P.append(text(160, ty + 34, "每题采 1 个回答 o；优势 A_{t} 由 GAE 根据奖励和价值函数 V_{ψ} 算出", 14, fill=MUTED))
y0 = ty + 64
P.append(chip(90, y0 + 58, 56, 44, "q", size=18, weight=700))
P.append(model(190, y0 + 50, 140, 60, "Policy", True, INK))
P.append(arrow(146, y0 + 80, 186, y0 + 80))
P.append(chip(380, y0 + 58, 56, 44, "o", size=18, weight=700))
P.append(arrow(330, y0 + 80, 376, y0 + 80))
P.append(model(500, y0 - 6, 170, 46, "Reference", False, INK))
P.append(model(500, y0 + 57, 170, 46, "Reward", False, INK))
P.append(model(500, y0 + 120, 170, 56, "Value V_{ψ}", True, FAINT, PANEL2, sub="与策略同规模"))
for yy in (y0 + 17, y0 + 80, y0 + 148):
    P.append(poly_arrow([(436, y0 + 80), (466, y0 + 80), (466, yy), (496, yy)], INK, 1.5))
P.append(plus_node(760, y0 + 50, 15))
P.append(poly_arrow([(670, y0 + 17), (760, y0 + 17), (760, y0 + 33)], INK, 1.5))
P.append(text(690, y0 + 10, "KL", 13, weight=700))
P.append(arrow(670, y0 + 80, 743, y0 + 56, INK, 1.5))
P.append(box(860, y0 + 70, 110, 52, "GAE", 16, fill=PANEL2, stroke=FAINT, color=MUTED))
P.append(poly_arrow([(775, y0 + 50), (815, y0 + 50), (815, y0 + 86), (856, y0 + 86)], INK, 1.5))
P.append(text(790, y0 + 42, "r", 15, family=MATH, weight=700))
P.append(poly_arrow([(670, y0 + 148), (815, y0 + 148), (815, y0 + 106), (856, y0 + 106)], FAINT, 1.8))
P.append(text(828, y0 + 168, "v", 15, family=MATH, weight=700, fill=MUTED))
P.append(arrow(970, y0 + 96, 1016, y0 + 96))
P.append(chip(1020, y0 + 74, 56, 44, "A", size=18, weight=700))
P.append(rect(1110, y0 - 6, W - 60 - 1110 - 24, 168, PANEL, LINE, 1.2, 10))
P.append(text(1130, y0 + 22, "PPO 的做法与负担（§4.1.1）", 15, weight=800))
P.append(text(1130, y0 + 52, ["① 价值模型通常和策略一样大，多一份显存和计算。",
                              "② 奖励模型往往只给最后一个 token 打分，",
                              "    要训出每个 token 都准的价值函数很难。",
                              "③ KL 惩罚按 token 加进奖励（式 2）：",
                              "    r_{t} = r_{φ}(q, o_{≤t}) − β log(π_{θ} / π_{ref})"], 13.5, lh=1.55))

# ---------------- GRPO row ----------------
gy = ty + ph + 16
gh = 270
P.append(rect(60, gy, W - 120, gh, "#FFFFFF", ORANGE, 1.6, 12))
P.append(text(84, gy + 34, "GRPO", 22, weight=800, fill=ORANGE))
P.append(text(176, gy + 34, "每题采 G 个回答 o_{1..G}；优势只看本组 G 个奖励的相对高低，不需要价值模型", 14, fill=MUTED))
y1 = gy + 60
P.append(chip(90, y1 + 82, 56, 44, "q", size=18, weight=700))
P.append(model(190, y1 + 74, 140, 60, "Policy", True, INK))
P.append(arrow(146, y1 + 104, 186, y1 + 104))
outs = ["o_{1}", "o_{2}", "⋮", "o_{G}"]
for i, o in enumerate(outs):
    yy = y1 + 14 + i * 50
    if o == "⋮":
        P.append(ctext(408, yy + 22, "⋮", 20, weight=700))
        continue
    P.append(chip(380, yy, 56, 40, o, fill=ORANGE_LL, stroke=ORANGE, color=ORANGE, size=17, weight=700))
    P.append(poly_arrow([(330, y1 + 104), (356, y1 + 104), (356, yy + 20), (376, yy + 20)], ORANGE, 1.5))
P.append(model(500, y1 + 74, 170, 60, "Reward", False, INK))
for i in (0, 1, 3):
    yy = y1 + 34 + i * 50
    P.append(path(f"M436,{yy} L496,{y1 + 104}", INK, 1.2))
rs = ["r_{1}", "r_{2}", "⋮", "r_{G}"]
for i, r in enumerate(rs):
    yy = y1 + 14 + i * 50
    if r == "⋮":
        P.append(ctext(738, yy + 22, "⋮", 20, weight=700))
        continue
    P.append(chip(710, yy, 56, 40, r, size=17, weight=700))
    P.append(path(f"M670,{y1 + 104} L706,{yy + 20}", INK, 1.2))
P.append(box(810, y1 + 64, 170, 80, "组内计算", 16, fill=ORANGE, stroke=ORANGE, color="#FFFFFF",
             sub="(r_{i} − mean) / std", sub_size=13, sub_color="#FFFFFF"))
for i in (0, 1, 3):
    yy = y1 + 34 + i * 50
    P.append(path(f"M766,{yy} L806,{y1 + 104}", ORANGE, 1.4))
As = ["Â_{1}", "Â_{2}", "⋮", "Â_{G}"]
for i, a in enumerate(As):
    yy = y1 + 14 + i * 50
    if a == "⋮":
        P.append(ctext(1048, yy + 22, "⋮", 20, weight=700))
        continue
    P.append(chip(1020, yy, 56, 40, a, fill=ORANGE_LL, stroke=ORANGE, color=ORANGE, size=17, weight=700))
    P.append(path(f"M980,{y1 + 104} L1016,{yy + 20}", ORANGE, 1.4))
P.append(model(500, y1 + 150, 170, 44, "Reference", False, INK))
P.append(text(500, y1 + 212, "KL 不再进奖励，直接加在损失里（式 3）", 13, fill=ORANGE, weight=700))
P.append(rect(1110, y1 - 6, W - 60 - 1110 - 24, 206, ORANGE_LL, ORANGE, 1.2, 10))
P.append(text(1130, y1 + 22, "GRPO 改了三处", 15, weight=800, fill=ORANGE))
P.append(text(1130, y1 + 52, ["① 删掉价值模型：基线 = 同题 G 个回答的平均奖励。",
                              "② 组内相对比较，与奖励模型的训练方式一致：",
                              "    奖励模型本来就是在同题回答的比较上训出来的。",
                              "③ KL 用无偏估计（式 4），始终 ≥ 0：",
                              "    π_{ref}/π_{θ} − log(π_{ref}/π_{θ}) − 1"], 13.5, lh=1.55))

# ---------------- objective ----------------
oy = gy + gh + 14
oh = H - 50 - oy
P.append(rect(60, oy, W - 120, oh, PANEL, LINE, 1.2, 12))
P.append(text(84, oy + 28, "GRPO 目标（式 3）", 15, weight=800))
P.append(text(84, oy + 62, "J = E[ (1/G) Σ_{i} (1/|o_{i}|) Σ_{t} { min( ρ_{i,t} Â_{i,t} , clip(ρ_{i,t}, 1−ε, 1+ε) Â_{i,t} ) − β D_{KL}(π_{θ} ‖ π_{ref}) } ]", 17, family=MATH, weight=700))
P.append(text(84, oy + 90, "ρ_{i,t} = π_{θ}(o_{i,t} | q, o_{i,<t}) / π_{θold}(o_{i,t} | q, o_{i,<t})；先在每个回答内按 token 平均，再在 G 个回答间平均。DeepSeekMath-RL：G = 64，β = 0.04", 13.5, fill=MUTED))

P.append(footer(4))
render("04-ppo-to-grpo", "".join(P))
