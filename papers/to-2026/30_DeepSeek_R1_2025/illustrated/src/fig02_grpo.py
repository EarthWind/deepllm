"""02 · GRPO（§2.2.1，式 1–3）：同题采 G 个回答、组内标准化优势、clip + KL；与 PPO 相比去掉 critic"""
from lib import *

P = []
P.append(header("GRPO：同一道题采一组回答，和组内平均比，不再训练 critic",
                "橙 = RL 的计算流程；灰 = PPO 里被去掉的部分。示例中的奖励值为示意，优势值按式 3 自己算",
                2, "核心机制 A · §2.2.1"))

# ---------------- left: flow ----------------
lx, ly = 60, 180
P.append(rect(lx, ly, 900, 470, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 24, ly + 34, "① 一步 GRPO 更新（以一道数学题为例，G = 8）", 17, weight=700))

# question
P.append(box(lx + 24, ly + 150, 120, 90, "问题 q", 17, PANEL2, LINE, sub="来自训练集", sub_size=13))
P.append(arrow(lx + 146, ly + 195, lx + 186, ly + 195, INK, 1.8))
P.append(box(lx + 190, ly + 140, 130, 110, "π_{θold}", 19, ORANGE_LL, ORANGE, color=ORANGE, sub=["旧策略", "采样 G 次"], sub_size=13))

rewards = [1, 0, 0, 1, 0, 1, 0, 0]
mean = sum(rewards) / len(rewards)
std = (sum((r - mean) ** 2 for r in rewards) / len(rewards)) ** 0.5
ox, oy = lx + 380, ly + 64
P.append(text(ox, oy, "回答 o_{i}", 13.5, weight=700, fill=MUTED))
P.append(text(ox + 150, oy, "规则奖励 r_{i}", 13.5, weight=700, fill=MUTED))
P.append(text(ox + 300, oy, "优势 A_{i}", 13.5, weight=700, fill=MUTED))
for i, r in enumerate(rewards):
    y = oy + 18 + i * 44
    P.append(arrow(lx + 322, ly + 195, ox - 6, y + 16, LINE, 1.1))
    P.append(rect(ox, y, 126, 32, "#FFFFFF", LINE, 1.2, 6))
    P.append(ctext(ox + 63, y + 16, f"o_{{{i + 1}}}  " + ("答对" if r else "答错"), 14, fill=INK))
    P.append(ctext(ox + 190, y + 16, str(r), 16, weight=700, fill=ORANGE if r else MUTED, family=MONO))
    a = (r - mean) / std
    P.append(rect(ox + 300, y, 110, 32, ORANGE_L if a > 0 else PANEL2, ORANGE if a > 0 else LINE, 1.2, 6))
    P.append(ctext(ox + 355, y + 16, f"{a:+.2f}", 15, weight=700, fill=ORANGE if a > 0 else MUTED, family=MONO))
P.append(text(lx + 24, ly + 300, ["mean = 3/8 = 0.375", f"std ≈ {std:.3f}（自己算）"], 14, fill=MUTED, lh=1.6, family=MONO))
P.append(text(lx + 24, ly + 380, ["答对的回答：概率被推高", "答错的回答：概率被压低", "不需要单独的价值网络"], 14.5, lh=1.6))
P.append(text(lx + 806, ly + 100, ["若 8 个回答", "全对或全错：", "", "std = 0，", "组内无差别，", "这道题不提供", "学习信号", "（自己算）"], 13, fill=MUTED, lh=1.55))

# ---------------- right: formulas ----------------
fx, fy = 990, 180
P.append(rect(fx, fy, 550, 470, ORANGE_LL, ORANGE, 1.6, 12))
P.append(text(fx + 24, fy + 34, "② 论文的三个式子", 17, weight=700, fill=ORANGE))
P.append(text(fx + 24, fy + 72, "式 3  组内标准化优势", 14, weight=700))
P.append(text(fx + 24, fy + 108, "A_{i} = ( r_{i} − mean({r_{1},…,r_{G}}) ) / std({r_{1},…,r_{G}})", 17, family=MATH, weight=700))
P.append(text(fx + 24, fy + 156, "式 1  裁剪的目标（对每个 q 求期望）", 14, weight=700))
P.append(text(fx + 24, fy + 192, "1/G Σ_{i} ( min( ρ_{i}A_{i} , clip(ρ_{i}, 1−ε, 1+ε)A_{i} ) − β·D_{KL}(π_{θ}‖π_{ref}) )", 15.5, family=MATH, weight=700))
P.append(text(fx + 24, fy + 224, "ρ_{i} = π_{θ}(o_{i}|q) / π_{θold}(o_{i}|q)：新旧策略的概率比", 13.5))
P.append(text(fx + 24, fy + 274, "式 2  KL 惩罚（逐样本的无偏估计）", 14, weight=700))
P.append(text(fx + 24, fy + 310, "D_{KL} = π_{ref}/π_{θ} − log(π_{ref}/π_{θ}) − 1", 17, family=MATH, weight=700))
P.append(text(fx + 24, fy + 342, "π_{ref}：参考策略（训练起点）；恒 ≥ 0", 13.5))
P.append(rect(fx + 24, fy + 372, 502, 78, "#FFFFFF", ORANGE, 1.2, 8))
P.append(text(fx + 40, fy + 400, ["ε、β 是超参数，论文未给具体值", "clip 限制每次更新的步子；KL 防止离起点太远"], 13.5, lh=1.6))

# ---------------- bottom: PPO vs GRPO ----------------
by = 676
P.append(text(60, by, "③ 与 PPO 的区别：基线从哪里来", 17, weight=700))
cw = (W - 120 - 20) / 2
P.append(rect(60, by + 16, cw, 128, PANEL2, LINE, 1.2, 12))
P.append(text(84, by + 50, "PPO", 18, weight=800, fill=MUTED))
P.append(text(84, by + 84, ["需要一个 critic（价值模型）估计基线，它通常和策略**一样大**", "critic 要单独训练，多一份同尺寸模型的显存与计算"], 14.5, lh=1.65, fill=INK))
gx = 60 + cw + 20
P.append(rect(gx, by + 16, cw, 128, ORANGE_LL, ORANGE, 1.6, 12))
P.append(text(gx + 24, by + 50, "GRPO（Shao et al., 2024，DeepSeekMath）", 18, weight=800, fill=ORANGE))
P.append(text(gx + 24, by + 84, ["基线 = 同一道题 G 个回答的平均奖励，不需要 critic", "论文的动机就是省 RL 的训练成本（§2.2.1）"], 14.5, lh=1.65))

P.append(footer(2))
render("02-grpo", "".join(P))
