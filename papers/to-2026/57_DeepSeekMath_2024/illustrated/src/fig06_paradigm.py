"""06 · 统一范式：数据源 × 奖励函数 × 梯度系数（§5.2.1，式 5，表 10，图 5、6，附录 A.1）"""
from lib import *

P = []
P.append(header("统一范式：SFT、RFT、DPO、PPO、GRPO 的梯度都长一个样，只差三个旋钮",
                "§5.2.1 与附录 A.1。式 5：∇J = E_{(q,o)∼数据源}[ (1/|o|) Σ_{t} GC(q, o, t, 奖励) · ∇log π_{θ}(o_{t} | q, o_{<t}) ]。橙 = GRPO；灰 = 其他方法",
                6, "分析 · §5.2"))

ty = 176
lw = 820
P.append(card(60, ty, lw, 430, "表 10 + 附录 A.1：三个旋钮", "数据源决定在哪些回答上学；奖励函数给信号；算法把信号变成梯度系数 GC"))
cols = [("方法", 84), ("数据源", 196), ("奖励", 470), ("梯度系数 GC", 560)]
hy = ty + 96
for t, x in cols:
    P.append(text(x, hy, t, 13.5, weight=700, fill=MUTED))
rows = [("SFT", "离线：人工选定的 (q, o)", "—", "恒为 1"),
        ("RFT", "离线：SFT 模型采样", "规则", "答对 1，答错 0"),
        ("DPO", "离线：SFT 模型采 o⁺ / o⁻", "规则", "σ(β 对数比之差)，o⁺ 加 o⁻ 减"),
        ("Online RFT", "在线：当前策略采样", "规则", "答对 1，答错 0"),
        ("PPO", "在线：当前策略采样", "模型", "A_{t}（GAE + 价值模型）"),
        ("GRPO", "在线：当前策略采 G 个", "模型", "Â_{i,t} + β(π_{ref}/π_{θ} − 1)")]
for i, (m, d, r, g) in enumerate(rows):
    y = hy + 14 + i * 44
    hi = m == "GRPO"
    P.append(rect(76, y, lw - 32, 38, ORANGE_LL if hi else (PANEL if i % 2 == 0 else "#FFFFFF"), ORANGE if hi else "none", 1.4 if hi else 0, 6))
    P.append(text(84, y + 25, m, 15, weight=800, fill=ORANGE if hi else INK))
    P.append(text(196, y + 25, d, 13.5))
    P.append(text(470, y + 25, r, 13.5, weight=600))
    P.append(text(560, y + 25, g, 13.5, family=MATH if "π" in g or "A_" in g or "Â" in g else FONT, weight=700 if hi else 400, fill=ORANGE if hi else INK))
    if i == 2:
        P.append(line(76, y + 42, 60 + lw - 16, y + 42, INK, 1, dash="4 4"))
P.append(text(84, ty + 400, "虚线上方离线、下方在线。只有 GRPO 的系数随奖励大小变化，而且可正可负：好的加、差的减。", 13.5, weight=600))

# right: Fig 5
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(card(rx, ty, rw, 430, "图 5：在 DeepSeekMath-Instruct 1.3B 上比较（读图近似）", "约 8800 步时的准确率，同一起点 GSM8K ≈ 56.4，MATH ≈ 26.4"))
fig5 = [("RFT", 60.2, 27.9, FAINT), ("Online RFT", 62.4, 29.2, mix(FAINT, INK, 0.4)),
        ("GRPO + OS", 64.0, 29.3, mix(ORANGE, "#FFFFFF", 0.4)), ("GRPO + PS", 65.0, 29.7, ORANGE)]
for j, (bench, lo, hi_, idx) in enumerate([("GSM8K", 55, 66, 1), ("MATH", 26, 30.5, 2)]):
    gx = rx + 24 + j * (rw - 48) / 2
    gw = (rw - 48) / 2 - 20
    P.append(text(gx, ty + 104, bench + "（%）", 14, weight=700))
    for k, row in enumerate(fig5):
        v = row[idx]
        y = ty + 120 + k * 46
        P.append(text(gx, y + 18, row[0], 12.5, fill=row[3] if row[3] != FAINT else MUTED, weight=700))
        P.append(hbar(gx, y + 24, gw - 50, 14, (v - lo) / (hi_ - lo), row[3], f"≈{v}", 12.5, lcolor=row[3] if row[3] != FAINT else MUTED))
P.append(rect(rx + 20, ty + 318, rw - 40, 96, PANEL, LINE, 1.2, 10))
P.append(text(rx + 36, ty + 344, ["· 在线 > 离线：Online RFT 前期与 RFT 相当，后期拉开差距。",
                                  "· 可正可负的系数 > 只奖励对的：GRPO 超过 Online RFT。",
                                  "· 按步骤的系数 > 整条一个系数：PS 超过 OS。"], 13.5, lh=1.6))

# bottom: Fig 6 iterative RL
by = ty + 450
bh = H - 50 - by
P.append(rect(60, by, W - 120, bh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(84, by + 30, "图 6：迭代 RL（DeepSeekMath-Instruct 7B，2 轮迭代；读图近似的峰值）", 16, weight=800))
it = [("起点（Instruct）", 82.9, 46.8, FAINT), ("迭代 0", 87.0, 49.9, mix(ORANGE, "#FFFFFF", 0.55)),
      ("迭代 1", 88.2, 52.2, mix(ORANGE, "#FFFFFF", 0.25)), ("迭代 2", 89.0, 51.7, ORANGE)]
for j, (bench, lo, hi_, idx) in enumerate([("GSM8K", 82, 90, 1), ("MATH", 46, 53, 2)]):
    gx = 84 + j * 560
    P.append(text(gx, by + 60, bench + "（%）", 14, weight=700))
    for k, row in enumerate(it):
        x = gx + k * 125
        hh = (row[idx] - lo) / (hi_ - lo) * 100
        P.append(rect(x, by + 186 - hh, 80, hh, row[3], "none", 0, 3))
        P.append(text(x + 40, by + 180 - hh, f"{row[idx]}", 12.5, anchor="middle", weight=700, fill=ORANGE if row[3] == ORANGE else INK))
        P.append(text(x + 40, by + 204, row[0], 12, anchor="middle", fill=MUTED))
P.append(text(1240, by + 70, ["每轮：用当前策略的采样重训", "奖励模型（混 10% 旧数据），", "参考模型换成当前策略。", "",
                              "第 1 次迭代提升最明显；", "第 2 轮 GSM8K 再涨、", "MATH 大致持平。"], 13.5, lh=1.5))

P.append(footer(6))
render("06-unified-paradigm", "".join(P))
