"""07 · 结果，以及 RL 到底改变了什么（表 5，图 7，§5.2.2–5.2.3）"""
from lib import *

P = []
P.append(header("结果：RL 让 7B 全面上涨，但主要提高 Maj@K，Pass@K 几乎没变",
                "表 5 与图 7。RL 只训了 GSM8K / MATH 类的 CoT 题，其余都是域外。橙 = DeepSeekMath-RL；灰 = DeepSeekMath-Instruct（RL 之前）",
                7, "结果 · §4.2 / §5.2.2"))

ty = 176
lw = 640
P.append(card(60, ty, lw, 500, "Instruct → RL（表 5，Top-1，%）", "CoT = 不用工具；工具 = 工具集成推理"))
bars = [("GSM8K", 82.9, 88.2, "域内"), ("MATH", 46.8, 51.7, "域内"), ("MGSM-zh", 73.2, 79.6, "域外"), ("CMATH", 84.6, 88.8, "域外")]
tool = [("GSM8K", 83.7, 86.7), ("MATH", 57.4, 58.8), ("MGSM-zh", 72.0, 78.4), ("CMATH", 84.3, 87.6)]
for k, (b, a, r, dom) in enumerate(bars):
    y = ty + 100 + k * 92
    P.append(text(84, y + 16, b, 15, weight=700))
    P.append(text(84, y + 38, dom + " · CoT", 12, fill=MUTED))
    P.append(hbar(210, y, 300, 16, a / 100, FAINT, f"{a}", 12.5, lcolor=MUTED))
    P.append(hbar(210, y + 20, 300, 16, r / 100, ORANGE, f"{r}  (+{r - a:.1f})", 12.5, lcolor=ORANGE))
    ta, tr = tool[k][1], tool[k][2]
    P.append(text(210, y + 58, f"工具：{ta} → {tr}（+{tr - ta:.1f}）", 12.5, fill=MUTED))
P.append(text(84, ty + 480, "MATH CoT 51.7：开源模型第一次不靠工具、不投票越过 50%", 13.5, weight=700, fill=ORANGE))

# compare to others

# right: Fig 7
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(card(rx, ty, rw, 500, "图 7：温度 0.7 采 K 个回答（读图近似）", "Maj@K = 多数投票答对；Pass@K = K 个里至少一个对"))
K = [1, 4, 8, 16, 32, 64]
g = {"maj_i": [81.5, 85.8, 87.5, 89.3, 89.2, 89.5], "maj_r": [88.1, 89.2, 90.0, 90.5, 90.7, 91.0],
     "pass_i": [81.5, 92.3, 95.0, 96.7, 98.0, 99.0], "pass_r": [88.1, 93.0, 94.5, 95.8, 96.4, 97.3]}
m = {"maj_i": [44.5, 50.2, 55.0, 57.8, 59.0, 59.8], "maj_r": [50.8, 55.3, 57.5, 59.2, 60.3, 60.9],
     "pass_i": [44.5, 64.2, 71.5, 78.2, 83.5, 87.3], "pass_r": [50.8, 66.8, 72.8, 78.3, 83.2, 86.8]}
cw = (rw - 140) / 2
for j, (name, d, lo, hi_, ticks) in enumerate([("GSM8K", g, 80, 100, [80, 85, 90, 95, 100]), ("MATH", m, 40, 90, [40, 50, 60, 70, 80, 90])]):
    cx = rx + 60 + j * (cw + 60)
    series = [("", d["pass_i"], FAINT, "6 4", 2), ("", d["pass_r"], ORANGE, "6 4", 2),
              ("", d["maj_i"], FAINT, None, 2.4), ("", d["maj_r"], ORANGE, None, 2.4)]
    P.append(linechart(cx, ty + 120, cw - 20, 290, K, series, lo, hi_, ticks, title=name, lab_end=False))
P.append(text(rx + 60, ty + 456, "K：1、4、8、16、32、64", 12.5, fill=MUTED))
lx = rx + 280
for k, (lab, col, dash) in enumerate([("Instruct", FAINT, None), ("RL", ORANGE, None)]):
    P.append(line(lx + k * 150, ty + 452, lx + 30 + k * 150, ty + 452, col, 2.6))
    P.append(text(lx + 38 + k * 150, ty + 457, lab, 12.5, weight=700, fill=col if col == ORANGE else MUTED))
P.append(text(lx + 300, ty + 457, "实线 Maj@K · 虚线 Pass@K", 12.5, fill=MUTED))
P.append(text(rx + 24, ty + 484, "MATH：Maj@64 ≈ 59.8 → 60.9，Pass@64 ≈ 87.3 → 86.8；GSM8K 上 RL 的 Pass@K 在 K ≥ 8 时反而略低", 13, weight=600))

# bottom: interpretation
by = ty + 520
bh = H - 50 - by
half = (W - 120 - 20) / 2
P.append(rect(60, by, half, bh, ORANGE_LL, ORANGE, 1.2, 12))
P.append(text(84, by + 32, "论文的解释（§5.2.2）", 16, weight=800, fill=ORANGE))
P.append(text(84, by + 62, ["RL 让输出分布更稳：本来就在 Top-K 里的正确答案被推到前面，",
                            "Maj@K 和 Top-1 上涨；但 K 个里至少一个对的比例几乎不变，",
                            "说明没有明显扩展模型的根本能力，更像是在修正 SFT 后的“对齐不足”。"], 14, lh=1.6))
x2 = 60 + half + 20
P.append(rect(x2, by, half, bh, PANEL, LINE, 1.2, 12))
P.append(text(x2 + 24, by + 32, "作者给的下一步（§5.2.3）", 16, weight=800))
P.append(text(x2 + 24, by + 62, ["· 数据源：用 SFT 以外的题、树搜索等更强的采样，提高探索效率；",
                                 "· 算法：奖励信号不总可靠（PRM800K 约 20% 标注有误），要对噪声鲁棒；",
                                 "· 奖励函数：奖励模型要泛化到域外、表达不确定性，并高效构建过程奖励模型。"], 14, lh=1.6))

P.append(footer(7))
render("07-results-and-why", "".join(P))
