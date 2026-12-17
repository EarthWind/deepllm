"""05 · 效果：实验设置（§4.1）、通用基准（表 1）、AIME（表 3）"""
from lib import *

P = []
P.append(header("效果：同样数据训到收敛，稀疏的 NSA 平均分不低于全注意力",
                 "27B MoE（3B 激活），全注意力与 NSA 走同一套预训练、长上下文适配流程；表 1 是预训练后的基座，表 3 是用 DeepSeek-R1 蒸馏后的推理版",
                 5, "05 · 通用能力与推理"))
TOP = 176

# ---------------- table 1 ----------------
LW = 900
P.append(rect(60, TOP, LW, 548, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, TOP + 32, "通用基准（表 1）", 17, weight=800))
P.append(legend(80, TOP + 58, [(FAINT, FAINT, "全注意力"), (BLUE, BLUE, "NSA")], 13))
rows = [("知识", "MMLU（5-shot）", 0.567, 0.565), ("知识", "MMLU-PRO（5-shot）", 0.279, 0.286), ("知识", "CMMLU（5-shot）", 0.576, 0.587),
        ("推理", "BBH（3-shot）", 0.497, 0.521), ("推理", "GSM8K（8-shot）", 0.486, 0.520), ("推理", "MATH（4-shot）", 0.263, 0.264),
        ("推理", "DROP（1-shot F1）", 0.503, 0.545), ("代码", "MBPP（3-shot）", 0.482, 0.466), ("代码", "HumanEval（0-shot）", 0.335, 0.348),
        ("", "平均", 0.443, 0.456)]
lx, bx, bw = 80, 300, 460
yy = TOP + 84
last = None
for grp, name, fa, ns in rows:
    if grp != last:
        if grp:
            P.append(text(lx, yy + 12, grp, 12, fill=MUTED, weight=700))
        yy += 18 if grp else 8
        last = grp
    avg = name == "平均"
    P.append(text(lx + 10, yy + 20, name, 13.5, weight=800 if avg else 400))
    P.append(hbar(bx, yy + 5, bw, 11, fa / 0.7, FAINT, f"{fa:.3f}", 11.5, MUTED, 400))
    P.append(hbar(bx, yy + 18, bw, 11, ns / 0.7, BLUE, f"{ns:.3f}", 11.5, BLUE))
    d = ns - fa
    P.append(text(bx + bw + 88, yy + 23, f"{d:+.3f}", 13, weight=800, fill=BLUE if d > 0 else ORANGE, anchor="end"))
    yy += 34
P.append(text(bx + bw + 88, TOP + 84, "NSA − 全", 11.5, fill=MUTED, anchor="end"))
P.append(text(80, TOP + 530, "9 项里 7 项更好；涨得最多的是 DROP（+0.042）、GSM8K（+0.034）；MMLU、MBPP 小幅落后", 12.5, fill=INK))

# ---------------- table 3 ----------------
RX = 60 + LW + 18
RW = W - 60 - RX
P.append(rect(RX, TOP, RW, 272, "#FFFFFF", LINE, 1.2, 12))
P.append(text(RX + 20, TOP + 32, "AIME 24（表 3）", 17, weight=800))
P.append(text(RX + 20, TOP + 54, "R1 蒸馏 SFT：10B token、32k 长度的数学推理轨迹；每题采 16 次取平均", 12, fill=MUTED))
for i, (lim, fa, ns) in enumerate([("生成上限 8k", 0.046, 0.121), ("生成上限 16k", 0.092, 0.146)]):
    y = TOP + 84 + i * 74
    P.append(text(RX + 20, y + 14, lim, 13.5, weight=700))
    P.append(hbar(RX + 140, y, RW - 260, 18, fa / 0.16, FAINT, f"{fa:.3f} 全注意力-R", 12, MUTED, 400))
    P.append(hbar(RX + 140, y + 24, RW - 260, 18, ns / 0.16, BLUE, f"{ns:.3f} NSA-R", 12, BLUE))
P.append(text(RX + 20, TOP + 226, wrap("两个长度都更好（+0.075、+0.054）。绝对分数很低（3B 激活）；8k 下全注意力只有 4.6%，差距可能部分来自谁能在 8k 内写完推理，论文没有拆开分析。", RW - 40, 12), 12, lh=1.4, fill=INK))

# ---------------- setup ----------------
sy = TOP + 290
P.append(rect(RX, sy, RW, 258, PANEL, LINE, 1.2, 12))
P.append(text(RX + 20, sy + 32, "实验设置（§4.1）", 17, weight=800))
kv = [("模型", "27B 总参数，3B 激活；30 层，隐藏维度 2560"),
      ("注意力", "GQA 4 组共 64 头；d_{q} = d_{k} = 192，d_{v} = 128"),
      ("MoE", "DeepSeekMoE：72 路由 + 2 共享专家，选 6 个；第 1 层用 SwiGLU MLP"),
      ("预训练", "8k 长度；§4.1 写 270B token，引言写 260B，两处不一致"),
      ("长上下文", "32k 长度继续训练 + SFT，用 YaRN；两边都训到完全收敛")]
for i, (a, b) in enumerate(kv):
    y = sy + 62 + i * 32
    P.append(text(RX + 20, y, a, 13, weight=700, fill=MUTED))
    P.append(text(RX + 100, y, wrap(b, RW - 120, 12.5), 12.5))

P.append(rect(60, TOP + 566, W - 120, 108, BLUE_LL, BLUE_L, 1.2, 12))
P.append(text(84, TOP + 594, "怎样读这些数字", 15, weight=800))
svg, _ = bullets(84, TOP + 618, [
    "同一个模型规模、各训一次，没有误差范围；平均 +0.013 的差距不大，结论是“不输”，“全面更好”说得过头",
    "论文的解释是稀疏迫使模型聚焦重要信息、过滤噪声，这个解释没有直接验证；预训练 loss（图 4）NSA 一直更低，这一点和分数方向一致",
    "推理时稀疏的方法（H2O、Quest 等）在短样本上等于全注意力，又不支持训练，所以表 1、表 3 只和全注意力比",
], W - 170, 12.5, 1.35, 2)
P.append(svg)
P.append(footer(5))
render("05-quality", "".join(P))
