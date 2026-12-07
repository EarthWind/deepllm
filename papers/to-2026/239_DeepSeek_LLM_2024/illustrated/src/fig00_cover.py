"""00 · 封面：一句话贡献 + “超参数 → 模型规模表示 → 最优分配 → 数据质量”四步作为视觉锚点"""
from lib import *

P = []
# ---------------- left: title block ----------------
P.append(text(60, 92, "论文方法图解 · 共 8 张", 17, fill=MUTED, weight=700))
P.append(text(60, 152, "DeepSeek LLM", 46, weight=800))
P.append(text(60, 210, "先重新拟合规模规律，再训练 7B 与 67B", 27, weight=600))
P.append(text(60, 244, "DeepSeek-AI · arXiv 2024-01-05（v1）· Scaling Open-Source Language Models with Longtermism", 13.5, fill=MUTED))

P.append(rect(60, 272, 660, 196, PANEL, LINE, 1.4, 12))
P.append(text(84, 306, "一句话", 15, weight=700))
P.append(text(84, 342, ["模型结构几乎照搬 LLaMA，真正的贡献在第 3 节：先拟合**学习率与 batch**",
                        "随算力的幂律，再用**非嵌入 FLOPs/token M** 代替参数量，用 IsoFLOP",
                        "求出**模型/数据最优分配**，并发现**数据质量越高，算力越该给模型**。",
                        "按这套规律训练的 67B（2T token）在代码、数学、中文上超过",
                        "LLaMA-2 70B；SFT + DPO 后 MT-Bench 8.76，高于 GPT-3.5。"], 16.5, lh=1.6))

P.append(text(60, 500, "目录", 15, weight=700, fill=MUTED))
toc = ["01 方法总览：数据 → 缩放律 → 训练 → 对齐", "02 架构与 multi-step 学习率",
       "03 超参数缩放律：η 与 B 随算力变化", "04 用 M 代替 N：模型规模怎么量",
       "05 IsoFLOP：最优模型/数据分配", "06 数据质量改变分配指数",
       "07 对齐与评测：SFT、DPO、新题检验"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 340, 528 + row * 26, t, 14.5))

# ---------------- right: four questions -> four answers ----------------
rx, ry, rw, rh = 770, 60, 770, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "第 3 节的主线：扩大规模之前，先确认往哪个方向扩", 18, weight=700))
P.append(text(rx + 24, ry + 64, "灰 = 前人留下的问题；蓝 = DeepSeek 的做法；橙 = 拟合出的结论", 13.5, fill=MUTED))

steps = [
    ("超参数怎么随算力变？", "前人多凭经验，缩放律实验未交代调参",
     "η_{opt} = 0.3118·C^{−0.125}", "B_{opt} = 0.2920·C^{0.3271}"),
    ("模型规模用什么量？", "6N 忽略注意力计算，小模型误差达 50%",
     "M = 72·n·d^{2} + 12·n·d·l_{seq}", "C = M·D，含注意力、去掉词表"),
    ("算力该怎么分？", "Kaplan a = 0.73，Chinchilla a = 0.49",
     "M_{opt} ∝ C^{0.5243}", "D_{opt} ∝ C^{0.4757}"),
    ("为什么前人结论不同？", "同一方法，换数据结果就变",
     "数据越好，a 越大", "0.450 → 0.524 → 0.578"),
]
by = ry + 90
bh = 96
for i, (q, old, f1, f2) in enumerate(steps):
    y = by + i * (bh + 12)
    P.append(rect(rx + 30, y, 300, bh, PANEL, LINE, 1.3, 10))
    P.append(step_badge(rx + 58, y + 30, i + 1, MUTED, 13))
    P.append(text(rx + 80, y + 36, q, 16.5, weight=700))
    P.append(text(rx + 50, y + 70, old, 13, fill=MUTED))
    P.append(arrow(rx + 336, y + bh / 2, rx + 368, y + bh / 2, INK, 1.8))
    P.append(rect(rx + 374, y, 366, bh, ORANGE_LL, ORANGE, 1.6, 10))
    P.append(text(rx + 396, y + 40, f1, 19, family=MATH, weight=700, fill=ORANGE))
    P.append(text(rx + 396, y + 74, f2, 15.5, family=MATH, fill=INK))

P.append(rect(rx + 24, ry + 534, rw - 48, 64, BLUE_LL, BLUE, 1.2, 10))
P.append(text(rx + 44, ry + 573, "用最大 3e20 FLOPs 的小实验，准确预测了约 1000 倍算力的 7B / 67B 的 loss", 15.5,
              weight=700, fill=BLUE))

# ---------------- bottom stat cards ----------------
cy = 716
stats = [("0.5243", "模型规模指数 a", "M_{opt} ∝ C^{a}；Chinchilla 为 0.49", ORANGE),
         ("±50%", "6N 的最大误差", "8 层 512 宽：6N₁/M = 0.43，6N₂/M = 1.32", ORANGE),
         ("63.4 / 42.7", "67B Base：GSM8K / HumanEval", "LLaMA-2 70B：58.4 / 28.7", BLUE),
         ("8.76", "67B Chat DPO：MT-Bench", "GPT-3.5-turbo 8.39；GPT-4 9.26", BLUE)]
cw = (W - 120 - 3 * 20) / 4
for i, (big, lab, sub, col) in enumerate(stats):
    x = 60 + i * (cw + 20)
    P.append(rect(x, cy, cw, 124, "#FFFFFF", LINE, 1.2, 12))
    P.append(text(x + 22, cy + 52, big, 34, weight=800, fill=col))
    P.append(text(x + 22, cy + 84, lab, 15, weight=600))
    P.append(text(x + 22, cy + 110, sub, 13, fill=MUTED))

P.append(text(60, H - 22, SOURCE, 13, fill=FAINT))
P.append(text(W - 60, H - 22, f"00 / {TOTAL_PAGES:02d}", 15, fill=MUTED, weight=600, anchor="end"))
render("00-cover", "".join(P))
