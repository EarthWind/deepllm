"""00 · 封面：一句话贡献 + 三条线（R1-Zero / R1 / Distill）作为视觉锚点"""
from lib import *

P = []
# ---------------- left: title block ----------------
P.append(text(60, 92, "论文方法图解 · 共 8 张", 17, fill=MUTED, weight=700))
P.append(text(60, 152, "DeepSeek-R1", 46, weight=800))
P.append(text(60, 210, "只给对错奖励，模型自己学会了想更久", 27, weight=600))
P.append(text(60, 244, "DeepSeek-AI · arXiv 2025-01-22（v1）· Incentivizing Reasoning Capability in LLMs via RL", 13.5, fill=MUTED))

P.append(rect(60, 272, 660, 196, PANEL, LINE, 1.4, 12))
P.append(text(84, 306, "一句话", 15, weight=700))
P.append(text(84, 342, ["从 DeepSeek-V3-Base 出发，不做 SFT，直接用 **GRPO + 规则奖励** 做大规模 RL，",
                        "得到 R1-Zero：AIME 2024 pass@1 从 15.6% 涨到 71.0%，回答越来越长，",
                        "还出现了反思与“aha moment”。再加数千条冷启动数据和四阶段流水线，",
                        "修好可读性与语言混杂，得到 R1，推理与 OpenAI-o1-1217 相当。",
                        "最后用 R1 生成的 800k 条数据，把推理能力蒸馏进 6 个小模型。"], 16.5, lh=1.6))

P.append(text(60, 500, "目录", 15, weight=700, fill=MUTED))
toc = ["01 方法总览：三条线", "02 GRPO：组内比较，去掉 critic",
       "03 奖励与模板：只认对错和格式", "04 R1-Zero 的自我进化",
       "05 R1 的四阶段流水线", "06 蒸馏：大模型找到的路，小模型直接学",
       "07 结果与失败尝试"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 340, 528 + row * 26, t, 14.5))

# ---------------- right: three lines ----------------
rx, ry, rw, rh = 770, 60, 770, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "一篇论文，三个模型（§2）", 18, weight=700))
P.append(text(rx + 24, ry + 64, "橙 = 强化学习；蓝 = 监督数据 / 蒸馏；灰 = 起点", 13.5, fill=MUTED))

lines_ = [
    ("R1-Zero", ["V3-Base", "直接 RL"], "纯 RL，不要任何 SFT 数据（§2.2）", ORANGE, ORANGE_LL,
     ["GRPO + 准确性奖励 + 格式奖励，模板只规定 <think> 结构",
      "AIME 2024：15.6% → 71.0%，多数投票 cons@64 86.7%",
      "问题：可读性差、中英混杂"]),
    ("R1", ["V3-Base", "冷启动 + 4 阶段"], "冷启动 SFT ⇄ RL 交替（§2.3）", ORANGE, ORANGE_LL,
     ["数千条长 CoT 冷启动 → 推理 RL → 800k 条 SFT → 全场景 RL",
      "AIME 2024 79.8%（o1-1217：79.2%），MATH-500 97.3%",
      "Codeforces 2029 分，超过 96.3% 的人类选手"]),
    ("Distill", ["Qwen2.5 / Llama3", "1.5B – 70B"], "只做 SFT 的蒸馏（§2.4）", BLUE, BLUE_LL,
     ["用 R1 生成的 800k 条样本直接微调 6 个开源小模型",
      "Distill-Qwen-32B：AIME 72.6%、MATH-500 94.3%",
      "同尺寸上直接 RL 只有 47.0%（§4.1）"]),
]
py = ry + 90
for i, (k, prob, sol, col, fl, items) in enumerate(lines_):
    y = py + i * 172
    P.append(rect(rx + 24, y, 200, 152, PANEL2, LINE, 1.2, 10))
    P.append(text(rx + 40, y + 36, k, 20, weight=800, fill=col))
    P.append(text(rx + 40, y + 72, prob, 14.5, fill=INK, lh=1.5))
    P.append(arrow(rx + 228, y + 76, rx + 262, y + 76, col, 1.8))
    P.append(rect(rx + 266, y, rw - 290, 152, fl, col, 1.6, 10))
    P.append(text(rx + 286, y + 34, sol, 17, weight=800, fill=col))
    for j, it in enumerate(items):
        P.append(text(rx + 286, y + 68 + j * 28, "· " + it, 14.5))

# ---------------- bottom stat cards ----------------
cy = 716
stats = [("15.6 → 71.0%", "R1-Zero 的 AIME 2024 pass@1", "纯 RL，无 SFT；cons@64 达 86.7%", ORANGE),
         ("79.8%", "R1 的 AIME 2024 pass@1", "OpenAI-o1-1217：79.2%（表 4）", ORANGE),
         ("800k", "SFT / 蒸馏样本", "约 600k 推理 + 约 200k 非推理", BLUE),
         ("6 个", "开源蒸馏模型", "Qwen2.5 1.5B–32B · Llama 8B / 70B", BLUE)]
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
