"""00 · 封面：一句话贡献 + 三阶段流水线缩略 + 关键数字"""
from lib import *

P = []
P.append(text(60, 92, "论文方法图解 · 共 8 张", 17, fill=MUTED, weight=700))
P.append(text(60, 150, "DeepSeekMath", 48, weight=800))
P.append(tag(472, 116, "数学网页挖掘 + GRPO", fill=ORANGE, size=16, h=30, pad=12))
P.append(text(60, 204, "7B 开源模型第一次在 MATH 上不靠工具、不投票越过 50%", 23, weight=600))
P.append(text(60, 238, "Zhihong Shao、Peiyi Wang、Qihao Zhu 等 · DeepSeek-AI / 清华大学 / 北京大学", 13.5, fill=MUTED))
P.append(text(60, 258, "arXiv:2402.03300（首次公开 2024-02-05，本图解依据 v3，2024-04-27）", 13.5, fill=MUTED))

P.append(rect(60, 282, 660, 222, PANEL, LINE, 1.4, 12))
P.append(text(84, 316, "一句话", 15, weight=700))
P.append(text(84, 352, ["从 Common Crawl 迭代挖出 **120B token 数学网页**，",
                        "在 **代码模型** DeepSeek-Coder-Base-v1.5 7B 上继续训练 500B token，",
                        "再用 776K 条 CoT / PoT / 工具式样本做 SFT，",
                        "最后用 **GRPO**（拿同题一组回答的平均分当基线、去掉 critic 的 PPO）",
                        "做强化学习：MATH 从 46.8% 升到 51.7%。"], 16.5, lh=1.6))

P.append(text(60, 536, "目录", 15, weight=700, fill=MUTED))
toc = ["01 方法总览：三个模型、三个阶段", "02 数据：迭代挖掘 120B 数学网页",
       "03 代码先行，arXiv 无效", "04 从 PPO 到 GRPO：去掉价值模型",
       "05 组相对优势：结果监督与过程监督", "06 统一范式：数据源 × 奖励 × 梯度系数",
       "07 结果，以及 RL 到底改变了什么"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 340, 564 + row * 26, t, 14.5))

# ---------------- right: pipeline miniature ----------------
rx, ry, rw, rh = 770, 60, 770, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "三个阶段、三个 7B 模型", 18, weight=700))
P.append(text(rx + 24, ry + 64, "蓝 = 数据与预训练；橙 = GRPO 强化学习；灰 = 起点与对照", 13.5, fill=MUTED))

sx = rx + 40
sw_ = rw - 80
stages = [
    ("DeepSeek-Coder-Base-v1.5 7B", "代码模型（取学习率衰减前的检查点）", PANEL2, LINE, INK, None),
    ("DeepSeekMath-Base 7B", "继续预训练 500B token，其中 56% 来自 DeepSeekMath Corpus", BLUE_LL, BLUE, BLUE, "MATH 36.2"),
    ("DeepSeekMath-Instruct 7B", "776K 条中英文 SFT：CoT + PoT + 工具集成推理", "#FFFFFF", INK, INK, "MATH 46.8"),
    ("DeepSeekMath-RL 7B", "GRPO，只用约 144K 道 GSM8K / MATH 类 CoT 题", ORANGE_LL, ORANGE, ORANGE, "MATH 51.7"),
]
for k, (name, sub, f, s, c, score) in enumerate(stages):
    y = ry + 92 + k * 120
    P.append(rect(sx, y, sw_, 84, f, s, 1.8 if k else 1.2, 12))
    P.append(text(sx + 22, y + 36, name, 19, weight=800, fill=c))
    P.append(text(sx + 22, y + 64, sub, 14, fill=MUTED))
    if score:
        P.append(text(sx + sw_ - 22, y + 50, score, 22, weight=800, fill=c, anchor="end"))
    if k < 3:
        P.append(arrow(sx + 60, y + 86, sx + 60, y + 116, INK, 2))
P.append(text(sx + 84, ry + 92 + 106, "+ 数学网页 / 代码 / arXiv / 通用文本", 13, fill=BLUE, weight=600))
P.append(text(sx + 84, ry + 92 + 226, "+ 监督微调", 13, fill=INK, weight=600))
P.append(text(sx + 84, ry + 92 + 346, "+ GRPO（每题采 64 个回答）", 13, fill=ORANGE, weight=600))
P.append(text(rx + 24, ry + rh - 22, "MATH 分数：Base 为少样本 CoT；Instruct / RL 为 CoT Top-1，不用工具，不投票（表 2、表 5）", 13, fill=MUTED))

# ---------------- bottom stat cards ----------------
cy = 716
stats = [("120B", "数学网页 token", "35.5M 网页，fastText 迭代 4 轮（§2.1）", BLUE),
         ("64.2 / 36.2", "Base 的 GSM8K / MATH", "超过 Minerva 540B 的 58.8 / 33.6（表 2）", BLUE),
         ("51.7%", "RL 的 MATH Top-1", "不用工具不投票；64 路自洽 60.9%", ORANGE),
         ("0 个", "GRPO 的价值模型", "基线 = 同题 G 个回答的平均奖励", ORANGE)]
cw = (W - 120 - 3 * 20) / 4
for i, (big, lab, sub, col) in enumerate(stats):
    x = 60 + i * (cw + 20)
    P.append(rect(x, cy, cw, 124, "#FFFFFF", LINE, 1.2, 12))
    P.append(text(x + 22, cy + 52, big, 30, weight=800, fill=col))
    P.append(text(x + 22, cy + 84, lab, 15, weight=600))
    P.append(text(x + 22, cy + 110, sub, 13, fill=MUTED))

P.append(text(60, H - 22, SOURCE, 13, fill=FAINT))
P.append(text(W - 60, H - 22, f"00 / {TOTAL_PAGES:02d}", 15, fill=MUTED, weight=600, anchor="end"))
render("00-cover", "".join(P))
