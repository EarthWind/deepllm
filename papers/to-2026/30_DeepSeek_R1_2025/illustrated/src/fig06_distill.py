"""06 · 蒸馏（§2.4、§3.2 表 5、§4.1 表 6）：800k 样本只做 SFT；蒸馏 vs 小模型直接 RL"""
from lib import *

P = []
P.append(header("蒸馏：同一份 800k 样本只做 SFT，小模型的推理能力就上来了",
                "蓝 = 蒸馏模型；灰 = 参照模型；橙 = 在小模型上直接做大规模 RL。所有分数取自表 5、表 6",
                6, "推理能力迁移 · §2.4 / §4.1"))

# ---------------- left: table 5 bars ----------------
lx, ly, lw, lh = 60, 180, 960, 560
P.append(rect(lx, ly, lw, lh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 24, ly + 34, "① 表 5：AIME 2024 pass@1（%）", 17, weight=700))
P.append(text(lx + 24, ly + 58, "底座：Qwen2.5-Math-1.5B / Qwen2.5-Math-7B / Qwen2.5-14B / Qwen2.5-32B / Llama-3.1-8B / Llama-3.3-70B-Instruct", 13, fill=MUTED))
rows = [("GPT-4o-0513", 9.3, 0), ("Claude-3.5-Sonnet", 16.0, 0), ("QwQ-32B-Preview", 50.0, 0), ("o1-mini", 63.6, 0),
        ("Distill-Qwen-1.5B", 28.9, 1), ("Distill-Qwen-7B", 55.5, 1), ("Distill-Llama-8B", 50.4, 1),
        ("Distill-Qwen-14B", 69.7, 1), ("Distill-Llama-70B", 70.0, 1), ("Distill-Qwen-32B", 72.6, 1)]
bx0, bw0 = lx + 210, 640
for i, (name, v, d) in enumerate(rows):
    y = ly + 80 + i * 39 + (14 if d else 0)
    col, fl = (BLUE, BLUE_L) if d else (MUTED, PANEL2)
    P.append(text(bx0 - 14, y + 21, name, 14, weight=700 if d else 400, fill=BLUE if d else INK, anchor="end"))
    w = bw0 * v / 80
    P.append(rect(bx0, y + 4, w, 26, fl, col, 1.2, 4))
    P.append(text(bx0 + w + 8, y + 23, f"{v:.1f}", 14, weight=700, fill=col))
P.append(line(bx0, ly + 80 + 4 * 39 + 6, bx0 + bw0 + 60, ly + 80 + 4 * 39 + 6, LINE, 1, dash="4 4"))
xo = bx0 + bw0 * 63.6 / 80
P.append(line(xo, ly + 80, xo, ly + 80 + 10 * 39 + 14, FAINT, 1.2, dash="5 4"))
P.append(text(xo + 6, ly + 80 + 10 * 39 + 30, "o1-mini 63.6", 12.5, fill=MUTED))
P.append(text(lx + 24, ly + lh - 24, "Distill-Qwen-7B（55.5）已超过 QwQ-32B-Preview（50.0）；14B 及以上超过 o1-mini（63.6）", 13.5, weight=700, fill=BLUE))

# ---------------- right: table 6 ----------------
rx = lx + lw + 20
rw = W - 60 - rx
P.append(rect(rx, ly, rw, lh, BLUE_LL, BLUE, 1.6, 12))
P.append(text(rx + 24, ly + 34, "② 表 6：同一个 Qwen-32B 底座，两条路", 17, weight=700, fill=BLUE))
cols = ["", "AIME", "MATH", "GPQA", "LCB"]
xs = [rx + 24, rx + 228, rx + 296, rx + 368, rx + 436]
P.append(rect(rx + 16, ly + 56, rw - 32, 32, "#FFFFFF", "none", 0, 6))
for x, c in zip(xs, cols):
    P.append(text(x, ly + 78, c, 13.5, weight=700, fill=MUTED))
t6 = [("QwQ-32B-Preview", ["50.0", "90.6", "54.5", "41.9"], MUTED, "参照"),
      ("R1-Zero-Qwen-32B", ["47.0", "91.6", "55.0", "40.2"], ORANGE, "大规模 RL，超过 10K 步"),
      ("R1-Distill-Qwen-32B", ["72.6", "94.3", "62.1", "57.2"], BLUE, "只做 SFT（蒸馏 R1）")]
for j, (name, vals, col, note) in enumerate(t6):
    y = ly + 128 + j * 70
    P.append(text(xs[0], y, name, 14.5, weight=700, fill=col if col != MUTED else INK))
    P.append(text(xs[0], y + 22, note, 12.5, fill=MUTED))
    for x, v in zip(xs[1:], vals):
        P.append(text(x, y, v, 14.5, weight=700 if col == BLUE else 400, fill=col if col != MUTED else INK))
P.append(text(rx + 24, ly + 346, "AIME = pass@1；LCB = LiveCodeBench", 12.5, fill=MUTED))
P.append(rect(rx + 16, ly + 364, rw - 32, 170, "#FFFFFF", BLUE, 1.2, 8))
P.append(text(rx + 32, ly + 394, ["**结论 1**：把大模型蒸馏给小模型，效果远好于", "在小模型上做大规模 RL（后者算力还更贵）",
                                   "**结论 2**：蒸馏经济有效，但要突破智能边界，", "仍需更强的底座和更大规模的 RL"], 14, lh=1.65))

# ---------------- bottom note ----------------
by = ly + lh + 22
P.append(rect(60, by, W - 120, 84, PANEL2, LINE, 1.2, 12))
P.append(text(84, by + 32, "怎么做的", 17, weight=800))
P.append(text(84, by + 64, ["用第 05 张阶段 3 整理出的约 800k 样本，直接微调 6 个开源模型；**只做 SFT，不加 RL**。论文说加 RL 还能明显提升，但这里只想证明蒸馏本身有效，RL 留给社区"], 14.5, lh=1.6))

P.append(footer(6))
render("06-distillation", "".join(P))
