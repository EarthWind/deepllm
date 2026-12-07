"""00 · 封面：一句话贡献 + “LN 位置 → 隐状态尺度 → 梯度尺度 → warm-up”因果链作为视觉锚点"""
from lib import *

P = []
# ---------------- left: title block ----------------
P.append(text(60, 92, "论文方法图解 · 共 8 张", 17, fill=MUTED, weight=700))
P.append(text(60, 152, "Pre-LN 分析", 46, weight=800))
P.append(text(60, 210, "LayerNorm 放在哪里，决定了要不要 warm-up", 27, weight=600))
P.append(text(60, 244, "Xiong et al. · 中科院计算所 / 北大 / 微软亚研 · ICML 2020 · arXiv 2020-02-12", 13.5, fill=MUTED))

P.append(rect(60, 272, 660, 196, PANEL, LINE, 1.4, 12))
P.append(text(84, 306, "一句话", 15, weight=700))
P.append(text(84, 342, ["原始 Transformer 的 **Post-LN** 把 LayerNorm 放在残差相加之后，",
                        "初始化时输出层附近的梯度很大，必须先用 **warm-up** 小步走。",
                        "**Pre-LN** 把 LN 放进残差分支，最后一层的梯度被额外除以 √L，",
                        "于是可以**去掉 warm-up**：翻译效果持平、BERT 预训练快约 40%。",
                        "论文没有发明 Pre-LN，贡献是给出理论解释与实验验证。"], 16.5, lh=1.6))

P.append(text(60, 500, "目录", 15, weight=700, fill=MUTED))
toc = ["01 两种结构：LN 在主干上还是分支里", "02 实验一：Post-LN 离不开 warm-up",
       "03 理论：三个引理串成定理 1", "04 验证：实测与本仓库代码复现",
       "05 实验三：去掉 warm-up 的 Pre-LN", "06 机制：warm-up 在防什么",
       "07 历史：归一化位置的演化"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 340, 528 + row * 26, t, 14.5))

# ---------------- right: causal chain ----------------
rx, ry, rw, rh = 770, 60, 770, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "因果链：LN 的位置怎样一路影响到学习率调度", 18, weight=700))
P.append(text(rx + 24, ry + 64, "灰 = Post-LN；蓝 = Pre-LN；橙 = 起作用的那一环", 13.5, fill=MUTED))

steps = [
    ("LN 放在哪", "x ← LN(x + F(x))", "x ← x + F(LN(x))", False),
    ("最后一个 LN 的输入", "‖x‖^{2} ≈ 1.5d，不随层变", "‖x‖^{2} 随层数 L 线性增长", False),
    ("穿过 LN 的梯度 ×√d/‖x‖", "最后一层 O(d√ln d)", "O(d√(ln d / L))", True),
    ("学习率调度", "必须 warm-up，步数敏感", "第 1 步就用 lr_{max}", False),
]
by = ry + 90
bh = 96
for i, (q, a, b, key) in enumerate(steps):
    y = by + i * (bh + 12)
    P.append(rect(rx + 24, y, 210, bh, ORANGE_LL if key else PANEL, ORANGE if key else LINE, 1.5 if key else 1.2, 10))
    P.append(step_badge(rx + 50, y + bh / 2, i + 1, ORANGE if key else MUTED, 13))
    P.append(text(rx + 72, y + bh / 2 + 6, q if len(q) < 10 else q.split(" ")[0], 15.5, weight=700,
                  fill=ORANGE if key else INK))
    if len(q) >= 10:
        P.append(text(rx + 72, y + bh / 2 + 30, q.split(" ", 1)[1], 13, fill=ORANGE if key else MUTED, weight=600))
    P.append(rect(rx + 250, y, 240, bh, PANEL, LINE, 1.2, 10))
    P.append(text(rx + 266, y + 30, "Post-LN", 13, weight=700, fill=MUTED))
    P.append(text(rx + 266, y + 64, a, 15, fill=INK, weight=600))
    P.append(rect(rx + 506, y, 240, bh, BLUE_LL, BLUE, 1.4, 10))
    P.append(text(rx + 522, y + 30, "Pre-LN", 13, weight=700, fill=BLUE))
    P.append(text(rx + 522, y + 64, b, 15, fill=BLUE, weight=600))
    if i < 3:
        P.append(arrow(rx + 129, y + bh + 1, rx + 129, y + bh + 11, INK, 1.4))

P.append(rect(rx + 24, ry + 534, rw - 48, 64, ORANGE_LL, ORANGE, 1.2, 10))
P.append(text(rx + 44, ry + 573, "核心直觉：LayerNorm 会把梯度除以它输入的尺度", 16, weight=700, fill=ORANGE))

# ---------------- bottom stat cards ----------------
cy = 716
stats = [("8.45 → 34", "Post-LN 无 / 有 warm-up", "IWSLT14 De-En，Adam BLEU", INK),
         ("2.77", "warm-up 只有 500 步", "lr_{max} = 1e-3 时的 BLEU", ORANGE),
         ("9 vs 15", "达到同等效果的 epoch", "Pre-LN 无 warm-up vs Post-LN", BLUE),
         ("≈ 40%", "BERT 预训练提速", "loss 1.69：约 500k vs 700k 步", BLUE)]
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
