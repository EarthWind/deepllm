"""08 · 最终配方与五种规模（§3.7）"""
from lib import *

P = []
P.append(header("最终 T5：把研究结论合起来，再放大到 110 亿参数、约 1 万亿 token",
                "相对基线的改动；未提到的设置（AdaFactor、学习率、dropout、词表等）都与基线相同（§3.7）",
                8, "§3.7 合在一起"))

y0 = 176
# ---------------- left: recipe changes ----------------
lw = 720
P.append(rect(60, y0, lw, 674, "#FFFFFF", LINE, 1.4, 14))
P.append(text(84, y0 + 36, "从基线到 T5：六处改动", 17, weight=700))
P.append(text(84, y0 + 58, "左 = 基线（蓝），右 = 最终 T5（橙）", 12.5, fill=MUTED))
rows = [("预训练目标", "i.i.d. 破坏 15%", "span corruption：平均长度 3，破坏 15%",
         "§3.3.4：略好，目标更短更省算力"),
        ("训练量", "2^{19} 步 × 128 条 ≈ 34B token", "10^{6} 步 × 2^{11} 条 × 512 ≈ 1T token",
         "约 32 倍；C4 足够大，不必重复数据"),
        ("预训练方式", "只用无监督任务", "多任务混合预训练，再逐任务微调",
         "无标注数据的“人为规模”随模型变大"),
        ("GLUE / SGLUE 微调", "整个基准拼成一个任务", "每个子任务单独微调",
         "批量降到 8 条，每 1,000 步存一次"),
        ("解码", "贪心", "WMT 与 CNN/DM 用 beam 4，长度惩罚 α = 0.6",
         "长输出任务受益"),
        ("报告", "验证集", "测试集（SQuAD 仍用验证集）",
         "GLUE / SuperGLUE 提交官方服务器")]
for i, (k, a, b_, why) in enumerate(rows):
    y = y0 + 78 + i * 96
    P.append(rect(72, y, lw - 24, 88, PANEL if i % 2 == 0 else "#FFFFFF", "none", 0, 8))
    P.append(step_badge(98, y + 26, i + 1, ORANGE, 12))
    P.append(text(118, y + 31, k, 14.5, weight=700))
    P.append(rect(118, y + 44, 196, 32, BLUE_LL, BLUE_L, 1, 6))
    P.append(ctext(216, y + 60, a, 11.5, fill=BLUE, weight=600))
    P.append(arrow(318, y + 60, 338, y + 60, ORANGE, 1.8))
    P.append(rect(342, y + 44, 350, 32, ORANGE_LL, ORANGE_L, 1, 6))
    P.append(ctext(517, y + 60, b_, 11.5, fill=ORANGE, weight=700))
    P.append(text(lw + 36, y + 31, why, 11.5, fill=MUTED, anchor="end"))

# ---------------- right top: model sizes ----------------
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(rect(rx, y0, rw, 400, ORANGE_LL, ORANGE, 1.5, 14))
P.append(text(rx + 22, y0 + 36, "五种规模（编解码各自的层数）", 17, weight=700, fill=ORANGE))
hdr = ["", "参数", "层数", "d_{model}", "d_{ff}", "头数", "d_{kv}"]
cx = [rx + 22, rx + 200, rx + 290, rx + 380, rx + 480, rx + 580, rx + 660]
for c, h in zip(cx, hdr):
    P.append(text(c, y0 + 76, h, 12.5, weight=700, fill=MUTED))
sizes = [("T5-Small", "6000 万", "6", "512", "2,048", "8", "64"),
         ("T5-Base", "2.2 亿", "12", "768", "3,072", "12", "64"),
         ("T5-Large", "7.7 亿", "24", "1,024", "4,096", "16", "64"),
         ("T5-3B", "28 亿", "24", "1,024", "16,384", "32", "128"),
         ("T5-11B", "110 亿", "24", "1,024", "65,536", "128", "128")]
for i, row in enumerate(sizes):
    y = y0 + 90 + i * 46
    big = i >= 3
    P.append(rect(rx + 12, y, rw - 24, 38, "#FFFFFF", "none", 0, 6))
    for j, (c, v) in enumerate(zip(cx, row)):
        hl = big and j in (4, 5, 6)
        P.append(text(c, y + 25, v, 13.5, weight=700 if (j == 0 or hl) else 400, fill=ORANGE if hl else INK))
P.append(text(rx + 22, y0 + 346, ["Small、Large 未注明的 d_{kv} 按 64 记（Large 原文给出 64）。3B / 11B 只加大 d_{ff}、", "头数与 d_{kv}：TPU 最擅长 FFN 这类大矩阵乘法。"],
              12, fill=MUTED, lh=1.5))

# ---------------- right bottom: unlabeled mixing sizes ----------------
by = y0 + 420
P.append(rect(rx, by, rw, 254, "#FFFFFF", LINE, 1.4, 14))
P.append(text(rx + 22, by + 34, "多任务预训练里，无标注数据记作多少条？", 16, weight=700))
P.append(text(rx + 22, by + 56, "按样本数比例混合时给 C4 的“人为数据集大小”；模型越大，无标注占比越高", 12, fill=MUTED))
art = [("Small", 0.71), ("Base", 2.62), ("Large", 8.66), ("3B", 33.5), ("11B", 133.0)]
import math
for i, (nm, v) in enumerate(art):
    y = by + 72 + i * 30
    wbar = (rw - 250) * math.log10(v * 1e6 / 5e5) / math.log10(133e6 / 5e5)
    P.append(text(rx + 22, y + 17, nm, 13, weight=700))
    P.append(rect(rx + 90, y + 5, wbar, 16, mix(ORANGE_L, ORANGE, i / 4), "none", 0, 3))
    lab = f"{v * 1e6:,.0f}"
    P.append(text(rx + 98 + wbar, y + 18, lab, 12, weight=700))
P.append(text(rx + 22, by + 238, "对数刻度。WMT En-Fr、En-De 在预训练混合里的有效大小都封顶为 100 万条。", 11.5, fill=MUTED))

P.append(footer(8))
render("08-final-recipe", "".join(P))
