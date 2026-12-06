"""04 · 受控对比：哪个预训练目标最稳（§4、Table 1）"""
from lib import *

P = []
P.append(header("受控对比：同样的数据、步数和微调流程，只换预训练目标",
                "base 规模（6+6 层，768 维），书 + 维基数据，训练 1M 步；格子越蓝 = 该列排名越靠前，橙框 = 该列最好（Table 1）",
                4, "§4 目标比较"))

y0 = 176
lw = 1040
cols = ["SQuAD 1.1", "MNLI", "ELI5", "XSum", "ConvAI2", "CNN/DM"]
units = ["F1 ↑", "Acc ↑", "PPL ↓", "PPL ↓", "PPL ↓", "PPL ↓"]
higher = [True, True, False, False, False, False]
rows = [
    ("Language Model", "≈ GPT：BART 的 Decoder 去掉 cross-attn", [76.7, 80.1, 21.40, 7.00, 11.51, 6.56], "base"),
    ("Permuted LM", "≈ XLNet：1/6 词按随机顺序生成", [89.1, 83.7, 24.03, 7.69, 12.23, 6.96], "base"),
    ("Masked LM", "≈ BERT：15% [MASK]，独立预测", [90.0, 83.5, 24.77, 7.87, 12.59, 7.06], "base"),
    ("Multitask Masked LM", "≈ UniLM：随机自注意力遮罩", [89.2, 82.4, 23.73, 7.50, 12.39, 6.74], "base"),
    ("Masked Seq2seq", "≈ MASS：遮 50% 的 span，只预测它", [87.0, 82.1, 23.40, 6.80, 11.43, 6.19], "base"),
    ("BART · Token Masking", "", [90.4, 84.1, 25.05, 7.08, 11.73, 6.10], "bart"),
    ("BART · Token Deletion", "", [90.4, 84.1, 24.61, 6.90, 11.46, 5.87], "bart"),
    ("BART · Text Infilling", "", [90.8, 84.0, 24.26, 6.61, 11.05, 5.83], "hl"),
    ("BART · Document Rotation", "", [77.2, 75.3, 53.69, 17.14, 19.87, 10.59], "bart"),
    ("BART · Sentence Shuffling", "", [85.4, 81.5, 41.87, 10.93, 16.67, 7.89], "bart"),
    ("BART · Infilling + Shuffling", "", [90.8, 83.8, 24.17, 6.62, 11.12, 5.41], "hl"),
]
n = len(rows)
P.append(rect(60, y0, lw, 684, "#FFFFFF", LINE, 1.4, 14))
nx, cx0, cw, rh = 80, 400, 104, 48
for j, (c, u) in enumerate(zip(cols, units)):
    x = cx0 + j * cw + cw / 2
    P.append(text(x, y0 + 32, c, 14, weight=700, anchor="middle"))
    P.append(text(x, y0 + 52, u, 12, fill=MUTED, anchor="middle"))
P.append(text(nx, y0 + 42, "预训练目标", 14, weight=700, fill=MUTED))
P.append(text(nx, y0 + 82, "BERT Base（原论文数字）", 13, fill=MUTED))
for j, v in enumerate([88.5, 84.3, None, None, None, None]):
    P.append(text(cx0 + j * cw + cw / 2, y0 + 82, "—" if v is None else f"{v}", 13.5, fill=MUTED, anchor="middle"))

ranks = []
for j in range(6):
    vals = [r[2][j] for r in rows]
    order = sorted(range(n), key=lambda i: -vals[i] if higher[j] else vals[i])
    rk = [0] * n
    for pos, i in enumerate(order):
        rk[i] = pos
    ranks.append(rk)
gy = y0 + 100
for i, (nm, sub, vals, kind) in enumerate(rows):
    y = gy + i * rh + (30 if kind != "base" else 0)
    if i == 5:
        P.append(line(nx, y - 4, cx0 + 6 * cw, y - 4, LINE, 1.4, dash="5 4"))
        P.append(text(nx, y - 12, "BART 框架内的五种噪声与组合（同代码、同数据、同微调）", 12, fill=ORANGE, weight=700))
    hl = kind == "hl"
    P.append(text(nx, y + (22 if sub else 31), nm, 14.5, weight=700, fill=ORANGE if hl else (INK if kind == "bart" else MUTED if False else INK)))
    if sub:
        P.append(text(nx, y + 40, sub, 11.5, fill=MUTED))
    for j, v in enumerate(vals):
        t = 1 - ranks[j][i] / (n - 1)
        x = cx0 + j * cw
        best = ranks[j][i] == 0 or v == rows[[k for k in range(n) if ranks[j][k] == 0][0]][2][j]
        P.append(rect(x + 3, y + 4, cw - 6, rh - 8, mix("#FFFFFF", BLUE, 0.08 + 0.55 * t * t), ORANGE if best else "none",
                      2.4 if best else 0, 6))
        P.append(ctext(x + cw / 2, y + rh / 2, f"{v:.2f}" if j >= 2 else f"{v}", 15,
                       fill="#FFFFFF" if t > 0.8 else INK, weight=700 if best else 500))

# ---------------- right: findings ----------------
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(rect(rx, y0, rw, 684, PANEL, LINE, 1.2, 14))
P.append(text(rx + 22, y0 + 36, "论文读出的六条趋势（§4.3）", 17, weight=700))
finds = [("目标的好坏取决于任务", ["纯语言模型 ELI5 最好、SQuAD 最差"]),
         ("遮词 / 删词是关键", ["只旋转文档或只打乱句子都很差；", "删词在生成任务上胜过遮词"]),
         ("从左到右预训练帮助生成", ["Masked LM 和 Permuted LM 不含", "自回归，生成任务上最弱"]),
         ("双向 Encoder 对 SQuAD 关键", ["纯 LM 只有 76.7；BART 只用一半", "双向层就和 BERT 打平"]),
         ("目标不是唯一因素", ["复现的 Permuted LM 不如 XLNet：", "缺了相对位置编码等结构改进"]),
         ("ELI5 是例外", ["输出受输入约束弱时纯 LM 更好；", "其余任务 Infilling 都稳定靠前"])]
for i, (a, b) in enumerate(finds):
    y = y0 + 64 + i * 100
    P.append(step_badge(rx + 36, y + 18, i + 1, ORANGE if i in (1, 2) else INK))
    P.append(text(rx + 60, y + 24, a, 15.5, weight=700))
    P.append(text(rx + 60, y + 50, b, 13.5, fill=MUTED, lh=1.45))

P.append(footer(4))
render("04-objective-comparison", "".join(P))
