"""06 · Large 预训练配方（§5.1）与理解任务结果（Table 2）"""
from lib import *

P = []
P.append(header("Large 配方与理解任务：加了自回归 Decoder，分类和抽取几乎没掉分",
                "与 RoBERTa 用相同规模的数据、批量和步数，只是目标不同；右侧是 BART 减 RoBERTa 的差值（§5.1–5.2、Table 2）",
                6, "§5 大规模预训练"))

y0 = 176
lw = 560
P.append(rect(60, y0, lw, 684, "#FFFFFF", LINE, 1.4, 14))
P.append(text(84, y0 + 36, "BART-large 预训练配方（§5.1）", 18, weight=700))
rows = [("Encoder / Decoder", "各 12 层", BLUE), ("隐藏维度", "1024", BLUE),
        ("文本编码", "与 GPT-2 相同的 BPE", INK), ("批量", "8000 条序列（同 RoBERTa）", INK),
        ("步数", "500,000（同 RoBERTa）", INK), ("数据", "160GB 新闻、书籍、故事、网页", INK),
        ("噪声 ①", "Text Infilling，遮 30% 的词", ORANGE), ("噪声 ②", "打乱全部句子", ORANGE),
        ("收尾", "最后 10% 步关闭 dropout", ORANGE)]
for i, (k, v, col) in enumerate(rows):
    y = y0 + 60 + i * 54
    P.append(rect(76, y, lw - 32, 46, ORANGE_LL if col == ORANGE else (BLUE_LL if col == BLUE else PANEL), "none", 0, 8))
    P.append(text(96, y + 29, k, 14.5, weight=700, fill=MUTED))
    P.append(text(260, y + 29, v, 15, weight=700, fill=col))
P.append(text(84, y0 + 576, ["句子打乱在 base 上只对 CNN/DM 有明显增益；", "作者推测更大的模型更能从这个任务里学到东西，",
                             "所以仍然保留（§5.1）。"], 13.5, fill=MUTED, lh=1.5))

# ---------------- right: diverging bars ----------------
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(rect(rx, y0, rw, 684, PANEL, LINE, 1.2, 14))
P.append(text(rx + 24, y0 + 36, "开发集：BART − RoBERTa（单位：分）", 18, weight=700))
P.append(text(rx + 24, y0 + 60, "橙 = BART 更高，灰 = RoBERTa 更高；SQuAD 取 F1，MNLI 取 matched，CoLA 为 Mcc，其余为 Acc", 12.5, fill=MUTED))
tasks = [("SQuAD 1.1", 94.6, 94.6), ("SQuAD 2.0", 89.4, 89.2), ("MNLI", 90.2, 89.9), ("SST-2", 96.4, 96.6),
         ("QQP", 92.2, 92.5), ("QNLI", 94.7, 94.9), ("STS-B", 92.4, 91.2), ("RTE", 86.6, 87.0),
         ("MRPC", 90.9, 90.4), ("CoLA", 68.0, 62.8)]
zx = rx + 700
scale = 55  # px per point
P.append(line(zx, y0 + 84, zx, y0 + 84 + len(tasks) * 52, INK, 1.4))
for t in (-5, -4, -3, -2, -1, 1):
    P.append(line(zx + t * scale, y0 + 84, zx + t * scale, y0 + 84 + len(tasks) * 52, LINE, 1, dash="3 4"))
    P.append(text(zx + t * scale, y0 + 98 + len(tasks) * 52, f"{t:+d}", 12, anchor="middle", fill=MUTED))
P.append(text(zx, y0 + 98 + len(tasks) * 52, "0", 12, anchor="middle", fill=MUTED))
for i, (nm, rb, ba) in enumerate(tasks):
    y = y0 + 92 + i * 52
    d = round(ba - rb, 1)
    P.append(text(rx + 24, y + 26, nm, 15, weight=700))
    P.append(text(rx + 130, y + 26, f"RoBERTa {rb}", 13, fill=MUTED))
    P.append(text(rx + 245, y + 26, f"BART {ba}", 13, fill=ORANGE if d > 0 else INK, weight=700))
    col = ORANGE if d > 0 else "#9CA3AF"
    if d != 0:
        x0, x1 = (zx, zx + d * scale) if d > 0 else (zx + d * scale, zx)
        P.append(rect(x0, y + 10, x1 - x0, 24, col, "none", 0, 4))
    lab = f"{d:+.1f}" if d != 0 else "±0"
    P.append(text(zx + d * scale + (8 if d >= 0 else -8), y + 27, lab, 14, weight=800,
                  fill=ORANGE if d > 0 else INK, anchor="start" if d >= 0 else "end"))
yb = y0 + 84 + len(tasks) * 52 + 30
P.append(text(rx + 24, yb + 10, ["10 项里 BART 高 4 项、RoBERTa 高 5 项、1 项持平；差距大多在 0.5 分以内。",
                                 "例外是 CoLA（−5.2）和 STS-B（−1.2），所以准确的说法是“大体相当”，不是“全面持平”。"],
                  13.5, lh=1.55))

P.append(footer(6))
render("06-large-recipe-understanding", "".join(P))
