"""05 · 传统基准（Table 2）与多语言 MMLU（Figure 5、附录 F）"""
from lib import *

P = []
P.append(header("传统基准与多语言：超过此前所有语言模型，但每个数字都有协议星号",
                "橙 = GPT-4；灰 = GPT-3.5 与外部最好结果；评测的是预训练 base 模型（Table 2、Figure 5）",
                5, "实验结果 · 基准"))

top = 172
lw = 860
P.append(rect(60, top, lw, 860 - top, "#FFFFFF", LINE, 1.4, 14))
P.append(text(84, top + 32, "Table 2：7 个学术基准", 17, weight=700))
P.append(text(84, top + 54, "LM SOTA = 外部语言模型 few-shot 最好；SOTA = 含专项训练的最好系统", 12.5, fill=MUTED))
hd = [("基准", 84), ("协议", 250), ("GPT-4", 430), ("GPT-3.5", 530), ("LM SOTA", 630), ("SOTA", 750)]
hy = top + 92
for h, x in hd:
    P.append(text(x, hy, h, 13.5, weight=700, fill=MUTED))
P.append(line(84, hy + 12, 60 + lw - 24, hy + 12, LINE, 1.2))
rows = [("MMLU", "5-shot", "86.4%", "70.0%", "70.7%", "75.2%", False),
        ("HellaSwag", "10-shot", "95.3%", "85.5%", "84.2%", "85.6%", False),
        ("ARC-Challenge", "25-shot", "96.3%", "85.2%", "85.2%", "86.5%", False),
        ("WinoGrande", "5-shot", "87.5%", "81.6%", "85.1%", "85.1%", False),
        ("HumanEval", "0-shot pass@1", "67.0%", "48.1%", "26.2%", "65.8%", False),
        ("DROP（F1）", "3-shot", "80.9", "64.1", "70.8", "88.4", True),
        ("GSM-8K", "5-shot CoT", "92.0%*", "57.1%", "58.8%", "87.3%", False)]
for i, (nm, proto, g4, g3, lm, sota, lose) in enumerate(rows):
    y = hy + 46 + i * 50
    if i % 2 == 0:
        P.append(rect(72, y - 30, lw - 24, 46, PANEL, "none", 0, 6))
    P.append(text(84, y, nm, 15, weight=700))
    P.append(text(250, y, proto, 13.5, fill=MUTED))
    P.append(text(430, y, g4, 16, weight=800, fill=ORANGE))
    P.append(text(530, y, g3, 15, fill=MUTED))
    P.append(text(630, y, lm, 15, fill=MUTED))
    P.append(text(750, y, sota, 15, fill=INK if lose else MUTED, weight=800 if lose else 400))
ny = hy + 46 + 7 * 50 - 8
notes = [("**DROP 是唯一例外**：专项训练的 QDGAT 88.4 仍高于 GPT-4 的 80.9。", INK),
         ("**GSM-8K 的星号**：MATH 与 GSM-8K 的部分训练集被混进预训练语料（附录 E），", ORANGE),
         ("报告自己建议把 92.0% 理解为介于 few-shot 迁移与专项训练之间。", ORANGE),
         ("**不同质**：accuracy、F1、pass@1 是不同指标，shot 数从 0 到 25 不等。", INK),
         ("BIG-bench 因被发现部分混入训练集而不报告。", MUTED)]
for i, (s, c) in enumerate(notes):
    P.append(text(84, ny + i * 26, s, 13.5, fill=c))

dy = ny + 5 * 26 + 4
P.append(text(84, dy, "GPT-4 减去 SOTA（含专项训练）", 13.5, weight=700))
deltas = [("MMLU", 11.2), ("HellaSwag", 9.7), ("ARC", 9.8), ("WinoGrande", 2.4), ("HumanEval", 1.2), ("DROP", -7.5), ("GSM-8K*", 4.7)]
cw = (lw - 48 - 6 * 8) / 7
for i, (nm, d) in enumerate(deltas):
    x = 84 + i * (cw + 8)
    c = ORANGE if d > 0 else INK
    P.append(rect(x, dy + 12, cw, 50, ORANGE_LL if d > 0 else PANEL2, c, 1.2, 8))
    P.append(ctext(x + cw / 2, dy + 28, nm, 12.5, fill=MUTED))
    P.append(ctext(x + cw / 2, dy + 49, f"{d:+.1f}", 16, fill=c, weight=800))

# ---------------- right: multilingual ----------------
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(rect(rx, top, rw, 860 - top, "#FFFFFF", LINE, 1.4, 14))
P.append(text(rx + 22, top + 32, "Figure 5：翻译版 MMLU，3-shot", 17, weight=700))
P.append(text(rx + 22, top + 54, "用 Azure Translate 翻译（不用 GPT-4 自译）；26 种语言中 24 种超过此前模型的英文成绩", 12.5, fill=MUTED))
langs = [("GPT-4 英文", 85.5, ORANGE), ("意大利语", 84.1, ORANGE), ("南非荷兰语", 84.1, ORANGE),
         ("西班牙语", 84.0, ORANGE), ("德语", 83.7, ORANGE), ("俄语", 82.7, ORANGE), ("中文普通话", 80.1, ORANGE),
         ("日语", 79.9, ORANGE), ("斯瓦希里语", 78.5, ORANGE), ("韩语", 77.0, ORANGE), ("孟加拉语", 73.2, ORANGE),
         ("泰语", 71.8, ORANGE), ("GPT-3.5 英文", 70.1, FAINT), ("PaLM 英文", 69.3, FAINT),
         ("Chinchilla 英文", 67.0, FAINT), ("马拉地语", 66.7, ORANGE), ("泰卢固语", 62.0, ORANGE),
         ("随机猜测", 25.0, LINE)]
bx = rx + 150
bw = rw - 150 - 90
y0 = top + 76
rh = 26
P.append(line(bx + bw * 0.701, y0 - 4, bx + bw * 0.701, y0 + rh * len(langs), FAINT, 1.4, dash="5 4"))
for i, (nm, v, c) in enumerate(langs):
    y = y0 + i * rh
    strong = c == FAINT or nm == "GPT-4 英文"
    P.append(text(bx - 10, y + 16, nm, 13, anchor="end", weight=700 if strong else 400, fill=MUTED if c in (FAINT, LINE) else INK))
    P.append(rect(bx, y + 4, bw * v / 100, 16, c, "none", 0, 3))
    P.append(text(bx + bw * v / 100 + 8, y + 17, f"{v:.1f}%", 12.5, weight=700 if c == ORANGE else 400,
                  fill=ORANGE if c == ORANGE else MUTED))
P.append(text(bx + bw * 0.701 + 6, y0 + rh * len(langs) + 16, "GPT-3.5 英文 70.1%", 12, fill=MUTED))
P.append(text(rx + 22, 786, ["精选 15 种语言。注意协议与英文主表不同：3-shot、“Answer:” 与 A–D 保留英文；",
                             "证明能力能跨语言迁移，但**不等于**原生、文化等价、安全同等可靠的多语言能力。"], 12.5, lh=1.6))

P.append(footer(5))
render("05-benchmarks-multilingual", "".join(P))
