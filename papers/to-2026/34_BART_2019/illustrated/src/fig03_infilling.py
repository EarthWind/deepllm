"""03 · Text Infilling 细节（§2.2）与一条训练样本的三条序列"""
import math
from lib import *

P = []
P.append(header("Text Infilling：一段话只留一个 [M]，模型要自己猜出缺了几个词",
                "span 长度服从 Poisson(λ=3)，长度 0 等于插入一个 [M]；Decoder 仍然重建整篇原文（§2.2）",
                3, "§2.2 文本填充"))

y0 = 176
lw = 900
# ---------------- Poisson chart ----------------
P.append(rect(60, y0, lw, 300, "#FFFFFF", LINE, 1.4, 14))
P.append(text(84, y0 + 36, "span 长度分布：Poisson(λ = 3)", 18, weight=700))
P.append(text(84, y0 + 60, "P(ℓ = k) = e^{−3} · 3^{k} / k!　横轴 = span 长度 k；均值 3，众数 2 和 3", 14, fill=MUTED, family=FONT))
bx, base, bh = 120, y0 + 262, 160
bwid = 66
for k in range(10):
    p = math.exp(-3) * 3 ** k / math.factorial(k)
    h = p / 0.25 * bh
    x = bx + k * (bwid + 12)
    col = ORANGE if k == 0 else BLUE
    P.append(rect(x, base - h, bwid, h, ORANGE_L if k == 0 else BLUE_L, col, 1.4, 4))
    P.append(text(x + bwid / 2, base - h - 8, f"{p:.3f}", 12.5, anchor="middle", fill=col, weight=600))
    P.append(text(x + bwid / 2, base + 22, str(k), 14, anchor="middle", weight=700))
P.append(line(bx - 10, base, bx + 10 * (bwid + 12), base, INK, 1.2))
P.append(text(bx + 560, y0 + 116, ["k = 0 约占 5%（橙色柱）：", "插入一个 [M]，正确答案是", "“这里什么都不缺”"], 13, fill=ORANGE, weight=600, lh=1.4))

# ---------------- comparison table ----------------
ty = y0 + 320
P.append(rect(60, ty, lw, 364, PANEL, LINE, 1.2, 14))
P.append(text(84, ty + 34, "和相近的“遮 span”目标比：差在占位方式和要预测什么", 17, weight=700))
cols = [84, 250, 500, 690]
for c, h in zip(cols, ["方法", "遮什么", "怎么占位", "Decoder / 输出头预测什么"]):
    P.append(text(c, ty + 68, h, 13.5, weight=700, fill=MUTED))
rows = [("BERT MLM", "15% 的单个词", "一个词一个 [MASK]", "只预测被遮的词", False),
        ("SpanBERT", "span，长度截断几何分布", "几个词就几个 [MASK]", "只预测被遮的词", False),
        ("MASS", "一段连续 span", "Encoder 里遮掉这段", "只生成被遮的 span", False),
        ("T5（同月发表）", "多个 span", "每段一个不同 sentinel", "只输出被遮片段", False),
        ("BART", "多个 span，长度 Poisson(3)", "每段只留一个 [M]，可为 0", "重建整篇原文", True)]
for i, (a, b, c, d, hl) in enumerate(rows):
    y = ty + 82 + i * 52
    P.append(rect(72, y, lw - 24, 44, ORANGE_LL if hl else "#FFFFFF", ORANGE if hl else "none", 1.4, 8))
    for cx, v in zip(cols, [a, b, c, d]):
        P.append(text(cx, y + 28, v, 14, weight=700 if (hl or cx == 84) else 400, fill=ORANGE if hl else INK))
P.append(text(84, ty + 350, "SpanBERT 与 MASS 的区别取自论文 §2.2、§4.1；T5 与 BART 同月发表，并非本文比较对象，仅作对照。", 12, fill=MUTED))

# ---------------- right: training tensors ----------------
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(rect(rx, y0, rw, 684, BLUE_LL, BLUE, 1.5, 14))
P.append(text(rx + 22, y0 + 36, "一条训练样本里的三条序列", 18, weight=700, fill=BLUE))
P.append(text(rx + 22, y0 + 60, "原文两句：A B C . D E .（示意）", 13, fill=MUTED))

def row(y, label, sub, toks, col=None):
    out = [text(rx + 22, y, label, 15, weight=700, fill=col or INK), text(rx + 22, y + 20, sub, 12, fill=MUTED)]
    s, _ = token_strip(rx + 22, y + 32, toks, w=60, gap=8, size=16, color=col)
    out.append(s)
    return "".join(out)

P.append(row(y0 + 100, "① 句子打乱", "只动 Encoder 这一侧", ["D", "E", ".", "A", "B", "C", "."]))
P.append(row(y0 + 200, "② 再做 infilling → Encoder 输入", "B C 压成一个 [M]，E 前插入一个 [M]",
             ["D", "_", "E", ".", "A", "_", "."], BLUE))
P.append(row(y0 + 300, "Decoder 输入", "干净原文右移一位，不是噪声文本右移", ["<s>", "A", "B", "C", ".", "D", "E"]))
P.append(row(y0 + 400, "Labels", "干净原文，每个位置都算交叉熵", ["A", "B", "C", ".", "D", "E", "."], ORANGE))
P.append(text(rx + 22, y0 + 540, ["容易写错的三处：",
                                   "• 30% 指被 span 覆盖的**原文词**比例，",
                                   "  不是 [M] 在输入里的占比",
                                   "• Decoder 输入来自干净原文，不能喂噪声版",
                                   "• 一个正长度 span 只换一个 [M]"], 14, lh=1.55))

P.append(footer(3))
render("03-text-infilling", "".join(P))
