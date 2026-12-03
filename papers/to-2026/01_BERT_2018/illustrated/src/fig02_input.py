"""02 · 输入表示与模型结构：token + segment + position 三个 embedding 相加（Figure 2），送入 L 层 Encoder"""
from lib import *

P = []
P.append(header("输入表示：三个 embedding 相加，一条序列装下一句或两句",
                "每个位置的输入 = 词片 embedding + 句子 A/B embedding + 位置 embedding（Section 3，Figure 2）",
                2, "输入与结构"))

# ---------------- left: Figure 2 ----------------
lx, ly, lw, lh = 60, 176, 1000, 500
P.append(rect(lx, ly, lw, lh, "#FFFFFF", LINE, 1.4, 14))
P.append(text(lx + 22, ly + 36, "Figure 2 重画：my dog is cute / he likes playing", 18, weight=700))
toks = ["[CLS]", "my", "dog", "is", "cute", "[SEP]", "he", "likes", "play", "##ing", "[SEP]"]
n = len(toks)
x0, cw = lx + 150, 75
rows = [("输入", None), ("Token", "E_{%s}"), ("Segment", None), ("Position", None)]
ys = [ly + 70, ly + 150, ly + 250, ly + 350]
P.append(text(lx + 22, ys[0] + 22, "输入", 15, weight=700))
P.append(text(lx + 22, ys[1] + 18, "Token", 15, weight=700))
P.append(text(lx + 22, ys[1] + 38, "WordPiece 3 万词", 12, fill=MUTED))
P.append(text(lx + 22, ys[2] + 18, "Segment", 15, weight=700))
P.append(text(lx + 22, ys[2] + 38, "属于 A 还是 B", 12, fill=MUTED))
P.append(text(lx + 22, ys[3] + 18, "Position", 15, weight=700))
P.append(text(lx + 22, ys[3] + 38, "学习得到，0–511", 12, fill=MUTED))
for i, t in enumerate(toks):
    x = x0 + i * cw
    special = t.startswith("[")
    P.append(chip(x, ys[0], cw - 8, 34, t, fill=PANEL2 if special else "#FFFFFF",
                  stroke=INK if special else LINE, size=13, weight=700 if special else 400))
    lab = "E_{" + t.replace("[", "").replace("]", "") + "}" if not special else "E_{" + t[1:-1] + "}"
    P.append(chip(x, ys[1], cw - 8, 40, lab, fill=BLUE_LL, stroke=BLUE, color=BLUE, size=13, weight=600))
    seg = "A" if i <= 5 else "B"
    P.append(chip(x, ys[2], cw - 8, 40, "E_{" + seg + "}", fill=BLUE_L if seg == "A" else ORANGE_LL,
                  stroke=BLUE if seg == "A" else ORANGE, color=BLUE if seg == "A" else ORANGE, size=14, weight=700))
    P.append(chip(x, ys[3], cw - 8, 40, f"E_{{{i}}}", fill="#FFFFFF", stroke=MUTED, size=14, weight=600))
    cx = x + (cw - 8) / 2
    P.append(ctext(cx, ys[1] + 60, "+", 20, fill=MUTED, weight=700))
    P.append(ctext(cx, ys[2] + 70, "+", 20, fill=MUTED, weight=700))
    P.append(arrow(cx, ys[3] + 44, cx, ys[3] + 70, MUTED, 1.4))
# sum bar
P.append(rect(x0, ys[3] + 74, n * cw - 8, 40, BLUE, BLUE, 1, 8))
P.append(ctext(x0 + (n * cw - 8) / 2, ys[3] + 94, "逐元素相加 → 每个位置一个 H 维向量（BASE 768 / LARGE 1024）→ 送入 Encoder", 15,
               fill="#FFFFFF", weight=700))
# brackets for A / B
P.append(path(f"M{x0},{ys[2] - 4} L{x0},{ys[2] - 12} L{x0 + 6 * cw - 8},{ys[2] - 12} L{x0 + 6 * cw - 8},{ys[2] - 4}", BLUE, 1.4))
P.append(path(f"M{x0 + 6 * cw},{ys[2] - 4} L{x0 + 6 * cw},{ys[2] - 12} L{x0 + n * cw - 8},{ys[2] - 12} L{x0 + n * cw - 8},{ys[2] - 4}", ORANGE, 1.4))
P.append(chip(x0 + 3 * cw - 34, ys[2] - 23, 60, 22, "句子 A", fill="#FFFFFF", stroke=BLUE, color=BLUE, size=12, weight=700))
P.append(chip(x0 + 8 * cw - 34, ys[2] - 23, 60, 22, "句子 B", fill="#FFFFFF", stroke=ORANGE, color=ORANGE, size=12, weight=700))

# ---------------- right: encoder ----------------
rx, rw = 1090, 450
P.append(rect(rx, ly, rw, lh, BLUE_LL, BLUE, 1.5, 14))
P.append(text(rx + 22, ly + 36, "Encoder：原版 Transformer 编码器", 18, weight=700, fill=BLUE))
P.append(text(rx + 22, ly + 60, "实现几乎与 Vaswani et al. (2017) 相同，只是不加因果 mask", 12.5, fill=MUTED))
bx, bw = rx + 70, 250
P.append(rect(bx - 20, ly + 84, bw + 40, 300, "#FFFFFF", BLUE, 1.6, 12, dash="6 4"))
P.append(text(bx + bw + 30, ly + 100, "× L", 18, weight=800, fill=BLUE))
blocks = [("Add & LayerNorm", PANEL2, LINE, INK), ("前馈层 FFN", BLUE_L, BLUE, BLUE),
          ("Add & LayerNorm", PANEL2, LINE, INK), ("多头自注意力", BLUE_L, BLUE, BLUE)]
subs = ["", "H → 4H → H，GELU 激活", "", "A 个头；只遮 padding，不遮右侧"]
for i, ((lab, f, s, c), sb) in enumerate(zip(blocks, subs)):
    y = ly + 104 + i * 68
    if sb:
        P.append(box(bx, y, bw, 54, lab, 15, fill=f, stroke=s, color=c, sub=sb, sub_size=12))
    else:
        P.append(box(bx, y, bw, 40, lab, 14, fill=f, stroke=s, color=c, weight=600))
    if i < 3:
        P.append(arrow(bx + bw / 2, y + 68 + (0 if i % 2 else 0), bx + bw / 2, y + (54 if sb else 40) + 2, MUTED, 1.4))
P.append(arrow(bx + bw / 2, ly + 412, bx + bw / 2, ly + 376, INK, 1.8))
P.append(ctext(bx + bw / 2, ly + 428, "输入 embedding（左图的和）", 13, fill=INK))
P.append(text(rx + 22, ly + 462, ["输出：C = [CLS] 的最后一层向量（整句表示）", "T_{i} = 第 i 个 token 的最后一层向量"], 13, lh=1.5, weight=600))

# ---------------- bottom: three notes ----------------
cy = 700
notes = [("[CLS] 与 [SEP]", "[CLS] 永远放在第一位，它的输出 C 做分类；[SEP] 分隔两段。和 GPT 不同，二者在预训练时就已学到。"),
         ("“句子”只是一段连续文本", "A、B 可以远长于一句话，合计 ≤ 512 个 token；单句任务只用 A（B 为空）。"),
         ("WordPiece 解决未登录词", "play + ##ing 拆成两个词片；词表 3 万。MLM 在分词后按词片随机遮盖。")]
cw2 = (W - 120 - 2 * 20) / 3
for i, (a, b_) in enumerate(notes):
    x = 60 + i * (cw2 + 20)
    P.append(rect(x, cy, cw2, 130, PANEL, LINE, 1.2, 12))
    P.append(text(x + 22, cy + 36, a, 17, weight=700, fill=BLUE if i != 1 else INK))
    words, lines, cur = b_, [], ""
    for ch in words:
        cur += ch
        if estimate_width(cur, 14) > cw2 - 44:
            lines.append(cur[:-1]); cur = ch
    lines.append(cur)
    P.append(text(x + 22, cy + 70, lines, 14, lh=1.6))

P.append(footer(2))
render("02-input-representation", "".join(P))
