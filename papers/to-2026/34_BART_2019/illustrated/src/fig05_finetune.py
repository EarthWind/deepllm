"""05 · 微调：分类、抽取、生成、翻译四种接口（§3、Figure 3、Table 6）"""
from lib import *

P = []
P.append(header("微调：同一个 BART，四种接法",
                "理解任务把同一份完整输入同时喂给 Encoder 和 Decoder；生成任务直接当 seq2seq；翻译在前面再加一个新 Encoder（§3、Figure 3）",
                5, "§3 微调"))

y0 = 176
pw = (W - 120 - 2 * 20) / 3


def encdec(x, y, w, enc_in, dec_in, enc_in_w=30, dec_in_w=30):
    bw = (w - 60) / 2
    out = [box(x + 20, y + 110, bw, 70, "Encoder", 16, BLUE_LL, BLUE, 1.6, color=BLUE),
           box(x + 40 + bw, y + 110, bw, 70, "Decoder", 16, ORANGE_LL, ORANGE, 1.6, color=ORANGE),
           arrow(x + 22 + bw, y + 145, x + 38 + bw, y + 145, INK, 2)]
    s, _ = token_strip(x + 20, y + 214, enc_in, w=enc_in_w, gap=3, size=11.5)
    out.append(s)
    s, _ = token_strip(x + 40 + bw, y + 214, dec_in, w=dec_in_w, gap=3, size=11.5)
    out.append(s)
    out.append(arrow(x + 20 + bw / 2, y + 210, x + 20 + bw / 2, y + 184, MUTED, 1.6))
    out.append(arrow(x + 40 + bw * 1.5, y + 210, x + 40 + bw * 1.5, y + 184, MUTED, 1.6))
    return "".join(out), bw


def panel(x, title, sub):
    return rect(x, y0, pw, 380, "#FFFFFF", LINE, 1.4, 14) + text(x + 20, y0 + 34, title, 17, weight=700) + \
        text(x + 20, y0 + 56, sub, 12.5, fill=MUTED)


# ① sequence classification
x = 60
P.append(panel(x, "① 序列分类（MNLI、SST…）", "§3.1 · Figure 3a"))
s, bw = encdec(x, y0 + 20, pw, ["A", "B", "C", "D", "E"], ["<s>", "A", "B", "C", "D", "E"], 30, 26)
P.append(s)
lx = x + 40 + bw + 5 * 29 + 13
P.append(path(f"M{lx},{y0 + 230} L{lx},{y0 + 108}", ORANGE, 2, arrow=True))
P.append(tag(lx - 30, y0 + 78, "label", ORANGE, size=13))
P.append(text(x + 20, y0 + 300, ["同一份**完整**输入进两边；取 Decoder **最后**一个", "词的最终隐状态，接一个新的线性分类器。",
                                 "末尾多加一个词，让它能看到整句（类似 [CLS]，", "但在末尾而不是开头）。"], 13, lh=1.5))

# ② token classification
x = 60 + pw + 20
P.append(panel(x, "② Token 分类（SQuAD 抽答案）", "§3.2"))
s, bw = encdec(x, y0 + 20, pw, ["问", "题", "段", "落"], ["<s>", "问", "题", "段", "落"], 34, 30)
P.append(s)
bx = x + 40 + bw
for k in range(5):
    cx = bx + k * 33 + 15
    P.append(line(cx, y0 + 128, cx, y0 + 112, ORANGE, 1.5))
P.append(text(bx, y0 + 100, "每个位置：起点 / 终点？", 12.5, fill=ORANGE, weight=700))
P.append(text(x + 20, y0 + 300, ["问题和上下文拼起来，同时进 Encoder 和 Decoder；", "Decoder 顶层每个词的表示分别判断答案的",
                                 "起点和终点。这是检验“加了自回归 Decoder", "会不会伤害理解”的关键实验。"], 13, lh=1.5))

# ③ generation
x = 60 + 2 * (pw + 20)
P.append(panel(x, "③ 序列生成（摘要、对话、长答案）", "§3.3 · 标准 seq2seq"))
s, bw = encdec(x, y0 + 20, pw, ["文", "章", "…", "…"], ["<s>", "y₁", "y₂", "y₃"], 34, 34)
P.append(s)
s, _ = token_strip(x + 40 + bw, y0 + 84, ["y₁", "y₂", "y₃", "y₄"], w=34, gap=3, size=11.5, color=ORANGE)
P.append(s)
P.append(text(x + 20, y0 + 300, ["和预训练的接口完全一样：输入 → 从左到右生成。", "差别只是“要生成的文本”从原文变成了",
                                 "摘要、回复或答案。", "生成设置见下方。"], 13, lh=1.5))

# ---------------- bottom-left: MT ----------------
by = y0 + 400
lw = 1000
P.append(rect(60, by, lw, 284, ORANGE_LL, ORANGE, 1.5, 14))
P.append(text(84, by + 34, "④ 机器翻译（罗马尼亚语 → 英语）：把整个 BART 当成预训练好的“解码器”（§3.4、Figure 3b）", 16, weight=700, fill=ORANGE))
s, _ = token_strip(84, by + 196, ["α", "β", "γ", "δ", "ε"], w=34, gap=4, size=14)
P.append(s)
P.append(box(84, by + 92, 180, 70, ["新 Encoder", "6 层 · 随机初始化"], 15, "#FFFFFF", INK, 1.6, dash="6 4"))
P.append(arrow(174, by + 192, 174, by + 166, MUTED, 1.6))
P.append(arrow(268, by + 127, 300, by + 127, INK, 2))
P.append(box(304, by + 92, 150, 70, "BART Encoder", 14, BLUE_LL, BLUE, 1.6, color=BLUE))
P.append(arrow(456, by + 127, 478, by + 127, INK, 2))
P.append(box(482, by + 92, 150, 70, "BART Decoder", 14, "#FFFFFF", ORANGE, 1.6, color=ORANGE))
s, _ = token_strip(482, by + 196, ["A", "B", "C", "D", "E"], w=26, gap=4, size=12, color=ORANGE)
P.append(s)
P.append(text(84, by + 262, "新 Encoder 替换 BART 的词嵌入层，可以用另一套词表，把外语映射成 BART 能“去噪”成英语的输入。", 12.5, fill=MUTED))
P.append(text(670, by + 76, "两步训练，都只用 BART 输出端的交叉熵：", 13.5, weight=700))
P.append(text(670, by + 104, ["**第一步**：冻住大部分 BART，只训新 Encoder、", "BART 位置编码、BART Encoder 第一层",
                              "自注意力的输入投影", "**第二步**：全部参数一起训少量迭代"], 13, lh=1.5))
cols = [("基线", 36.80, MUTED), ("只训第一步", 36.29, MUTED), ("两步都训", 37.96, ORANGE)]
for i, (nm, v, col) in enumerate(cols):
    x = 670 + i * 120
    P.append(rect(x, by + 192, 110, 58, "#FFFFFF", col, 1.4, 8))
    P.append(ctext(x + 55, by + 212, f"{v:.2f}", 18, fill=col, weight=800))
    P.append(ctext(x + 55, by + 236, nm, 11.5, fill=MUTED))
P.append(text(670, by + 270, "WMT16 Ro→En BLEU，均用回译数据增强（§5.4、Table 6）", 11.5, fill=MUTED))

# ---------------- bottom-right: decoding ----------------
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(rect(rx, by, rw, 284, PANEL, LINE, 1.2, 14))
P.append(text(rx + 22, by + 34, "生成任务的微调与解码（§5.3）", 16, weight=700))
P.append(text(rx + 22, by + 70, ["• 损失：label smoothing 交叉熵，ε = 0.1",
                                 "• 解码：beam size = 5",
                                 "• beam search 中去掉重复的 trigram",
                                 "• 最小长度、最大长度、长度惩罚",
                                 "   在验证集上调",
                                 "",
                                 "翻译：beam 5、长度惩罚 α = 1；作者提到", "不用回译数据时效果差、易过拟合（§5.4）。"], 13.5, lh=1.55))

P.append(footer(5))
render("05-fine-tuning", "".join(P))
