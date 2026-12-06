"""01 · 方法总览：BERT / GPT / BART 三种结构（Figure 1）+ BART 架构要点（§2.1）"""
from lib import *

P = []
P.append(header("方法总览：双向 Encoder 读损坏文本，自回归 Decoder 写回原文",
                "BART 可以看成 BERT（双向编码）与 GPT（从左到右生成）的推广：输入与输出不必对齐，所以噪声可以任意（Figure 1、§2）",
                1, "§2 模型"))

y0 = 176
pw = (W - 120 - 2 * 20) / 3


def panel(x, title, sub, col, fill):
    return rect(x, y0, pw, 380, fill, col, 1.5, 14) + text(x + 22, y0 + 36, title, 19, weight=700, fill=col) + \
        text(x + 22, y0 + 60, sub, 13, fill=MUTED)


# --- BERT ---
x = 60
P.append(panel(x, "(a) BERT", "Encoder-only · 被遮位置独立预测", MUTED, "#FFFFFF"))
s, _ = token_strip(x + 120, y0 + 92, ["B", "D"], w=46, size=15, color=MUTED)
P.append(s)
P.append(box(x + 60, y0 + 160, pw - 120, 80, "双向 Encoder", 18, BLUE_LL, BLUE, 1.6, color=BLUE))
P.append(arrow(x + pw / 2, y0 + 158, x + pw / 2, y0 + 138, MUTED, 1.8))
P.append(arrow(x + pw / 2, y0 + 286, x + pw / 2, y0 + 244, MUTED, 1.8))
s, _ = token_strip(x + 60, y0 + 290, ["A", "_", "C", "_", "E"], w=46, size=15)
P.append(s)
P.append(text(x + 22, y0 + 340, ["缺失词彼此独立预测，", "难以直接用于生成"], 13, fill=MUTED, lh=1.4))

# --- GPT ---
x = 60 + pw + 20
P.append(panel(x, "(b) GPT", "Decoder-only · 从左到右自回归", MUTED, "#FFFFFF"))
s, _ = token_strip(x + 50, y0 + 92, ["A", "B", "C", "D", "E"], w=46, size=15, color=MUTED)
P.append(s)
P.append(box(x + 60, y0 + 160, pw - 120, 80, "自回归 Decoder", 18, ORANGE_LL, ORANGE, 1.6, color=ORANGE))
P.append(arrow(x + pw / 2, y0 + 158, x + pw / 2, y0 + 138, MUTED, 1.8))
P.append(arrow(x + pw / 2, y0 + 286, x + pw / 2, y0 + 244, MUTED, 1.8))
s, _ = token_strip(x + 50, y0 + 290, ["<s>", "A", "B", "C", "D"], w=46, size=15)
P.append(s)
P.append(text(x + 22, y0 + 340, ["能生成，但每个词只看左边，", "学不到双向交互"], 13, fill=MUTED, lh=1.4))

# --- BART ---
x = 60 + 2 * (pw + 20)
P.append(panel(x, "(c) BART", "Encoder–Decoder · 输入输出可以不对齐", ORANGE, ORANGE_LL))
bw = (pw - 60) / 2
P.append(box(x + 20, y0 + 160, bw, 80, ["双向", "Encoder"], 16, BLUE_LL, BLUE, 1.6, color=BLUE))
P.append(box(x + 40 + bw, y0 + 160, bw, 80, ["自回归", "Decoder"], 16, "#FFFFFF", ORANGE, 1.6, color=ORANGE))
P.append(arrow(x + 22 + bw, y0 + 200, x + 38 + bw, y0 + 200, INK, 2))
s, _ = token_strip(x + 26, y0 + 290, ["A", "_", "B", "_", "E"], w=26, gap=4, size=12)
P.append(s)
s, _ = token_strip(x + 46 + bw, y0 + 290, ["<s>", "A", "B", "C", "D"], w=26, gap=4, size=11)
P.append(s)
s, _ = token_strip(x + 46 + bw, y0 + 92, ["A", "B", "C", "D", "E"], w=26, gap=4, size=12, color=ORANGE)
P.append(s)
P.append(arrow(x + 20 + bw / 2, y0 + 286, x + 20 + bw / 2, y0 + 244, MUTED, 1.8))
P.append(arrow(x + 40 + bw * 1.5, y0 + 286, x + 40 + bw * 1.5, y0 + 244, MUTED, 1.8))
P.append(arrow(x + 40 + bw * 1.5, y0 + 158, x + 40 + bw * 1.5, y0 + 138, ORANGE, 1.8))
P.append(text(x + 26, y0 + 118, ["span 被压成", "一个 [M]"], 12.5, fill=ORANGE, lh=1.35))
P.append(text(x + 22, y0 + 340, ["损坏输入 5 个位置，原文 5 个词，但位置不一一对应；", "Decoder 算整篇原文的似然"], 13, fill=INK, lh=1.4))

# ---------------- bottom-left: three roles ----------------
by = y0 + 400
lw = 860
P.append(rect(60, by, lw, 284, PANEL, LINE, 1.2, 14))
P.append(text(84, by + 36, "预训练目标：最小化原文的负对数似然（§2.2）", 17, weight=700))
P.append(ctext(60 + lw / 2, by + 80, "L = − Σ_{t=1}^{T} log p_{θ}( x_{t} | x_{<t} , C(x) )", 23, family=MATH, weight=600))
roles = [("C(x)", "噪声后的文档，只送进 Encoder", ORANGE),
         ("x_{<t}", "干净原文的左侧前缀，喂给 Decoder（teacher forcing）", BLUE),
         ("Σ_{t}", "原文每个位置都有 loss，不只是被遮住的那几个", INK)]
for i, (k, v, col) in enumerate(roles):
    y = by + 126 + i * 42
    P.append(rect(84, y, 90, 32, "#FFFFFF", col, 1.4, 6))
    P.append(ctext(129, y + 16, k, 17, family=MATH, fill=col, weight=700))
    P.append(text(190, y + 22, v, 15))
P.append(text(84, by + 266, "极端情况：如果噪声抹掉了全部信息，BART 就退化成一个普通语言模型（§2.2）。", 13.5, fill=MUTED))

# ---------------- bottom-right: architecture ----------------
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(rect(rx, by, rw, 284, BLUE_LL, BLUE, 1.5, 14))
P.append(text(rx + 22, by + 36, "架构：标准 Transformer seq2seq（§2.1）", 17, weight=700, fill=BLUE))
items = ["**base**：Encoder 6 层 + Decoder 6 层，隐藏 768",
         "**large**：Encoder 12 层 + Decoder 12 层，隐藏 1024",
         "激活函数 ReLU → **GeLU**；参数初始化 N(0, 0.02)",
         "与 BERT 的差别 ①：Decoder 每层对 Encoder 最后",
         "    一层做 **cross-attention**",
         "差别 ②：没有 BERT 词预测前的那层额外 FFN",
         "合计比同尺寸 BERT 多约 **10%** 参数"]
P.append(text(rx + 22, by + 72, items, 14.5, lh=1.62))

P.append(footer(1))
render("01-method-overview", "".join(P))
