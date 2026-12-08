"""00 · 封面：一句话贡献 + 标准 FFN 与门控 FFN 的对照 + 表 1 关键数字"""
from lib import *

P = []
P.append(text(60, 92, "论文方法图解 · 共 8 张", 17, fill=MUTED, weight=700))
P.append(text(60, 152, "GLU Variants", 46, weight=800))
P.append(text(60, 210, "给 FFN 加一道门，SwiGLU 从这里来", 27, weight=600))
P.append(text(60, 244, "Noam Shazeer（Google）· arXiv 2020-02-12（v1）· GLU Variants Improve Transformer · 正文 4 页", 13.5, fill=MUTED))

P.append(rect(60, 272, 660, 196, PANEL, LINE, 1.4, 12))
P.append(text(84, 306, "一句话", 15, weight=700))
P.append(text(84, 342, ["把 FFN 的“线性变换 + 激活”换成**两路线性变换的逐元素乘积**，",
                        "其中一路先过激活函数当作门。为了不多花参数，隐藏层宽度",
                        "从 3072 缩到 2048（乘 2/3）。在 T5-base 上，五种门控变体的",
                        "预训练困惑度全部低于 ReLU / GELU / Swish；只换激活几乎无效。",
                        "SwiGLU 后来成了 PaLM、LLaMA 等大模型 FFN 的默认配置。"], 16.5, lh=1.6))

P.append(text(60, 500, "目录", 15, weight=700, fill=MUTED))
toc = ["01 方法总览：两条路变三个矩阵", "02 门控在做什么：乘法交互",
       "03 等参数：d_ff 乘 2/3", "04 五种门 + 三种激活",
       "05 表 1：预训练困惑度", "06 表 2–4：下游任务",
       "07 来龙去脉：从 GLU 到 LLaMA"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 340, 528 + row * 26, t, 14.5))

# right panel: two FFN diagrams
rx, ry, rw, rh = 770, 60, 770, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "改动只有一处：FFN 的第一层", 18, weight=700))
P.append(text(rx + 24, ry + 64, "灰 = 标准 FFN；橙 = 激活函数；蓝 = 门控（第二条线性路径与逐元素乘）", 13.5, fill=MUTED))

# left mini: standard FFN
def col_stack(cx, items):
    out = []
    for (y, h, lab, fill, stroke, color, sub) in items:
        out.append(box(cx - 90, y, 180, h, lab, 16, fill=fill, stroke=stroke, color=color, weight=700, sub=sub, sub_size=12))
    return "".join(out)

lx = rx + 190
P.append(text(lx, ry + 108, "标准 FFN（ReLU）", 16, weight=800, anchor="middle", fill=MUTED))
P.append(box(lx - 90, ry + 530, 180, 44, "x  (768)", 15, fill=PANEL2, stroke=LINE, weight=700))
P.append(box(lx - 90, ry + 420, 180, 56, "W_{1}", 17, fill=PANEL2, stroke=INK, weight=700, sub="768 → 3072", sub_size=12))
P.append(box(lx - 90, ry + 320, 180, 50, "ReLU", 17, fill=ORANGE_LL, stroke=ORANGE, color=ORANGE, weight=800))
P.append(box(lx - 90, ry + 220, 180, 56, "W_{2}", 17, fill=PANEL2, stroke=INK, weight=700, sub="3072 → 768", sub_size=12))
P.append(box(lx - 90, ry + 130, 180, 44, "输出", 15, fill=PANEL2, stroke=LINE, weight=700))
for y1, y2 in [(ry + 530, ry + 476), (ry + 420, ry + 370), (ry + 320, ry + 276), (ry + 220, ry + 174)]:
    P.append(arrow(lx, y1, lx, y2 + 2, INK, 1.6))
P.append(text(lx, ry + 600, "2 个矩阵 · 4.72M 参数/层", 13.5, anchor="middle", fill=MUTED, weight=600))

# right mini: SwiGLU FFN
gx = rx + 560
P.append(text(gx, ry + 108, "门控 FFN（SwiGLU）", 16, weight=800, anchor="middle", fill=BLUE))
P.append(box(gx - 90, ry + 530, 180, 44, "x  (768)", 15, fill=PANEL2, stroke=LINE, weight=700))
P.append(box(gx - 150, ry + 420, 120, 56, "W", 17, fill=PANEL2, stroke=INK, weight=700, sub="768 → 2048", sub_size=12))
P.append(box(gx + 30, ry + 420, 120, 56, "V", 17, fill=BLUE_LL, stroke=BLUE, color=BLUE, weight=700, sub="768 → 2048", sub_size=12, sub_color=BLUE))
P.append(box(gx - 150, ry + 330, 120, 46, "Swish", 16, fill=ORANGE_LL, stroke=ORANGE, color=ORANGE, weight=800))
P.append(circle(gx, ry + 300, 22, BLUE, BLUE, 1))
P.append(ctext(gx, ry + 300, "⊗", 24, fill="#FFFFFF", weight=800))
P.append(box(gx - 90, ry + 200, 180, 56, "W_{2}", 17, fill=PANEL2, stroke=INK, weight=700, sub="2048 → 768", sub_size=12))
P.append(box(gx - 90, ry + 130, 180, 44, "输出", 15, fill=PANEL2, stroke=LINE, weight=700))
P.append(poly_arrow([(gx - 30, ry + 530), (gx - 30, ry + 505), (gx - 90, ry + 505), (gx - 90, ry + 478)], INK, 1.6))
P.append(poly_arrow([(gx + 30, ry + 530), (gx + 30, ry + 505), (gx + 90, ry + 505), (gx + 90, ry + 478)], BLUE, 1.6))
P.append(arrow(gx - 90, ry + 420, gx - 90, ry + 378, INK, 1.6))
P.append(poly_arrow([(gx - 90, ry + 330), (gx - 90, ry + 300), (gx - 24, ry + 300)], INK, 1.6))
P.append(poly_arrow([(gx + 90, ry + 420), (gx + 90, ry + 300), (gx + 24, ry + 300)], BLUE, 1.6))
P.append(arrow(gx, ry + 278, gx, ry + 258, BLUE, 1.6))
P.append(arrow(gx, ry + 200, gx, ry + 176, INK, 1.6))
P.append(text(gx, ry + 600, "3 个矩阵 · 同样 4.72M 参数/层", 13.5, anchor="middle", fill=BLUE, weight=700))
P.append(line(rx + 375, ry + 100, rx + 375, ry + 590, LINE, 1.2, dash="4 4"))

# stat cards
cy = 716
stats = [("1.677 → 1.633", "预训练 log-ppl（524K 步）", "ReLU → GEGLU；SwiGLU 为 1.636", BLUE),
         ("≈ 0", "只换激活的收益", "GELU 1.679 · Swish 1.683，与 ReLU 持平", ORANGE),
         ("× 2/3", "d_ff 缩放", "3072 → 2048，参数与计算量不变", INK),
         ("74.56", "SuperGLUE 平均（SwiGLU）", "ReLU 72.76；T5 原文标准差 0.416", BLUE)]
cw = (W - 120 - 3 * 20) / 4
for i, (big, lab, sub, col) in enumerate(stats):
    x = 60 + i * (cw + 20)
    P.append(rect(x, cy, cw, 124, "#FFFFFF", LINE, 1.2, 12))
    P.append(text(x + 22, cy + 52, big, 32, weight=800, fill=col))
    P.append(text(x + 22, cy + 84, lab, 15, weight=600))
    P.append(text(x + 22, cy + 110, sub, 13, fill=MUTED))

P.append(text(60, H - 22, SOURCE, 13, fill=FAINT))
P.append(text(W - 60, H - 22, f"00 / {TOTAL_PAGES:02d}", 15, fill=MUTED, weight=600, anchor="end"))
render("00-cover", "".join(P))
