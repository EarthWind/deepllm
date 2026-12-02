"""02 · 通用 LM 预训练：WikiText-103 + AWD-LSTM（正则化很重的普通 LSTM）"""
from lib import *

P = []
P.append(header("通用预训练：在 WikiText-103 上训练 AWD-LSTM 语言模型",
                "“NLP 的 ImageNet”选语言建模：数据几乎无限，又覆盖长程依赖、层级结构与情感等下游需要的信息（§3, §3.1, §4.1）",
                2, "阶段 ① 通用 LM 预训练"))

# ---------------- left: why LM ----------------
lx, ly, lw, lh_ = 60, 178, 440, 480
P.append(rect(lx, ly, lw, lh_, BLUE_LL, BLUE, 1.5, 14))
P.append(text(lx + 24, ly + 38, "为什么选语言建模当源任务", 19, weight=700, fill=BLUE))
reasons = [("覆盖面广", ["长程依赖、层级关系、情感", "都能从“预测下一个词”中学到"]),
           ("数据近乎无限", ["多数领域和语言都有大量无标注文本；", "MT / 蕴含等监督源任务做不到"]),
           ("易于适配", ["预训练好的 LM 很容易再适应", "目标任务文本的特点（§5 验证）"])]
for i, (a, b_) in enumerate(reasons):
    y = ly + 70 + i * 104
    P.append(rect(lx + 24, y, lw - 48, 90, "#FFFFFF", LINE, 1.2, 10))
    P.append(step_badge(lx + 50, y + 28, i + 1, BLUE, 13))
    P.append(text(lx + 72, y + 34, a, 16, weight=700))
    P.append(text(lx + 46, y + 60, b_, 14, fill=MUTED, lh=1.45))
P.append(rect(lx + 24, ly + 386, lw - 48, 76, "#FFFFFF", BLUE, 1.2, 10, dash="5 4"))
P.append(text(lx + 44, ly + 416, "WikiText-103", 18, weight=700, fill=BLUE))
P.append(text(lx + 44, ly + 444, "28,595 篇预处理过的 Wikipedia 文章 · 1.03 亿词", 14))

# ---------------- middle: AWD-LSTM stack ----------------
mx, mw = 530, 500
P.append(rect(mx, ly, mw, lh_, "#FFFFFF", LINE, 1.2, 14))
P.append(text(mx + 24, ly + 38, "AWD-LSTM：没有注意力、没有残差的普通 LSTM", 18, weight=700))
P.append(text(mx + 24, ly + 62, "强项全在多处 dropout；下面是论文所用数值", 14, fill=MUTED))
cx = mx + 190
rows = [("Softmax 输出（下一个词）", BLUE_L, BLUE, None),
        ("LSTM 第 3 层（1150）", PANEL, INK, "输出 dropout 0.4"),
        ("LSTM 第 2 层（1150）", PANEL, INK, "层间 dropout 0.3"),
        ("LSTM 第 1 层（1150）", PANEL, INK, ["每层隐→隐权重", "DropConnect 0.5"]),
        ("词嵌入（400 维）", ORANGE_L, ORANGE, ["嵌入 0.05", "输入 0.4"])]
for i, (lab, f, s, note) in enumerate(rows):
    y = ly + 88 + i * 70
    P.append(box(cx - 140, y, 280, 46, lab, 15, fill=f, stroke=s, color=s if s != INK else INK))
    if i:
        P.append(arrow(cx, y, cx, y - 22, MUTED, 1.4))
    if note:
        P.append(ctext(cx + 156, y + 23, note, 13, fill=ORANGE if i == 4 else MUTED, weight=600, anchor="start"))
P.append(rect(mx + 24, ly + 446 - 70 + 54, mw - 48, 0.1, "none", "none", 0))
P.append(text(mx + 24, ly + 452, "BPTT 长度 70 · Adam(β_{1}=0.7, β_{2}=0.99) · batch 64 · 分类头隐层 50", 14, fill=INK))

# ---------------- right: ablations ----------------
rx, rw = 1060, 480
P.append(rect(rx, ly, rw, lh_, "#FFFFFF", LINE, 1.2, 14))
P.append(text(rx + 24, ly + 38, "预训练与 LM 质量有多重要", 18, weight=700))
P.append(text(rx + 24, ly + 62, "验证集错误率（%），越低越好；Table 4 与 Table 5", 14, fill=MUTED))


def mini_table(y, title, rows, best_last=True):
    s = [text(rx + 24, y, title, 15, weight=700)]
    hdr = ["", "IMDb", "TREC-6", "AG"]
    xs = [rx + 24, rx + 250, rx + 330, rx + 420]
    for j, h in enumerate(hdr):
        s.append(text(xs[j], y + 30, h, 13, fill=MUTED, weight=600, anchor="start" if j == 0 else "middle"))
    for r, (name, vals) in enumerate(rows):
        yy = y + 60 + r * 32
        hl = r == len(rows) - 1
        if hl:
            s.append(rect(rx + 16, yy - 22, rw - 32, 30, ORANGE_LL, ORANGE_LL, 1, 6))
        s.append(text(xs[0], yy, name, 14, weight=700 if hl else 400, fill=ORANGE if hl else INK))
        for j, v in enumerate(vals):
            s.append(text(xs[j + 1], yy, v, 14, anchor="middle", weight=700 if hl else 400,
                          fill=ORANGE if hl else INK))
    return "".join(s)


P.append(mini_table(ly + 100, "不预训练 vs 在 WikiText-103 上预训练",
                    [("不预训练", ["5.63", "10.67", "5.52"]), ("预训练", ["5.00", "5.69", "5.38"])]))
P.append(mini_table(ly + 250, "普通 LM（无 dropout）vs AWD-LSTM",
                    [("Vanilla LM", ["5.98", "7.41", "5.76"]), ("AWD-LSTM LM", ["5.00", "5.69", "5.38"])]))
P.append(rect(rx + 24, ly + 386, rw - 48, 76, BLUE_LL, BLUE, 1.2, 10))
P.append(text(rx + 44, ly + 414, ["小数据集最受益：TREC-6 误差几乎减半；", "大数据集 AG 也仍有提升。"], 14, lh=1.5))

# ---------------- bottom: extra details ----------------
cy = 684
cards = [("预处理里的特殊 token", ["为大写词、字符拉长（sooo）、重复等", "加标记，让 LM 也能捕捉这些分类线索"], BLUE),
         ("双向：训两个 LM", ["前向 LM 与反向 LM 各自走完三阶段，", "最终平均两个分类器的预测（§3.3）"], ORANGE),
         ("预训练只做一次", ["这是最贵的一步，但之后任何任务都直接", "复用；也让下游收敛更快、更稳"], INK)]
cw = (W - 120 - 2 * 20) / 3
for i, (t, lines, col) in enumerate(cards):
    x = 60 + i * (cw + 20)
    P.append(rect(x, cy, cw, 150, PANEL, LINE, 1.2, 12))
    P.append(text(x + 22, cy + 36, t, 17, weight=700, fill=col))
    P.append(text(x + 22, cy + 72, lines, 15, lh=1.6))

P.append(footer(2))
render("02-awd-lstm-pretraining", "".join(P))
