"""01 · 方法总览：同一个双向 Encoder，先在无标注句对上做 MLM + NSP，再整体微调到各个任务（Figure 1）"""
from lib import *

P = []
P.append(header("方法总览：预训练一次，同一套参数初始化所有任务",
                "除输出层外，预训练与微调用完全相同的结构；微调时所有参数一起更新（Section 3，Figure 1）",
                1, "方法总览"))


def stack(x, y, w, toks, outs, out_cols, title, sub):
    """A Figure-1-style BERT column: input tokens -> encoder -> output vectors."""
    p = []
    n = len(toks)
    cw = (w - 20) / n
    # outputs
    for i, (o, c) in enumerate(zip(outs, out_cols)):
        cx = x + 10 + i * cw + cw / 2
        if o:
            p.append(chip(cx - cw / 2 + 3, y, cw - 6, 30, o, fill=c[0], stroke=c[1], color=c[2], size=13, weight=600))
        p.append(arrow(cx, y + 66, cx, y + 34, MUTED, 1.2))
    # encoder
    p.append(rect(x, y + 68, w, 62, BLUE_L, BLUE, 1.8, 10))
    p.append(ctext(x + w / 2, y + 92, title, 17, fill=BLUE, weight=700))
    p.append(ctext(x + w / 2, y + 116, sub, 12, fill=INK))
    # tokens
    for i, t in enumerate(toks):
        cx = x + 10 + i * cw + cw / 2
        p.append(arrow(cx, y + 162, cx, y + 134, MUTED, 1.2))
        hl = t == "[MASK]"
        p.append(chip(cx - cw / 2 + 3, y + 164, cw - 6, 30, t, fill=ORANGE_LL if hl else "#FFFFFF",
                      stroke=ORANGE if hl else LINE, color=ORANGE if hl else INK, size=12, weight=600 if hl else 400))
    return "".join(p)


WHITE = ("#FFFFFF", LINE, INK)
OR = (ORANGE_L, ORANGE, ORANGE)
y0 = 176
# ---------------- left: pre-training ----------------
lx, lw = 60, 700
P.append(rect(lx, y0, lw, 470, PANEL, LINE, 1.4, 14))
P.append(text(lx + 22, y0 + 36, "① 预训练：无标注文本，两个自监督任务", 20, weight=700))
P.append(text(lx + 22, y0 + 62, "输入是语料里抽出的两段连续文本 A、B；标签全部由数据自动生成", 14, fill=MUTED))
toks = ["[CLS]", "my", "dog", "is", "[MASK]", "[SEP]", "he", "likes", "play", "##ing", "[SEP]"]
outs = ["NSP", "", "", "", "cute", "", "", "", "", "", ""]
cols = [OR, WHITE, WHITE, WHITE, OR] + [WHITE] * 6
P.append(stack(lx + 22, y0 + 96, lw - 44, toks, outs, cols, "BERT：L 层双向 Transformer Encoder",
               "每层每个位置都能注意到 A、B 中的全部 token"))
P.append(text(lx + 34, y0 + 336, "A：my dog is cute", 13, fill=MUTED))
P.append(text(lx + 330, y0 + 336, "B：he likes playing（A 的真实下一句）", 13, fill=MUTED))
P.append(rect(lx + 22, y0 + 356, 318, 96, ORANGE_LL, ORANGE, 1.4, 10))
P.append(text(lx + 40, y0 + 384, "任务 1 · Masked LM", 16, weight=700, fill=ORANGE))
P.append(text(lx + 40, y0 + 410, ["随机选 15% 的 WordPiece 位置，", "用最后一层 T_{i} 预测原词"], 13, lh=1.5))
P.append(rect(lx + 360, y0 + 356, 318, 96, ORANGE_LL, ORANGE, 1.4, 10))
P.append(text(lx + 378, y0 + 384, "任务 2 · Next Sentence Prediction", 16, weight=700, fill=ORANGE))
P.append(text(lx + 378, y0 + 410, ["50% 是真实下一句、50% 随机句，", "用 [CLS] 的输出 C 做二分类"], 13, lh=1.5))

# ---------------- middle arrow ----------------
mx = lx + lw + 10
P.append(arrow(mx, y0 + 230, mx + 60, y0 + 230, BLUE, 3.2))
P.append(ctext(mx + 30, y0 + 200, ["同一套", "参数"], 13, fill=BLUE, weight=700, lh=1.3))
P.append(ctext(mx + 30, y0 + 268, ["初始化"], 13, fill=BLUE, weight=700))

# ---------------- right: fine-tuning ----------------
rx, rw = 840, 700
P.append(rect(rx, y0, rw, 470, ORANGE_LL, ORANGE, 1.6, 14))
P.append(text(rx + 22, y0 + 36, "② 微调：每个任务一份副本，全部参数端到端更新", 20, weight=700, fill=ORANGE))
P.append(text(rx + 22, y0 + 62, "以 SQuAD 为例：问题作句子 A，段落作句子 B，只新增起点向量 S 与终点向量 E", 14, fill=MUTED))
toks = ["[CLS]", "Q₁", "Q₂", "…", "[SEP]", "P₁", "P₂", "P₃", "…", "Pₘ", "[SEP]"]
outs = ["", "", "", "", "", "", "Start", "", "End", "", ""]
cols = [WHITE] * 6 + [OR, WHITE, OR, WHITE, WHITE]
P.append(stack(rx + 22, y0 + 96, rw - 44, toks, outs, cols, "BERT（由预训练参数初始化）",
               "结构与左边完全相同，只换掉输出层"))
P.append(text(rx + 34, y0 + 336, "Question → 句子 A", 13, fill=MUTED))
P.append(text(rx + 330, y0 + 336, "Paragraph → 句子 B", 13, fill=MUTED))
items = [("句对分类", "MNLI、QQP …：C → 线性层"), ("单句分类", "SST-2、CoLA：C → 线性层"),
         ("抽取式问答", "SQuAD：T_{i}·S、T_{i}·E 选片段"), ("序列标注", "NER：每个 T_{i} → 标签")]
for i, (a, b_) in enumerate(items):
    x = rx + 22 + (i % 2) * 338
    y = y0 + 356 + (i // 2) * 50
    P.append(rect(x, y, 318, 44, "#FFFFFF", ORANGE, 1.2, 8))
    P.append(text(x + 14, y + 28, a, 14, weight=700, fill=ORANGE))
    P.append(text(x + 104, y + 28, b_, 13))

# ---------------- bottom: sizes and cost ----------------
cy = 672
P.append(text(60, cy, "两种规模与两种成本：贵的部分只做一次", 17, weight=700))
cards = [("BERT_{BASE}", "L=12, H=768, A=12 · 1.1 亿参数", "与 OpenAI GPT 同规模，便于对照", BLUE, BLUE_LL),
         ("BERT_{LARGE}", "L=24, H=1024, A=16 · 3.4 亿参数", "FFN 宽 4H；论文主要成绩来自它", BLUE, BLUE_L),
         ("预训练", "33 亿词 · 100 万步 · 4 天", "BASE 用 16 块、LARGE 用 64 块 TPU 芯片", BLUE, "#FFFFFF"),
         ("微调", "单块 Cloud TPU 至多 1 小时", "或单 GPU 几小时；同一个检查点出发", ORANGE, ORANGE_LL)]
cw = (W - 120 - 3 * 20) / 4
for i, (a, b_, c_, col, fill) in enumerate(cards):
    x = 60 + i * (cw + 20)
    P.append(rect(x, cy + 18, cw, 118, fill, col, 1.5, 12))
    P.append(text(x + 22, cy + 56, a, 20, weight=800, fill=col))
    P.append(text(x + 22, cy + 90, b_, 14, weight=600))
    P.append(text(x + 22, cy + 116, c_, 13, fill=MUTED))

P.append(footer(1))
render("01-method-overview", "".join(P))
