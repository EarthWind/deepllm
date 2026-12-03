"""05 · 微调：四类任务共用一个接口（Figure 4），问答的起止向量、SQuAD 2.0 的“无答案”、SWAG 与超参数"""
from lib import *

P = []
P.append(header("微调：换输入、换一个输出层，其余全部沿用",
                "橙色是微调时唯一从零初始化的参数；蓝色 BERT 由预训练参数初始化，与橙色一起端到端更新（Section 3.2、4，Figure 4）",
                5, "微调"))

y0, ph = 176, 380
pw = (W - 120 - 3 * 20) / 4
tasks = [
    ("(a) 句对分类", "MNLI · QQP · QNLI · STS-B · MRPC · RTE · SWAG",
     ["[CLS]", "A₁", "…", "[SEP]", "B₁", "…"], {0: "类别"}, "W ∈ R^{K×H}", "softmax(C W^{T})"),
    ("(b) 单句分类", "SST-2 · CoLA",
     ["[CLS]", "w₁", "w₂", "w₃", "…", "wₙ"], {0: "类别"}, "W ∈ R^{K×H}", "B 为空，同样只读 C"),
    ("(c) 抽取式问答", "SQuAD v1.1 / v2.0",
     ["[CLS]", "Q", "[SEP]", "P₁", "P₂", "P₃"], {3: "起", 5: "止"}, "S, E ∈ R^{H}", "每个段落词算起止概率"),
    ("(d) 序列标注", "CoNLL-2003 NER",
     ["[CLS]", "Jim", "Hen", "##son", "was", "…"], {1: "B-PER", 2: "I-PER", 4: "O"}, "W ∈ R^{K×H}", "用词的第一个词片打标签"),
]
for i, (t, ds, toks, outs, newp, note) in enumerate(tasks):
    x = 60 + i * (pw + 20)
    P.append(rect(x, y0, pw, ph, "#FFFFFF", LINE, 1.4, 14))
    P.append(text(x + 18, y0 + 34, t, 18, weight=700))
    P.append(text(x + 18, y0 + 58, ds, 12, fill=MUTED))
    n = len(toks)
    cw = (pw - 36) / n
    oy, by, ty = y0 + 84, y0 + 150, y0 + 236
    for j, tk in enumerate(toks):
        cx = x + 18 + j * cw + cw / 2
        if j in outs:
            P.append(chip(cx - cw / 2 + 2, oy, cw - 4, 30, outs[j], fill=ORANGE_L, stroke=ORANGE, color=ORANGE,
                          size=11 if len(outs[j]) > 2 else 13, weight=700))
            P.append(arrow(cx, by - 2, cx, oy + 34, ORANGE, 1.6))
        else:
            P.append(line(cx, by - 2, cx, oy + 40, LINE, 1.2))
        P.append(arrow(cx, ty - 2, cx, by + 62, MUTED, 1.2))
        P.append(chip(cx - cw / 2 + 2, ty, cw - 4, 30, tk, fill=PANEL2 if tk.startswith("[") else "#FFFFFF",
                      size=11 if len(tk) > 3 else 13))
    P.append(box(x + 18, by, pw - 36, 60, "BERT", 18, fill=BLUE_L, stroke=BLUE, color=BLUE, weight=800,
                 sub="预训练参数初始化", sub_size=12, sub_color=BLUE))
    P.append(rect(x + 18, y0 + 286, pw - 36, 74, ORANGE_LL, ORANGE, 1.2, 8))
    P.append(text(x + 32, y0 + 314, "新增：" + newp, 15, weight=700, fill=ORANGE, family=FONT))
    P.append(text(x + 32, y0 + 342, note, 13))

# ---------------- bottom left: QA details ----------------
cy = 580
lw = 980
P.append(rect(60, cy, lw, 270, PANEL, LINE, 1.2, 12))
P.append(text(84, cy + 34, "问答头怎么算：只有两个 H 维向量", 17, weight=700))
P.append(text(84, cy + 70, "起点概率", 14, weight=700, fill=ORANGE))
P.append(text(170, cy + 70, "P_{i} = exp(S·T_{i}) / Σ_{j} exp(S·T_{j})；终点同理用 E", 16, family=MATH))
P.append(text(84, cy + 102, "选片段", 14, weight=700, fill=ORANGE))
P.append(text(170, cy + 102, "得分(i, j) = S·T_{i} + E·T_{j}，取 j ≥ i 中得分最高的", 16, family=MATH))
P.append(line(84, cy + 122, 60 + lw - 24, cy + 122, LINE, 1))
P.append(text(84, cy + 152, "SQuAD 2.0：允许“没有答案”", 15, weight=700, fill=BLUE))
P.append(text(84, cy + 180, ["把无答案视为起止都落在 [CLS] 上：s_{null} = S·C + E·C。", "只有最佳片段得分 > s_{null} + τ 才输出答案，τ 在 Dev 上调到 F1 最高。"], 14, lh=1.6))
P.append(text(560, cy + 152, "SWAG：四选一", 15, weight=700, fill=BLUE))
P.append(text(560, cy + 180, ["把给定句子与 4 个候选续写各拼成一条序列，", "每条的 C 乘一个向量得分，4 个分数再做 softmax。"], 14, lh=1.6))

P.append(line(84, cy + 218, 60 + lw - 24, cy + 218, LINE, 1))
P.append(text(84, cy + 248, "论文实际设置：GLUE 批 32、3 轮；SQuAD 1.1 lr 5e-5、批 32、3 轮（先在 TriviaQA 上微调）；SQuAD 2.0 批 48、2 轮；SWAG lr 2e-5、批 16、3 轮",
              12.5, fill=MUTED))

# ---------------- bottom right: hyperparams ----------------
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(rect(rx, cy, rw, 270, ORANGE_LL, ORANGE, 1.4, 12))
P.append(text(rx + 22, cy + 34, "微调超参数：小网格搜一遍即可（附录 A.3）", 16, weight=700, fill=ORANGE))
grid_ = [("批大小", "16, 32"), ("学习率", "5e-5, 3e-5, 2e-5"), ("轮数", "2, 3, 4"), ("dropout", "固定 0.1")]
for i, (k, v) in enumerate(grid_):
    y = cy + 70 + i * 32
    P.append(text(rx + 22, y, k, 14, weight=700))
    P.append(text(rx + 120, y, v, 14, family=MONO))
P.append(text(rx + 22, cy + 210, ["10 万条以上的大数据集对超参不敏感；", "LARGE 在小数据集上偶尔不稳，论文多跑几次随机重启取 Dev 最好。"], 12.5, lh=1.6))

P.append(footer(5))
render("05-fine-tuning", "".join(P))
