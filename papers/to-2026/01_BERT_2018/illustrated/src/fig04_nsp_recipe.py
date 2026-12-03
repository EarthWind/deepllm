"""04 · NSP 与预训练配方：IsNext / NotNext、文档级语料、超参数与两段式序列长度，以及与 GPT 的训练差异（附录 A.2、A.4）"""
from lib import *

P = []
P.append(header("NSP 与预训练配方：句间关系、33 亿词、100 万步",
                "第二个预训练任务判断 B 是否紧跟 A；总损失 = MLM 平均似然 + NSP 平均似然（Section 3.1，附录 A.1–A.2）",
                4, "预训练任务 2 与配方"))

y0, ph = 176, 486
pw = [520, 440, 480]
xs = [60, 60 + pw[0] + 20, 60 + pw[0] + pw[1] + 40]

# ---------------- ① NSP ----------------
x = xs[0]
P.append(rect(x, y0, pw[0], ph, ORANGE_LL, ORANGE, 1.5, 14))
P.append(text(x + 22, y0 + 36, "① Next Sentence Prediction", 19, weight=700, fill=ORANGE))
P.append(text(x + 22, y0 + 60, "构造样本时 50% 取真实下一段，50% 从语料里随机取一段", 13, fill=MUTED))
exs = [("IsNext", ["[CLS] the man went to [MASK] store [SEP]", "he bought a gallon [MASK] milk [SEP]"], BLUE, BLUE_LL),
       ("NotNext", ["[CLS] the man [MASK] to the store [SEP]", "penguin [MASK] are flight ##less birds [SEP]"], INK, "#FFFFFF")]
for i, (lab, lines, col, fill) in enumerate(exs):
    y = y0 + 80 + i * 118
    P.append(rect(x + 22, y, pw[0] - 44, 104, fill, col, 1.4, 10))
    P.append(tag(x + 38, y + 12, lab, fill=col, size=13))
    P.append(text(x + 38, y + 62, lines[0], 13.5, family=MONO))
    P.append(text(x + 38, y + 86, lines[1], 13.5, family=MONO))
P.append(text(x + 22, y0 + 340, "附录 A.1 原例；两个任务在同一条输入上同时训练（注意 [MASK]）", 12, fill=MUTED))
# classifier
P.append(chip(x + 22, y0 + 362, 90, 34, "C", fill=BLUE_L, stroke=BLUE, color=BLUE, size=16, weight=800))
P.append(arrow(x + 116, y0 + 379, x + 150, y0 + 379, INK, 1.8))
P.append(chip(x + 154, y0 + 362, 150, 34, "线性层 + softmax", fill="#FFFFFF", stroke=ORANGE, color=ORANGE, size=13, weight=700))
P.append(arrow(x + 308, y0 + 379, x + 340, y0 + 379, INK, 1.8))
P.append(chip(x + 344, y0 + 362, 150, 34, "IsNext / NotNext", fill=ORANGE_L, stroke=ORANGE, color=ORANGE, size=13, weight=700))
P.append(text(x + 22, y0 + 430, ["最终模型 NSP 准确率 97%–98%。论文的动机：问答、推理都要", "理解两句话的关系，单纯语言模型学不到。第 06 页看它到底有多大用。"],
              13, lh=1.6))

# ---------------- ② data ----------------
x = xs[1]
P.append(rect(x, y0, pw[1], ph, PANEL, LINE, 1.4, 14))
P.append(text(x + 22, y0 + 36, "② 语料：要整篇文档，不要打乱的句子", 19, weight=700))
tot = 3300
bw = pw[1] - 44
P.append(rect(x + 22, y0 + 76, bw * 800 / tot, 46, BLUE, BLUE, 1, 6))
P.append(rect(x + 22 + bw * 800 / tot, y0 + 76, bw * 2500 / tot, 46, BLUE_L, BLUE, 1, 6))
P.append(ctext(x + 22 + bw * 400 / tot, y0 + 99, "8 亿", 14, fill="#FFFFFF", weight=700))
P.append(ctext(x + 22 + bw * (800 + 1250) / tot, y0 + 99, "25 亿词", 15, fill=BLUE, weight=700))
P.append(text(x + 22, y0 + 146, "BooksCorpus", 13, weight=700, fill=BLUE))
P.append(text(x + 22 + bw * 800 / tot + 8, y0 + 146, "英文维基百科（只取正文，去掉列表、表格、标题）", 12.5, fill=INK))
P.append(text(x + 22, y0 + 190, "为什么强调“文档级”", 15, weight=700))
P.append(text(x + 22, y0 + 218, ["NSP 需要真正相邻的两段话，长序列也需要", "连续文本。Billion Word Benchmark 这类", "打乱了句子顺序的语料做不到。"], 13.5, lh=1.6))
P.append(text(x + 22, y0 + 330, "一条训练样本怎么切", 15, weight=700))
P.append(rect(x + 22, y0 + 344, bw, 34, "#FFFFFF", LINE, 1.2, 6))
P.append(rect(x + 22, y0 + 344, bw * 0.42, 34, BLUE_LL, BLUE, 1.2, 6))
P.append(rect(x + 22 + bw * 0.42, y0 + 344, bw * 0.46, 34, ORANGE_LL, ORANGE, 1.2, 6))
P.append(ctext(x + 22 + bw * 0.21, y0 + 361, "段 A", 13, fill=BLUE, weight=700))
P.append(ctext(x + 22 + bw * 0.65, y0 + 361, "段 B", 13, fill=ORANGE, weight=700))
P.append(text(x + 22, y0 + 408, ["A、B 通常比一句话长得多，合计 ≤ 512 个 token；", "WordPiece 分词后，按 15% 统一随机遮盖，", "不特别照顾被拆开的词片。"], 13, lh=1.6))

# ---------------- ③ recipe ----------------
x = xs[2]
P.append(rect(x, y0, pw[2], ph, BLUE_LL, BLUE, 1.5, 14))
P.append(text(x + 22, y0 + 36, "③ 超参数（附录 A.2）", 19, weight=700, fill=BLUE))
kv = [("批大小", "256 条 × 512 token ≈ 12.8 万 token"),
      ("步数", "100 万步，约 40 个 epoch"),
      ("优化器", "Adam，lr 1e-4，β₁ 0.9，β₂ 0.999"),
      ("学习率", "前 1 万步 warmup，之后线性衰减"),
      ("正则", "L2 权重衰减 0.01，所有层 dropout 0.1"),
      ("激活", "GELU（沿用 OpenAI GPT）"),
      ("硬件", "BASE 16 / LARGE 64 块 TPU 芯片，各 4 天")]
for i, (k, v) in enumerate(kv):
    y = y0 + 74 + i * 38
    P.append(text(x + 22, y, k, 14, weight=700, fill=BLUE))
    P.append(text(x + 100, y, v, 14))
# seq len schedule
sy = y0 + 356
P.append(text(x + 22, sy, "省钱技巧：先短后长（注意力是长度的平方）", 14, weight=700))
sw = pw[2] - 44
P.append(rect(x + 22, sy + 14, sw * 0.9, 40, BLUE_L, BLUE, 1.2, 6))
P.append(rect(x + 22 + sw * 0.9, sy + 14, sw * 0.1, 40, ORANGE_L, ORANGE, 1.2, 6))
P.append(ctext(x + 22 + sw * 0.45, sy + 34, "前 90% 的步：序列长 128", 14, fill=BLUE, weight=700))
P.append(text(x + 22 + sw, sy + 76, "后 10%：长 512", 13, fill=ORANGE, weight=700, anchor="end"))
P.append(text(x + 22, sy + 106, "后 10% 主要是为了学会靠后位置的位置 embedding。", 13, fill=INK))

# ---------------- bottom: vs GPT ----------------
cy = 686
P.append(rect(60, cy, W - 120, 164, PANEL, LINE, 1.2, 12))
P.append(text(84, cy + 36, "和 GPT 比，除了“双向 + 两个任务”，还有这四处不同（附录 A.4）；第 06 页的消融说明主要收益来自前者", 17, weight=700))
diffs = [("语料", "GPT：BooksCorpus 8 亿词", "BERT：再加维基 25 亿词"),
         ("[CLS] / [SEP] / 段落 embedding", "GPT：微调时才引入", "BERT：预训练时就学"),
         ("每批大小（都训 100 万步）", "GPT：3.2 万词", "BERT：12.8 万词"),
         ("微调学习率", "GPT：所有任务都用 5e-5", "BERT：按 Dev 集逐任务挑")]
fw = (W - 168) / 4
for i, (a, g, b_) in enumerate(diffs):
    fx = 84 + i * fw
    P.append(text(fx, cy + 76, a, 15, weight=700))
    P.append(text(fx, cy + 106, g, 14, fill=MUTED))
    P.append(text(fx, cy + 134, b_, 14, fill=BLUE, weight=600))

P.append(footer(4))
render("04-nsp-and-recipe", "".join(P))
