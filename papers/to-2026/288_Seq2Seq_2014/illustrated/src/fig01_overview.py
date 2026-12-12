"""01 · 方法总览：重画论文图 1（倒序读入，<EOS> 之后开始输出）+ 式 (1)、训练目标/式 (2)、实际模型的三处改动"""
from lib import *

P = []
P.append(header("方法总览：读完整句得到 v，再以 v 为条件逐词生成",
                "蓝 = 编码器读入的源词；橙 = 句向量 v；黑 = 解码器。上半部按论文图 1 重画（源句按论文做法倒序画出）",
                1, "方法 · §1 / §2 / 图 1 / 式 (1)(2)"))

ty, th = 172, 344
P.append(rect(60, ty, W - 120, th, "#FFFFFF", LINE, 1.2, 12))
P.append(text(84, ty + 36, "论文图 1：模型读入 “ABC”，输出 “WXYZ”，输出 <EOS> 后停止", 18, weight=800))
P.append(text(84, ty + 62, "论文图注：LSTM 倒序读入句子，因为这样引入大量短程依赖，优化问题容易得多。下面按倒序画：C、B、A", 13.5, fill=MUTED))

inputs = ["C", "B", "A", "<EOS>", "W", "X", "Y", "Z"]
outputs = [None, None, None, "W", "X", "Y", "Z", "<EOS>"]
bw, gap = 118, 30
x0 = (W - (8 * bw + 7 * gap)) / 2
by = ty + 156
for k, (a, o) in enumerate(zip(inputs, outputs)):
    x = x0 + k * (bw + gap)
    enc = k < 4
    P.append(rect(x, by, bw, 56, BLUE_LL if enc else PANEL2, BLUE if enc else INK, 1.6, 10))
    P.append(ctext(x + bw / 2, by + 28, "LSTM", 16, fill=BLUE if enc else INK, weight=700))
    P.append(arrow(x + bw / 2, by + 104, x + bw / 2, by + 60, BLUE if k < 3 else INK, 1.6))
    P.append(ctext(x + bw / 2, by + 120, a, 17, fill=BLUE if k < 3 else INK, weight=700, family=MONO))
    if o:
        P.append(arrow(x + bw / 2, by - 4, x + bw / 2, by - 44, INK, 1.6))
        P.append(ctext(x + bw / 2, by - 60, o, 17, fill=ORANGE if o == "<EOS>" else INK, weight=700, family=MONO))
    if k:
        P.append(arrow(x - gap + 2, by + 28, x - 3, by + 28, ORANGE if k == 4 else INK, 2.4 if k == 4 else 1.6))
# v = state after reading <EOS>; this step already predicts W
x4 = x0 + 3 * (bw + gap)
P.append(rect(x4 - 4, by - 4, bw + 8, 64, "none", ORANGE, 2.4, 12))
P.append(circle(x4 + bw + 4, by + 60, 15, ORANGE, ORANGE))
P.append(ctext(x4 + bw + 4, by + 60, "v", 16, fill="#FFFFFF", weight=800, family=MATH))
P.append(text(x4 + bw / 2 - 16, by - 52, ["读完 <EOS> 的状态 = v（橙框），", "同一步开始预测 W"], 13, fill=ORANGE, weight=700, lh=1.35, anchor="end"))
# brackets
P.append(path(f"M{x0},{by + 140} L{x0},{by + 150} L{x0 + 4 * bw + 3 * gap},{by + 150} L{x0 + 4 * bw + 3 * gap},{by + 140}", BLUE, 1.4))
P.append(ctext(x0 + (4 * bw + 3 * gap) / 2, by + 164, "读：把源句压进 v", 14, fill=BLUE, weight=700))
xs = x0 + 4 * (bw + gap)
P.append(path(f"M{xs},{by + 140} L{xs},{by + 150} L{xs + 4 * bw + 3 * gap},{by + 150} L{xs + 4 * bw + 3 * gap},{by + 140}", INK, 1.4))
P.append(ctext(xs + (4 * bw + 3 * gap) / 2, by + 164, "写：每步输出一个词，它就是下一步的输入", 14, fill=INK, weight=700))

# ---------------- bottom three panels ----------------
py, ph = 534, 314
pw = (W - 120 - 40) / 3
titles = ["① 式 (1)：链式法则 + 条件 v", "② 训练目标与解码（§3.2）", "③ 实际模型与图 1 的三处不同（§2）"]
for i, t in enumerate(titles):
    x = 60 + i * (pw + 20)
    P.append(rect(x, py, pw, ph, "#FFFFFF" if i < 2 else ORANGE_LL, LINE if i < 2 else ORANGE, 1.3, 12))
    P.append(text(x + 22, py + 36, t, 17, weight=800, fill=INK if i < 2 else ORANGE))

x = 60
P.append(text(x + 22, py + 84, "p(y_{1},…,y_{T′} | x_{1},…,x_{T})", 19, family=MATH))
P.append(text(x + 60, py + 120, "= ∏_{t=1}^{T′} p(y_{t} | v, y_{1},…,y_{t−1})", 19, family=MATH))
P.append(text(x + 22, py + 170, ["· v：LSTM 读完输入序列后的最后隐藏状态",
                                 "· 每个 p(y_{t}|…) 是全词表上的 softmax",
                                 "· 输出长度 T′ 可以和输入长度 T 不同",
                                 "· 每句以 <EOS> 结尾，模型因此给“所有长度”",
                                 "　的序列定义了一个分布"], 14.5, lh=1.6))

x = 60 + pw + 20
P.append(text(x + 22, py + 76, "训练：最大化正确译文 T 的对数概率", 14.5, weight=700))
P.append(text(x + 22, py + 108, "(1/|S|) Σ_{(T,S)∈S} log p(T | S)", 19, family=MATH))
P.append(text(x + 22, py + 150, "解码：找最可能的译文（式 2）", 14.5, weight=700))
P.append(text(x + 22, py + 182, "T̂ = arg max_{T} p(T | S)", 19, family=MATH))
P.append(text(x + 22, py + 224, ["近似：从左到右的 beam search，只保留 B 个前缀；",
                                 "B = 1 已经不错，B = 2 就拿到大部分收益（第 5 张）",
                                 "还可以给 SMT 的 1000-best 列表重新打分"], 14, fill=MUTED, lh=1.6))

x = 60 + 2 * (pw + 20)
items = [("两个不同的 LSTM", ["编码器、解码器各一个：参数更多、计算几乎不变，", "也便于同时训练多个语言对"]),
         ("4 层深 LSTM", ["深 LSTM 明显好于浅的；", "每加一层困惑度降近 10%（§3.4）"]),
         ("源句倒序", ["a, b, c → α, β, γ 改成 c, b, a → α, β, γ；", "目标句不倒（第 4 张）"])]
for k, (h, d) in enumerate(items):
    yy = py + 76 + k * 80
    P.append(step_badge(x + 36, yy, k + 1, ORANGE))
    P.append(text(x + 60, yy + 6, h, 16, weight=800))
    P.append(text(x + 60, yy + 30, d, 13.5, fill=MUTED, lh=1.45))

P.append(footer(1))
render("01-method-overview", "".join(P))
