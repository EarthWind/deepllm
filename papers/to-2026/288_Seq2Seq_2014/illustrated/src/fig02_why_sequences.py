"""02 · 为什么序列难：DNN 要定长输入/输出；普通 RNN 要已知对齐；所以先读成一个定长向量（§1、§2、§4）"""
from lib import *

P = []
P.append(header("为什么序列到序列难：DNN 要定长，RNN 要已知对齐",
                "蓝 = 输入序列与编码一侧；橙 = 本文采用的“先读成向量”；灰 = 普通 DNN / RNN 与相关工作。三栏是 §1–§2 的推理链，底部是 §1 / §4 的相关工作",
                2, "动机 · §1 / §2 / §4"))

ty, th = 172, 452
cw = (W - 120 - 40) / 3

# ---------- col 1: DNN ----------
x = 60
P.append(rect(x, ty, cw, th, "#FFFFFF", LINE, 1.2, 12))
P.append(step_badge(x + 34, ty + 32, 1))
P.append(text(x + 58, ty + 38, "DNN 很强，但输入输出必须定长", 17.5, weight=800))
# fixed vector -> DNN -> fixed vector
bx, by = x + 40, ty + 80
P.append(grid(bx, by, 1, 6, 22, lambda r, c: BLUE_L, stroke=BLUE, sw=1))
P.append(arrow(bx + 140, by + 11, bx + 178, by + 11))
P.append(box(bx + 182, by - 14, 94, 50, "DNN", 16, fill="#FFFFFF"))
P.append(arrow(bx + 280, by + 11, bx + 318, by + 11))
P.append(grid(bx + 322, by, 1, 4, 22, lambda r, c: PANEL2, stroke=INK, sw=1))
P.append(text(bx, by + 52, "维度事先固定", 13, fill=MUTED))
P.append(text(bx + 322, by + 52, "维度事先固定", 13, fill=MUTED))
P.append(text(x + 24, ty + 186, ["DNN 在语音识别、视觉物体识别上成绩出色；论文还举例：",
                                 "两个隐藏层、二次规模的网络就能给 N 个 N 位数排序（§1）。",
                                 "只要标注数据够多，监督反向传播就能找到参数。"], 14, lh=1.55))
P.append(rect(x + 20, ty + 280, cw - 40, 150, "#FFFFFF", LINE, 1.2, 10))
P.append(text(x + 38, ty + 308, "但很多问题天然是序列，长度事先不知道：", 14, weight=700))
for k, (a, b) in enumerate([("语音识别", "声音帧 → 文字"), ("机器翻译", "英文句子 → 法文句子"), ("问答", "问题的词序列 → 答案的词序列")]):
    P.append(chip(x + 38, ty + 324 + k * 34, 96, 26, a, size=13.5))
    P.append(text(x + 148, ty + 342 + k * 34, b, 14))

# ---------- col 2: plain RNN ----------
x = 60 + cw + 20
P.append(rect(x, ty, cw, th, "#FFFFFF", LINE, 1.2, 12))
P.append(step_badge(x + 34, ty + 32, 2))
P.append(text(x + 58, ty + 38, "普通 RNN：对齐已知时才好用", 17.5, weight=800))
P.append(text(x + 24, ty + 80, "h_{t} = sigm(W^{hx} x_{t} + W^{hh} h_{t−1})", 18, family=MATH))
P.append(text(x + 24, ty + 112, "y_{t} = W^{yh} h_{t}", 18, family=MATH))
P.append(text(x + 24, ty + 140, "每读一个 x_{t} 就吐一个 y_{t}：输入多长，输出就多长", 13.5, fill=MUTED))
# aligned case
sx = x + 40
for k in range(4):
    P.append(chip(sx + k * 70, ty + 166, 50, 28, f"x{k + 1}", size=14, fill=BLUE_LL, stroke=BLUE, color=BLUE))
    P.append(arrow(sx + k * 70 + 25, ty + 196, sx + k * 70 + 25, ty + 222, INK, 1.4))
    P.append(chip(sx + k * 70, ty + 224, 50, 28, f"y{k + 1}", size=14))
P.append(text(sx + 290, ty + 214, ["✓ 一一对应、", "顺序一致"], 13.5, fill=INK, weight=700, lh=1.4))
# hard case: different lengths + crossing
src = ["the", "agreement", "was", "signed"]
tgt = ["l'", "accord", "a", "été", "signé"]
links = [(0, 0), (1, 1), (2, 2), (2, 3), (3, 4)]
y1, y2 = ty + 290, ty + 360
xs = [x + 30 + k * 104 for k in range(4)]
xt = [x + 30 + k * 82 for k in range(5)]
for (a, b) in links:
    P.append(line(xs[a] + 44, y1 + 28, xt[b] + 32, y2, FAINT, 1.3))
for k, s in enumerate(src):
    P.append(chip(xs[k], y1, 88, 28, s, size=13, fill=BLUE_LL, stroke=BLUE, color=BLUE))
for k, s in enumerate(tgt):
    P.append(chip(xt[k], y2, 64, 28, s, size=13))
P.append(text(x + 24, ty + 420, ["✗ 翻译：长度不同（4 词 → 5 词，示意），关系可能复杂、", "　 非单调，RNN 不知道哪一步该输出什么（§2）"], 13.5, weight=600, lh=1.45))

# ---------- col 3: strategy ----------
x = 60 + 2 * (cw + 20)
P.append(rect(x, ty, cw, th, ORANGE_LL, ORANGE, 1.4, 12))
P.append(step_badge(x + 34, ty + 32, 3, ORANGE))
P.append(text(x + 58, ty + 38, "最简单的通用办法：先读成向量", 17.5, weight=800, fill=ORANGE))
fx = x + 30
for k in range(3):
    P.append(chip(fx + k * 40, ty + 84, 32, 30, "x", size=14, fill=BLUE_LL, stroke=BLUE, color=BLUE))
P.append(arrow(fx + 122, ty + 99, fx + 168, ty + 99, BLUE))
P.append(box(fx + 172, ty + 76, 60, 46, "RNN", 14, fill=BLUE_LL, stroke=BLUE, color=BLUE))
P.append(arrow(fx + 236, ty + 99, fx + 262, ty + 99, ORANGE, 2))
P.append(rect(fx + 266, ty + 74, 40, 50, ORANGE, ORANGE, 1, 8))
P.append(ctext(fx + 286, ty + 99, "v", 18, fill="#FFFFFF", weight=800, family=MATH))
P.append(arrow(fx + 310, ty + 99, fx + 336, ty + 99, ORANGE, 2))
P.append(box(fx + 340, ty + 76, 60, 46, "RNN", 14, fill=PANEL2))
P.append(arrow(fx + 404, ty + 99, fx + 426, ty + 99))
P.append(text(fx + 428, ty + 105, "y", 15, weight=700))
P.append(text(x + 24, ty + 158, ["一个 RNN 把输入映射成定长向量，另一个 RNN 把向量", "映射成目标序列（Cho 等 [5] 也采用了这种做法）"], 14, lh=1.55))
P.append(text(x + 24, ty + 228, "难点：长程依赖", 15.5, weight=800))
P.append(text(x + 24, ty + 254, ["输入和对应输出之间隔着整句（图 1），普通 RNN",
                                 "很难训练（论文引 Hochreiter、Bengio 等 [14, 4, 16, 15]）"], 14, lh=1.55))
P.append(text(x + 24, ty + 324, "选择：LSTM", 15.5, weight=800, fill=ORANGE))
P.append(text(x + 24, ty + 350, ["LSTM 已知能学长时间跨度的依赖 [16]，所以",
                                 "“an LSTM may succeed in this setting”（§2）。",
                                 "第二个 LSTM 本质上就是一个以输入句为条件的",
                                 "RNN 语言模型（§1）"], 14, lh=1.55))

# ---------- bottom: related work ----------
ry = ty + th + 20
P.append(rect(60, ry, W - 120, 200, "#FFFFFF", LINE, 1.2, 12))
P.append(text(84, ry + 34, "论文自己列出的相关工作：本文不是第一个“句子 → 向量 → 句子”的模型", 17, weight=800))
items = [("Kalchbrenner & Blunsom 2013 [18]", "最早把整句映射成向量再映射回句子；", "但用卷积编码，会丢掉词序（§4）"),
         ("Cho et al. 2014 [5]", "类 LSTM 的 RNN 编码–解码；", "主要用来给短语系统的候选重新打分"),
         ("Graves 2013 [10] / Bahdanau et al. 2014 [2]", "可微的注意力机制；后者用在翻译上，", "为克服长句变差（表 1：28.45）"),
         ("CTC [11] / Pouget-Abadie et al. [26]", "CTC 假设输入输出单调对齐；", "后者把长句切段翻译以缓解记忆问题")]
iw = (W - 120 - 48 - 3 * 16) / 4
for k, (h, a, b) in enumerate(items):
    x = 84 + k * (iw + 16)
    P.append(rect(x, ry + 52, iw, 128, "#FFFFFF", LINE, 1.1, 10))
    P.append(text(x + 16, ry + 84, h, 13.5, weight=800, fill=MUTED if k else INK))
    P.append(text(x + 16, ry + 116, [a, b], 13.5, lh=1.55))
P.append(text(W - 84, ry + 34, "本文的不同：直接用深 LSTM 做端到端翻译，并靠倒序把它训好", 13.5, fill=ORANGE, weight=700, anchor="end"))

P.append(footer(2))
render("02-why-sequences-are-hard", "".join(P))
