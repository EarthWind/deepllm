"""01 · 方法总览：NNLM / RNNLM 的开销在哪（1301 §2），去掉非线性隐藏层得到 log-linear 模型（1301 §3）"""
from lib import *

P = []
P.append(header("方法总览：开销在隐藏层，那就把隐藏层去掉",
                "灰 = 之前的神经网络语言模型（1301 §2）；蓝 = word2vec 的两个 log-linear 模型（1301 §3）；橙 = 输出层加速（1310 §2）",
                1, "全流程"))

# ---------- left: NNLM stack ----------
lx, ly, lw = 60, 182, 470
P.append(rect(lx, ly, lw, 496, PANEL, LINE, 1.2, 12))
P.append(text(lx + 22, ly + 36, "前馈 NNLM（Bengio 2003）", 18, weight=800, fill=MUTED))
P.append(text(lx + 22, ly + 62, "用前 N 个词预测下一个词，词向量是副产品", 14, fill=MUTED))
layers = [("输入：前 N 个词（1-of-V 编码）", "N 个 one-hot，只是查表", "#FFFFFF", LINE, INK),
          ("投影层 P：N × D", "共享投影矩阵，代价 N × D", "#FFFFFF", LINE, INK),
          ("非线性隐藏层 H（tanh）", "稠密矩阵乘，代价 N × D × H", ORANGE_LL, ORANGE, ORANGE),
          ("输出层：V 维 softmax", "代价 H × V；层次 softmax 后约 H × log₂V", "#FFFFFF", LINE, INK)]
by = ly + 80
for i, (a, b, fl, st, col) in enumerate(layers):
    y = by + i * 98
    P.append(box(lx + 40, y, lw - 80, 68, a, 16.5, fill=fl, stroke=st, color=col, sub=b, sub_size=13.5))
    if i < 3:
        P.append(arrow(lx + lw / 2, y + 70, lx + lw / 2, y + 96, INK, 1.6))
P.append(text(lx + 22, ly + 478, "典型取值：N = 10，P = 500–2000，H = 500–1000（1301 §2.1）", 13.5, fill=MUTED))

# ---------- middle: arrow + idea ----------
mx = lx + lw + 18
P.append(rect(mx, 350, 150, 150, "#FFFFFF", BLUE, 1.6, 12))
P.append(ctext(mx + 75, 388, "去掉", 17, weight=800, fill=BLUE))
P.append(ctext(mx + 75, 416, "非线性隐藏层", 17, weight=800, fill=BLUE))
P.append(ctext(mx + 75, 456, ["简单模型 +", "大得多的数据"], 14, fill=INK))
P.append(arrow(mx - 14, 425, mx - 2, 425, INK, 1.6))
P.append(arrow(mx + 152, 425, mx + 172, 425, INK, 1.6))

# ---------- right: log-linear ----------
rx = mx + 176
rw = W - 60 - rx
P.append(rect(rx, ly, rw, 496, BLUE_LL, BLUE, 1.4, 12))
P.append(text(rx + 22, ly + 36, "log-linear 模型（word2vec）", 18, weight=800, fill=BLUE))
P.append(text(rx + 22, ly + 62, "只剩“查词向量 → 线性打分”，词向量本身就是目标", 14, fill=INK))
cw2 = (rw - 66) / 2
for i, (name, src, how, q) in enumerate([
        ("CBOW", "1301 §3.1", ["上下文 8 个词（前 4 后 4）", "向量取平均 → 预测中心词", "词序不影响投影（词袋）"],
         "Q = N × D + D × log₂V"),
        ("Skip-gram", "1301 §3.2", ["中心词 → 预测窗口内的词", "窗口最大 C（实验用 C = 10）", "远处的词采样得更少"],
         "Q = C × (D + D × log₂V)")]):
    x = rx + 22 + i * (cw2 + 22)
    P.append(rect(x, ly + 84, cw2, 236, "#FFFFFF", BLUE, 1.4, 10))
    P.append(text(x + 18, ly + 118, name, 22, weight=800, fill=BLUE))
    P.append(text(x + cw2 - 16, ly + 118, src, 13, fill=MUTED, anchor="end"))
    for j, s in enumerate(how):
        P.append(text(x + 18, ly + 156 + j * 30, "· " + s, 15))
    P.append(rect(x + 14, ly + 260, cw2 - 28, 44, PANEL2, LINE, 1, 8))
    P.append(ctext(x + cw2 / 2, ly + 282, q, 16, weight=700, family=MONO))

P.append(rect(rx + 22, ly + 334, rw - 44, 144, ORANGE_LL, ORANGE, 1.4, 10))
P.append(text(rx + 42, ly + 366, "剩下的瓶颈是 V 维 softmax：1301 用层次 softmax，1310 再加两招", 16, weight=800, fill=ORANGE))
outs = [("层次 softmax", "Huffman 树，代价约 log₂V（第 3 张）"),
        ("负采样 NEG", "1 个正例 + k 个噪声词，代价 k + 1（第 4 张）"),
        ("高频词降采样", "直接丢掉大部分 the / a / in（第 5 张）")]
for j, (a, b) in enumerate(outs):
    P.append(text(rx + 42, ly + 400 + j * 28, a, 15.5, weight=700, fill=INK))
    P.append(text(rx + 190, ly + 400 + j * 28, b, 15))

# ---------- bottom: complexity table ----------
ty = 728
P.append(text(60, ty, "每个训练样本的代价 Q（总代价 O = E × T × Q：E 轮、T 个训练词；1301 式 1–5）", 16, weight=700))
cols = [("NNLM", "N×D + N×D×H + H×V", "N×D×H 占大头", MUTED),
        ("RNNLM", "H×H + H×V", "H×H 占大头", MUTED),
        ("CBOW", "N×D + D×log₂V", "没有 H", BLUE),
        ("Skip-gram", "C×(D + D×log₂V)", "没有 H", BLUE)]
cw4 = (W - 120 - 3 * 16) / 4
for i, (n, f, note, col) in enumerate(cols):
    x = 60 + i * (cw4 + 16)
    P.append(rect(x, ty + 16, cw4, 102, "#FFFFFF", col if col == BLUE else LINE, 1.3, 10))
    P.append(text(x + 18, ty + 48, n, 18, weight=800, fill=col if col == BLUE else INK))
    P.append(text(x + cw4 - 16, ty + 48, note, 13.5, fill=col if col == BLUE else MUTED, anchor="end", weight=600))
    P.append(text(x + 18, ty + 90, f, 17, family=MONO, weight=600))

P.append(footer(1))
render("01-method-overview", "".join(P))
