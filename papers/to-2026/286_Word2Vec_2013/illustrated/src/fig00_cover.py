"""00 · 封面：一句话贡献 + 向量空间里的 king − man + woman ≈ queen 作为视觉锚点"""
from lib import *

P = []
# ---------------- left: title block ----------------
P.append(text(60, 92, "论文方法图解 · 共 8 张", 17, fill=MUTED, weight=700))
P.append(text(60, 152, "word2vec", 50, weight=800))
P.append(text(60, 210, "去掉隐藏层，换来百倍数据：词的意思变成可以加减的向量", 26, weight=600))
P.append(text(60, 244, "Tomas Mikolov 等（Google）· arXiv:1301.3781（2013-01）+ arXiv:1310.4546（NIPS 2013）", 13.5, fill=MUTED))

P.append(rect(60, 272, 660, 214, PANEL, LINE, 1.4, 12))
P.append(text(84, 306, "一句话", 15, weight=700))
P.append(text(84, 342, ["神经网络语言模型的大头开销在**非线性隐藏层**和 **V 维 softmax**。",
                        "word2vec 把隐藏层整个去掉，只留一个“查表 + 线性分类器”：",
                        "**CBOW** 用上下文猜中心词，**Skip-gram** 用中心词猜上下文；",
                        "输出层再用**层次 softmax** 或**负采样**，把每步代价从 V 降到 log V 或 k。",
                        "于是能在几十亿到上千亿词上训练，词向量出现了线性的类比结构。"], 16.5, lh=1.6))

P.append(text(60, 518, "目录", 15, weight=700, fill=MUTED))
toc = ["01 方法总览：从 NNLM 到 log-linear", "02 两种架构：CBOW 与 Skip-gram",
       "03 层次 softmax：Huffman 树", "04 负采样：k 个噪声词代替 softmax",
       "05 高频词降采样与短语", "06 向量算术：类比与加法组合",
       "07 结果：准确率、训练成本与速度"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 340, 546 + row * 26, t, 14.5))

# ---------------- right: vector space parallelogram ----------------
rx, ry, rw, rh = 770, 60, 770, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "向量空间里，“关系”是一段可以平移的位移", 18, weight=700))
P.append(text(rx + 24, ry + 64, "示意图（二维草图，不是真实投影）。蓝 = 词向量；橙 = 同一种关系的位移", 13.5, fill=MUTED))

# light grid
gx0, gy0, gw, gh = rx + 40, ry + 90, rw - 80, 400
for i in range(9):
    P.append(line(gx0 + i * gw / 8, gy0, gx0 + i * gw / 8, gy0 + gh, "#EEF2F7", 1))
for i in range(6):
    P.append(line(gx0, gy0 + i * gh / 5, gx0 + gw, gy0 + i * gh / 5, "#EEF2F7", 1))


def dot(x, y, lab, col=BLUE, anchor="start", dx=14, dy=6, w=700):
    return circle(x, y, 8, col, col, 1) + text(x + dx, y + dy, lab, 20, fill=INK, weight=w, anchor=anchor, family=MONO)


man, woman = (gx0 + 110, gy0 + 300), (gx0 + 300, gy0 + 330)
king, queen = (gx0 + 170, gy0 + 110), (gx0 + 360, gy0 + 140)
P.append(path(f"M{man[0]},{man[1]} L{woman[0]-10},{woman[1]-2}", ORANGE, 2.4, arrow=True))
P.append(path(f"M{king[0]},{king[1]} L{queen[0]-10},{queen[1]-2}", ORANGE, 2.4, arrow=True))
P.append(path(f"M{man[0]},{man[1]} L{king[0]+2},{king[1]+10}", FAINT, 1.6, arrow=True, dash="6 5"))
P.append(path(f"M{woman[0]},{woman[1]} L{queen[0]+2},{queen[1]+10}", FAINT, 1.6, arrow=True, dash="6 5"))
P.append(dot(*man, "man", anchor="end", dx=-14))
P.append(dot(*woman, "woman"))
P.append(dot(*king, "king", anchor="end", dx=-14))
P.append(dot(*queen, "queen"))
P.append(text((man[0] + woman[0]) / 2 - 20, man[1] + 44, "性别", 15, fill=ORANGE, weight=700))
P.append(text((king[0] + queen[0]) / 2 - 20, king[1] - 18, "同一段位移", 15, fill=ORANGE, weight=700))

# second relation: country -> capital
fr, pa = (gx0 + 450, gy0 + 270), (gx0 + 570, gy0 + 190)
it, ro = (gx0 + 500, gy0 + 350), (gx0 + 620, gy0 + 270)
P.append(path(f"M{fr[0]},{fr[1]} L{pa[0]-8},{pa[1]+5}", ORANGE, 2.4, arrow=True))
P.append(path(f"M{it[0]},{it[1]} L{ro[0]-8},{ro[1]+5}", ORANGE, 2.4, arrow=True))
P.append(dot(*fr, "France", anchor="end", dx=-14))
P.append(dot(*pa, "Paris"))
P.append(dot(*it, "Italy", anchor="end", dx=-14))
P.append(dot(*ro, "Rome"))
P.append(text(pa[0] - 30, pa[1] - 26, "首都", 15, fill=ORANGE, weight=700))

P.append(rect(rx + 24, ry + 510, rw - 48, 88, BLUE_LL, BLUE, 1.4, 10))
P.append(segs(rx + 44, ry + 546, [("vec(king) − vec(man) + vec(woman)", BLUE, 700), ("  →  最近的词向量是  ", INK, 400),
                                  ("queen", ORANGE, 800)], 19, family=MONO))
P.append(text(rx + 44, ry + 580, "余弦距离找最近邻，并排除三个输入词。这是 1301.3781 引言里的例子；全文的类比测试都按这个方法做（第 6 张）", 13.5, fill=MUTED))

# ---------------- bottom stat cards ----------------
cy = 716
stats = [("2 个", "log-linear 架构：CBOW / Skip-gram", "去掉非线性隐藏层（1301 §3）", BLUE),
         ("V → k + 1", "每个样本的输出层点积次数", "负采样 k = 2–20；层次 softmax 约 log₂V（1310 §2）", ORANGE),
         ("> 1000 亿词 / 天", "单机优化实现的训练量", "1310 §1；1301 报告 16 亿词 < 1 天", INK),
         ("65.6%", "类比测试总准确率", "Skip-gram 1000 维，60 亿词（1301 表 6）", BLUE)]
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
