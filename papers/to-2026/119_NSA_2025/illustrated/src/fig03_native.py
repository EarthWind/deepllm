"""03 · 为什么要原生稀疏：§2.1 两个错觉、§2.2 两个迷思、梯度怎样流（top-n 不可导）、§6.1 试过的替代方案（图 7）"""
from lib import *

P = []
P.append(header("为什么要“原生”：只在推理时稀疏，往往不快、会掉分、也训练不了",
                 "§2：现有稀疏方法的四个问题；§3.3.3、§6.1：NSA 怎样让稀疏结构从预训练开始学，以及作者试过但放弃的选法",
                 3, "03 · 原生稀疏的动机"))
TOP = 176
cw = (W - 120 - 18) / 2

# ---------------- §2.1 ----------------
P.append(rect(60, TOP, cw, 300, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, TOP + 32, "§2.1 错觉：省了计算，不等于省了时间", 16, weight=800))
P.append(text(80, TOP + 64, "① 只在一个阶段稀疏（灰 = 仍接近全注意力的开销）", 13.5, weight=700))
rows = [("H2O 等", [(FAINT, "预填充：先算完整注意力图"), (BLUE, "解码：稀疏")]),
        ("MInference", [(BLUE, "预填充：稀疏"), (FAINT, "解码：全量")]),
        ("NSA", [(BLUE, "预填充：稀疏"), (BLUE, "解码：稀疏")])]
for i, (nm, segs) in enumerate(rows):
    y = TOP + 80 + i * 32
    P.append(text(80, y + 17, nm, 13, weight=700 if nm == "NSA" else 400, fill=BLUE if nm == "NSA" else INK))
    for k, (col, lab) in enumerate(segs):
        x = 190 + k * 260
        P.append(rect(x, y + 2, 250, 22, mix("#FFFFFF", col, 0.25), col, 1.2, 4))
        P.append(ctext(x + 125, y + 13, lab, 12, fill=INK))
P.append(text(80, TOP + 196, "书籍摘要、代码补全是预填充主导；长思维链是解码主导。只优化一头总有一头慢。", 12.5, fill=MUTED))
P.append(text(80, TOP + 232, "② 和 GQA / MQA 不兼容", 13.5, weight=700))
P.append(text(80, TOP + 256, wrap("Quest 等方法每个头各选各的 KV 块。GQA 下一组头共享一份 KV，解码要读的是组内所有头选择的并集：计算省了，访存没省多少（第 02 页 ③：差约 7.4 倍）。", cw - 40, 12.5), 12.5, lh=1.5))

# ---------------- §2.2 ----------------
RX = 60 + cw + 18
P.append(rect(RX, TOP, cw, 300, "#FFFFFF", LINE, 1.2, 12))
P.append(text(RX + 20, TOP + 32, "§2.2 迷思：推理时能稀疏，不等于能训练", 16, weight=800))
P.append(text(RX + 20, TOP + 64, "③ 事后稀疏会掉分", 13.5, weight=700))
bx, by, bw = RX + 20, TOP + 78, cw - 200
P.append(rect(bx, by, bw, 24, PANEL2, LINE, 1, 4))
P.append(rect(bx, by, bw * 0.7, 24, mix("#FFFFFF", BLUE, 0.35), "none", 0, 4))
P.append(ctext(bx + bw * 0.35, by + 12, "top 20% 的 key 只覆盖约 70% 的注意力权重", 12, weight=700))
P.append(text(bx + bw + 10, by + 16, "剩下 30% 被丢掉", 12, fill=MUTED))
P.append(text(RX + 20, by + 46, wrap("论文引用 MagicPIG 的结论。模型偏离了预训练时的优化轨迹，检索头之类的结构很容易被剪坏。", cw - 40, 12.5), 12.5, lh=1.5))
P.append(text(RX + 20, TOP + 170, "④ 训练不起来", 13.5, weight=700))
items = [("不可导的部件", "ClusterKV 的 k-means、MagicPIG 的 SimHash 是离散操作，梯度传不到选择过程"),
         ("反向传播低效", "HashAttention 按单个 token 挑选，要零散地读大量 token，用不上 FlashAttention 的按块计算")]
for i, (a, b) in enumerate(items):
    y = TOP + 186 + i * 50
    P.append(chip(RX + 20, y, 120, 26, a, ORANGE_LL, ORANGE_L, ORANGE, 12, 700))
    P.append(text(RX + 152, y + 17, wrap(b, cw - 160, 12.5), 12.5, lh=1.4))

# ---------------- gradient flow ----------------
y2 = TOP + 318
GW = 860
P.append(rect(60, y2, GW, 356, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, y2 + 32, "NSA 里梯度怎样流：top-n 不可导，但选块的质量会被间接训练", 16, weight=800))
x0, yy = 90, y2 + 56
P.append(box(x0, yy + 70, 90, 44, "输入 x", 14, "#FFFFFF", INK, 1.4, 8, INK, 700))
# compression path
P.append(box(x0 + 150, yy, 150, 50, "压缩 K/V + φ", 13.5, ORANGE_LL, ORANGE, 1.6, 8, ORANGE, 700, sub="可学习", sub_size=11.5))
P.append(box(x0 + 350, yy, 150, 50, "压缩注意力", 13.5, ORANGE_LL, ORANGE, 1.6, 8, ORANGE, 700, sub="o_cmp", sub_size=11.5))
# score + topk
P.append(box(x0 + 350, yy + 92, 150, 50, "块分数 p^{slc}", 13.5, "#FFFFFF", ORANGE, 1.4, 8, ORANGE, 700, sub="式 8–10", sub_size=11.5))
P.append(box(x0 + 550, yy + 92, 120, 50, "top-n", 14, "#FFFFFF", INK, 1.6, 8, INK, 700, dash="5 4", sub="离散，不可导", sub_size=11.5))
P.append(box(x0 + 550, yy + 184, 120, 50, "选择注意力", 13.5, BLUE_LL, BLUE, 1.6, 8, BLUE, 700, sub="o_slc", sub_size=11.5))
P.append(box(x0 + 150, yy + 184, 150, 50, "选择 / 滑窗 K/V", 13.5, BLUE_LL, BLUE, 1.6, 8, BLUE, 700, sub="可学习", sub_size=11.5))
P.append(box(x0 + 720, yy + 92, 50, 50, "Σ", 18, "#FFFFFF", INK, 1.6, 25, INK, 700))
P.append(arrow(x0 + 92, yy + 84, x0 + 148, yy + 30, INK, 1.4))
P.append(arrow(x0 + 92, yy + 100, x0 + 148, yy + 204, INK, 1.4))
P.append(arrow(x0 + 302, yy + 25, x0 + 348, yy + 25, ORANGE, 1.5))
P.append(arrow(x0 + 425, yy + 52, x0 + 425, yy + 90, ORANGE, 1.5, dash="4 3"))
P.append(arrow(x0 + 502, yy + 117, x0 + 548, yy + 117, INK, 1.5, dash="4 3"))
P.append(arrow(x0 + 610, yy + 144, x0 + 610, yy + 182, INK, 1.5, dash="4 3"))
P.append(text(x0 + 618, yy + 168, "下标", 11.5, fill=MUTED))
P.append(arrow(x0 + 302, yy + 209, x0 + 548, yy + 209, BLUE, 1.5))
P.append(path(f"M {x0 + 502} {yy + 25} L {x0 + 745} {yy + 25} L {x0 + 745} {yy + 90}", ORANGE, 1.5, arrow=True))
P.append(path(f"M {x0 + 672} {yy + 209} L {x0 + 745} {yy + 209} L {x0 + 745} {yy + 144}", BLUE, 1.5, arrow=True))
P.append(text(x0 + 738, yy + 70, "g^{cmp}", 11.5, fill=ORANGE, weight=700, anchor="end"))
P.append(text(x0 + 752, yy + 168, "g^{slc}", 11.5, fill=BLUE, weight=700))
P.append(text(80, y2 + 316, wrap("实线：梯度能回传；虚线：只传下标，不传梯度。压缩分支为了让自己的输出有用而学会关注重要的块，它的注意力分数又直接决定选哪些块；滑窗分支（图中省略）单独承担局部信息。", GW - 40, 12.5), 12.5, lh=1.45))

# ---------------- §6.1 alternatives ----------------
AX = 60 + GW + 18
AW = W - 60 - AX
P.append(rect(AX, y2, AW, 356, PANEL, LINE, 1.2, 12))
P.append(text(AX + 20, y2 + 32, "作者试过、放弃了的选法（§6.1，图 7）", 16, weight=800))
alts = [("按 key 聚类（ClusterKV 式）", "聚类开销大；类大小不均，MoE 专家并行下负载更不均；要定期重新聚类"),
        ("辅助损失学打分（SeerAttention 式）", "额外 query 和代表 key，用 KL 拟合块内平均注意力：算子开销大，loss 更差"),
        ("无参数启发式（Quest 式）", "query 与块内 key 逐维 min / max 打分：召回低，loss 更差；先全注意力热身 1000 步也不行")]
yy = y2 + 62
for a, b in alts:
    P.append(text(AX + 20, yy + 4, a, 13.5, weight=700))
    lines = wrap(b, AW - 40, 12.5)
    P.append(text(AX + 20, yy + 26, lines, 12.5, fill=MUTED, lh=1.4))
    yy += 34 + 17.5 * len(lines) + 6
P.append(text(AX + 20, y2 + 316, wrap("后两种在 3B 模型上和 NSA、全注意力比了训练 loss，都比 NSA 高；图 7 只给了曲线，没有数值。", AW - 40, 12), 12, fill=INK, lh=1.4))
P.append(footer(3))
render("03-why-native", "".join(P))
