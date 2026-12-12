"""00 · 封面：一句话贡献 + “倒序读入 → 定长向量 v → 逐词写出”的视觉锚点 + 关键数字"""
from lib import *

P = []
# ---------------- left: title block ----------------
P.append(text(60, 92, "论文方法图解 · 共 8 张", 17, fill=MUTED, weight=700))
P.append(text(60, 150, "Seq2Seq", 48, weight=800))
P.append(tag(292, 120, "LSTM 编码器–解码器", fill=ORANGE, size=16, h=30, pad=12))
P.append(text(60, 204, "一个 LSTM 把句子读成定长向量，另一个 LSTM 从向量写出译文", 23, weight=600))
P.append(text(60, 238, "Sutskever、Vinyals、Le（Google）· Sequence to Sequence Learning with Neural Networks", 13.5, fill=MUTED))
P.append(text(60, 258, "arXiv:1409.3215（首次公开 2014-09-10；本图解依据 v3，2014-12-14）· NIPS 2014", 13.5, fill=MUTED))

P.append(rect(60, 282, 660, 222, PANEL, LINE, 1.4, 12))
P.append(text(84, 316, "一句话", 15, weight=700))
P.append(text(84, 352, ["普通 DNN 只能处理**定长**的输入和输出，翻译却是变长序列到变长序列。",
                        "本文用一个 **4 层 LSTM** 把源句读成一个 **8000 个数的向量 v**，",
                        "再用另一个 4 层 LSTM 以 v 为条件逐词生成译文，遇到 **<EOS>** 停止。",
                        "关键技巧只有一个：把**源句的词序倒过来**。WMT ’14 英→法上",
                        "5 个 LSTM 集成直接翻译得到 **34.81 BLEU**，超过短语系统基线 33.30。"], 16.5, lh=1.6))

P.append(text(60, 536, "目录", 15, weight=700, fill=MUTED))
toc = ["01 方法总览：读 → v → 写", "02 为什么序列难：DNN 要定长",
       "03 LSTM 与深度：4 层、8000 维、384M", "04 源句倒序：最短距离 T+1 → 2",
       "05 解码与重排序：beam search", "06 句向量与长句表现",
       "07 结果与训练：表 1、表 2、8 GPU"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 340, 564 + row * 26, t, 14.5))

# ---------------- right: visual ----------------
rx, ry, rw, rh = 770, 60, 770, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "论文图 1 的流程：先读完整句，再一个词一个词地写", 18, weight=700))
P.append(text(rx + 24, ry + 64, "示意图。源句 “A B C” 倒序读入；蓝 = 编码器；橙 = 句向量 v；黑 = 解码器", 13.5, fill=MUTED))

# encoder column (bottom-left), decoder (top-right)
bw, bh, gap = 70, 52, 14
ex0, ey = rx + 30, ry + 340
src = ["C", "B", "A", "<EOS>"]
for k, s in enumerate(src):
    x = ex0 + k * (bw + gap)
    P.append(rect(x, ey, bw, bh, BLUE_L, BLUE, 1.5, 9))
    P.append(ctext(x + bw / 2, ey + bh / 2, "LSTM", 15, fill=BLUE, weight=700))
    P.append(arrow(x + bw / 2, ey + bh + 44, x + bw / 2, ey + bh + 4, BLUE, 1.6))
    P.append(ctext(x + bw / 2, ey + bh + 60, s, 16, fill=BLUE, weight=700, family=MONO))
    if k:
        P.append(arrow(x - gap + 1, ey + bh / 2, x - 2, ey + bh / 2, BLUE, 1.6))
P.append(text(ex0, ey + bh + 100, "编码器：倒着读 “A B C”", 14, fill=BLUE, weight=700))

vx, vy = ex0 + 3 * (bw + gap) + bw / 2 - 48, ey - 170
P.append(rect(vx, vy, 96, 120, ORANGE, ORANGE, 1, 12))
P.append(ctext(vx + 48, vy + 46, "v", 34, fill="#FFFFFF", weight=800, family=MATH))
P.append(ctext(vx + 48, vy + 90, "8000 个数", 13.5, fill="#FFFFFF", weight=700))
P.append(arrow(vx + 48, ey - 4, vx + 48, vy + 124, ORANGE, 2.2))
P.append(text(vx + 56, ey - 20, "最终状态", 12.5, fill=ORANGE, weight=700))

tgt_out = ["W", "X", "Y", "Z", "<EOS>"]
dx0, dy = vx + 118, vy + 34
dbw, dgap = 64, 9
P.append(arrow(vx + 98, dy + bh / 2, dx0 - 4, dy + bh / 2, ORANGE, 2.2))
for k, s in enumerate(tgt_out):
    x = dx0 + k * (dbw + dgap)
    P.append(rect(x, dy, dbw, bh, PANEL2, INK, 1.5, 9))
    P.append(ctext(x + dbw / 2, dy + bh / 2, "LSTM", 14, fill=INK, weight=700))
    P.append(arrow(x + dbw / 2, dy - 4, x + dbw / 2, dy - 38, INK, 1.6))
    P.append(ctext(x + dbw / 2, dy - 54, s, 16, fill=ORANGE if s == "<EOS>" else INK, weight=700, family=MONO))
    if k:
        P.append(arrow(x - dgap + 1, dy + bh / 2, x - 2, dy + bh / 2, INK, 1.6))
        # feed previous output back as input
        P.append(path(f"M{x - dgap - dbw / 2 + 14},{dy - 30} C{x - 10},{dy - 30} {x + 4},{dy + bh + 40} {x + dbw / 2},{dy + bh + 4}",
                      FAINT, 1.2, arrow=True, dash="3 3"))
P.append(text(dx0, dy + bh + 74, ["解码器：上一步输出作为下一步输入，", "写出 <EOS> 就停"], 14, fill=INK, weight=700, lh=1.45))

P.append(rect(rx + 24, ry + 528, rw - 48, 70, ORANGE_LL, ORANGE, 1.4, 10))
P.append(text(rx + 44, ry + 556, "整句信息只能经过 v 传给解码器：没有注意力，也没有对齐", 15.5, weight=600))
P.append(text(rx + 44, ry + 582, "倒序后 A 离它的译文 W 最近，“建立联系”更容易（§3.3，第 4 张）", 14, fill=MUTED))

# ---------------- bottom stat cards ----------------
cy = 716
stats = [("34.81 vs 33.30", "5 个倒序 LSTM 集成 vs SMT 基线", "直接翻译，beam 12（表 1）", ORANGE),
         ("36.5", "给 SMT 的 1000-best 重排序", "WMT ’14 最好成绩 37.0（表 2）", ORANGE),
         ("25.9 → 30.6", "单个 LSTM，源句倒序前后", "困惑度 5.8 → 4.7（§3.3）", BLUE),
         ("384M", "参数；4 层 × 1000 单元", "词表 源 160k / 目标 80k（§3.1、§3.4）", INK)]
cw = (W - 120 - 3 * 20) / 4
for i, (big, lab, sub, col) in enumerate(stats):
    x = 60 + i * (cw + 20)
    P.append(rect(x, cy, cw, 124, "#FFFFFF", LINE, 1.2, 12))
    P.append(text(x + 22, cy + 52, big, 30, weight=800, fill=col))
    P.append(text(x + 22, cy + 84, lab, 15, weight=600))
    P.append(text(x + 22, cy + 110, sub, 13, fill=MUTED))

P.append(text(60, H - 22, SOURCE, 13, fill=FAINT))
P.append(text(W - 60, H - 22, f"00 / {TOTAL_PAGES:02d}", 15, fill=MUTED, weight=600, anchor="end"))
render("00-cover", "".join(P))
