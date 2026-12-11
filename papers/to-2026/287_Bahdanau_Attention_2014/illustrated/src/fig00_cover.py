"""00 · 封面：一句话贡献 + “生成一个目标词时回头软搜索源句”的视觉锚点 + 关键数字"""
from lib import *

P = []
# ---------------- left: title block ----------------
P.append(text(60, 92, "论文方法图解 · 共 8 张", 17, fill=MUTED, weight=700))
P.append(text(60, 150, "Bahdanau Attention", 48, weight=800))
P.append(tag(566, 122, "RNNsearch", fill=ORANGE, size=16, h=30, pad=12))
P.append(text(60, 204, "不再把整句压成一个向量：每生成一个词，都回头软搜索源句", 25, weight=600))
P.append(text(60, 238, "Bahdanau、Cho、Bengio · Neural Machine Translation by Jointly Learning to Align and Translate", 13.5, fill=MUTED))
P.append(text(60, 258, "arXiv:1409.0473（首次公开 2014-09-01；本图解依据 v7）· ICLR 2015", 13.5, fill=MUTED))

P.append(rect(60, 282, 660, 222, PANEL, LINE, 1.4, 12))
P.append(text(84, 316, "一句话", 15, weight=700))
P.append(text(84, 352, ["之前的编码器–解码器把整句源语言压成**一个定长向量 c**，",
                        "句子一长，翻译质量就明显下降。本文让编码器（**双向 RNN**）",
                        "给每个源词留一个 **annotation** h_{j}；解码器每生成一个目标词 y_{i}，",
                        "先用对齐模型给所有 h_{j} 打分，softmax 成权重 α_{ij}，",
                        "再加权求和得到这一步专用的**上下文向量** c_{i}。对齐和翻译一起训练。"], 16.5, lh=1.6))

P.append(text(60, 536, "目录", 15, weight=700, fill=MUTED))
toc = ["01 方法总览：一个 c → 每步一个 c_{i}", "02 定长向量瓶颈：句子越长越差",
       "03 编码器：双向 RNN 与 annotation", "04 对齐模型：e_{ij}、α_{ij}、c_{i}",
       "05 解码一步：GRU + deep output", "06 软对齐：可视化与非单调对齐",
       "07 结果：BLEU、训练开销与局限"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 340, 564 + row * 26, t, 14.5))

# ---------------- right: soft search visual ----------------
rx, ry, rw, rh = 770, 60, 770, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "生成 “zone” 这一步：回头看整句源语言", 18, weight=700))
P.append(text(rx + 24, ry + 64, "示意图（权重是示意值）。例句取自论文图 3(a)。蓝 = 源词的 annotation；橙 = 注意力权重与上下文", 13.5, fill=MUTED))

# decoder (target) row on top
tgt = ["L'", "accord", "sur", "la", "zone"]
tw, tgap = 104, 14
tx0 = rx + (rw - (len(tgt) * tw + (len(tgt) - 1) * tgap)) / 2
ty0 = ry + 108
for k, t in enumerate(tgt):
    x = tx0 + k * (tw + tgap)
    cur = (t == "zone")
    P.append(rect(x, ty0, tw, 40, ORANGE_L if cur else PANEL2, ORANGE if cur else LINE, 1.8 if cur else 1.2, 8))
    P.append(ctext(x + tw / 2, ty0 + 20, t, 17, fill=ORANGE if cur else INK, weight=700, family=MONO))
P.append(text(tx0 - 14, ty0 + 26, "译文 y", 14, fill=MUTED, weight=600, anchor="end"))

# context vector c_i
zx = tx0 + 4 * (tw + tgap) + tw / 2
cxy = (zx, ry + 250)
P.append(rect(cxy[0] - 46, cxy[1] - 22, 92, 44, ORANGE, ORANGE, 1, 10))
P.append(ctext(cxy[0], cxy[1], "c_{i}", 20, fill="#FFFFFF", weight=800, family=MATH))
P.append(arrow(cxy[0], cxy[1] - 24, cxy[0], ty0 + 44, ORANGE, 2.2))
P.append(text(cxy[0] - 60, cxy[1] + 6, "c_{i} = Σ_{j} α_{ij} h_{j}", 17, fill=ORANGE, weight=700, family=MATH, anchor="end"))

# source annotations row
src = ["The", "agreement", "on", "the", "European", "Economic", "Area", "was", "signed"]
wts = [0.01, 0.02, 0.01, 0.03, 0.06, 0.12, 0.68, 0.05, 0.02]
sw_, sgap = 74, 8
sx0 = rx + (rw - (len(src) * sw_ + (len(src) - 1) * sgap)) / 2
sy0 = ry + 430
for k, (s, a) in enumerate(zip(src, wts)):
    x = sx0 + k * (sw_ + sgap)
    cx = x + sw_ / 2
    # line from annotation up to c_i, width ~ weight
    P.append(path(f"M{cx},{sy0 - 36} C{cx},{sy0 - 100} {cxy[0]},{cxy[1] + 90} {cxy[0]},{cxy[1] + 24}",
                  ORANGE, round(0.8 + a * 11, 1), opacity=round(0.25 + a * 0.9, 2)))
    P.append(rect(x, sy0, sw_, 48, BLUE_L, BLUE, 1.3, 8))
    P.append(ctext(cx, sy0 + 24, f"h_{{{k + 1}}}", 17, fill=BLUE, weight=700, family=MATH))
    P.append(ctext(cx, sy0 + 72, s, 13 if len(s) > 7 else 14, fill=INK, family=MONO))
    P.append(ctext(cx, sy0 - 16, f"{a:.2f}", 12.5, fill=ORANGE, weight=700))
P.append(text(sx0, sy0 - 60, "α_{ij}（示意）", 13.5, fill=ORANGE, weight=700))
P.append(text(sx0 - 10, sy0 + 30, "源句 x", 14, fill=MUTED, weight=600, anchor="end"))

P.append(rect(rx + 24, ry + 528, rw - 48, 70, BLUE_LL, BLUE, 1.4, 10))
P.append(text(rx + 44, ry + 556, "每个目标词都有自己的一组权重 α_{i1}, …, α_{iTx}，和为 1；", 15.5, weight=600))
P.append(text(rx + 44, ry + 582, "英语 European Economic Area 在法语里倒过来：zone économique européenne（第 6 张）", 14, fill=MUTED))

# ---------------- bottom stat cards ----------------
cy = 716
stats = [("26.75 vs 17.82", "RNNsearch-50 vs RNNencdec-50", "全部测试句 BLEU（表 1，“All” 列）", ORANGE),
         ("36.15 vs 35.63", "RNNsearch-50* vs Moses", "不含未知词的句子（表 1，“No UNK” 列）", ORANGE),
         ("30,000", "每种语言的词表（shortlist）", "其余词一律映射成 [UNK]（§4.1）", INK),
         ("ICLR 2015", "会议论文", "英→法，WMT ’14；各模型约训练 5 天（§4）", BLUE)]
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
