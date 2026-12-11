"""07 · 结果：表 1 BLEU 条形图（All / No UNK）+ 表 2 训练统计节选 + 训练设置 + 局限"""
from lib import *

P = []
P.append(header("结果：同样数据、相近训练时长，RNNsearch 全面胜过 RNNencdec",
                "灰 = RNNencdec 与 Moses（基于短语的 SMT）；橙 = RNNsearch。英→法，WMT ’14 news-test-2014（3003 句），BLEU",
                7, "实验 · §4 / §5.1 / 表 1 / 表 2 / 附录 B"))

ty = 172
th1 = 436

# ---------- (a) Table 1 ----------
ax, aw = 60, 800
P.append(rect(ax, ty, aw, th1, "#FFFFFF", LINE, 1.2, 12))
P.append(text(ax + 22, ty + 34, "① 测试集 BLEU（表 1）", 17, weight=800))
P.append(text(ax + 22, ty + 58, "实心 = All（全部句子）；浅色 = No UNK（源句和参考译文都不含未知词的句子，且禁止生成 [UNK]）", 13, fill=MUTED))
rows = [("RNNencdec-30", 13.93, 24.19, "g"), ("RNNsearch-30", 21.50, 31.44, "o"),
        ("RNNencdec-50", 17.82, 26.71, "g"), ("RNNsearch-50", 26.75, 34.16, "o"),
        ("RNNsearch-50*", 28.45, 36.15, "o"), ("Moses", 33.30, 35.63, "m")]
bx0 = ax + 170
sc = (aw - 340) / 40
gtop = ty + 82
for v in (0, 10, 20, 30, 40):
    P.append(line(bx0 + v * sc, gtop - 4, bx0 + v * sc, gtop + 6 * 48 - 6, "#EEF2F7", 1))
    P.append(ctext(bx0 + v * sc, gtop + 6 * 48 + 10, str(v), 12, fill=MUTED))
for k, (n, a, b, kind) in enumerate(rows):
    y = gtop + k * 48
    col = ORANGE if kind == "o" else (FAINT if kind == "g" else MUTED)
    P.append(text(bx0 - 14, y + 28, n, 14.5, weight=700, fill=ORANGE if kind == "o" else INK, anchor="end"))
    P.append(rect(bx0, y + 4, a * sc, 18, col, "none", 0, 3))
    P.append(text(bx0 + a * sc + 8, y + 18, f"{a:.2f}", 13, weight=800, fill=col if kind != "g" else MUTED))
    P.append(rect(bx0, y + 24, b * sc, 16, mix(col, "#FFFFFF", 0.6), col, 1, 3))
    P.append(text(bx0 + b * sc + 8, y + 37, f"{b:.2f}", 12.5, fill=MUTED))
P.append(text(bx0 + 41.5 * sc, gtop + 4 * 48 + 18, ["-50*：训练更久，", "直到开发集不再变好"], 12, fill=ORANGE, lh=1.35))
P.append(text(bx0 + 41.5 * sc, gtop + 5 * 48 + 18, ["另用 4.18 亿词", "单语语料"], 12, fill=MUTED, lh=1.35))
P.append(text(ax + 22, ty + th1 - 18, "RNNsearch-30（21.50）已超过 RNNencdec-50（17.82）；No UNK 上 RNNsearch-50* 36.15 高于 Moses 35.63", 13, weight=600))

# ---------- (b) Table 2 ----------
bx, bw = 880, 660
P.append(rect(bx, ty, bw, th1, "#FFFFFF", LINE, 1.2, 12))
P.append(text(bx + 22, ty + 34, "② 训练开销（表 2 节选）", 17, weight=800))
P.append(text(bx + 22, ty + 58, "一次更新 = 一个 minibatch；一个 epoch = 过一遍训练集", 13, fill=MUTED))
hdr = ["模型", "更新（×10⁵）", "epoch", "小时", "GPU"]
cx_ = [bx + 22, bx + 210, bx + 330, bx + 410, bx + 480]
hy = ty + 96
for c, h in zip(cx_, hdr):
    P.append(text(c, hy, h, 13.5, weight=800, fill=MUTED))
P.append(line(bx + 22, hy + 12, bx + bw - 22, hy + 12, LINE, 1.2))
t2 = [("RNNenc-30", "8.46", "6.4", "109", "TITAN BLACK", "g"),
      ("RNNenc-50", "6.00", "4.5", "108", "Quadro K-6000", "g"),
      ("RNNsearch-30", "4.71", "3.6", "113", "TITAN BLACK", "o"),
      ("RNNsearch-50", "2.88", "2.2", "111", "Quadro K-6000", "o"),
      ("RNNsearch-50*", "6.67", "5.0", "252", "Quadro K-6000", "o")]
for k, r in enumerate(t2):
    yy = hy + 44 + k * 40
    if k == 4:
        P.append(rect(bx + 14, yy - 26, bw - 28, 38, ORANGE_LL, "none", 0, 6))
    for c, v in zip(cx_, r[:5]):
        P.append(text(c, yy, v, 14, fill=ORANGE if (r[5] == "o" and c == cx_[0]) else INK,
                      weight=700 if c == cx_[0] or (k == 4 and c == cx_[3]) else 400))
P.append(text(bx + 22, hy + 270, ["· 前四个模型都训练约 110 小时；RNNsearch 的更新次数更少，",
                                  "　BLEU 却更高；-50* 再多训到 252 小时（约 10.5 天，自己算）",
                                  "· 表 2 里模型名写作 RNNenc；正文 §4.2 称 RNNencdec"], 13, lh=1.6))

# ---------- (c) training setup ----------
y2 = ty + th1 + 16
h2 = 832 - y2
cw = 760
P.append(rect(60, y2, cw, h2, PANEL, LINE, 1.2, 12))
P.append(text(82, y2 + 32, "③ 训练设置（§4，附录 B）", 16, weight=800))
setup = [("数据", "WMT ’14 英法平行语料 8.5 亿词，按 Axelrod 等的数据选择缩到 3.48 亿词"),
         ("词表", "每种语言 30,000 个高频词，其余映射为 [UNK]；不做小写化、词干化"),
         ("优化", "minibatch SGD + Adadelta（ε = 10⁻⁶，ρ = 0.95），每批 80 句"),
         ("裁剪", "梯度 L2 范数超过 1 时缩放到 1"),
         ("分桶", "每 20 次更新取 1600 个句对，按长度排序后切成 20 个 minibatch"),
         ("时长", "每个模型约训练 5 天；解码用 beam search")]
for k, (a, b) in enumerate(setup):
    yy = y2 + 62 + k * 25
    P.append(text(82, yy, a, 13.5, weight=800, fill=MUTED))
    P.append(text(130, yy, b, 13.5))

# ---------- (d) limitations ----------
lx = 60 + cw + 20
lw = W - 60 - lx
P.append(rect(lx, y2, lw, h2, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 22, y2 + 32, "④ 局限", 16, weight=800))
lim = [("未知词", ["30,000 词表外全是 [UNK]：All 列 RNNsearch-50 只有", "26.75，Moses 33.30；论文把罕见词列为下一步（§7）"]),
       ("计算量", ["每个目标词要给每个源词打分，共 T_{x} × T_{y} 次；翻译句子", "多为 15–40 词，问题不大，别的任务可能受限（§6.1）"]),
       ("范围", ["只评测了英→法一个语言对，单个模型；", "没有用额外的单语语料（§4）"])]
for k, (a, b) in enumerate(lim):
    yy = y2 + 62 + k * 50
    P.append(text(lx + 22, yy, a, 13.5, weight=800, fill=ORANGE))
    P.append(text(lx + 84, yy, b, 13.5, lh=1.5))

P.append(footer(7))
render("07-results", "".join(P))
