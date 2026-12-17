"""06 · 长上下文：LongBench（表 2）、64k 大海捞针（图 5）、稀疏基线的预算设定"""
from lib import *

P = []
P.append(header("长上下文：同样的 token 预算下，NSA 比所有推理时稀疏方法都好，也比全注意力高",
                 "表 2：LongBench，所有稀疏方法每个 query 都只看 2560 个 token（含开头 128 个、最近 512 个）；图 5：64k 大海捞针",
                 6, "06 · 长上下文"))
TOP = 176

cols = ["MFQA-en", "MFQA-zh", "Qasper", "HPQ", "2Wiki", "GovRpt", "Dur", "PassR-en", "PassR-zh", "LCC", "平均"]
groups = [("单文档 QA", 0, 3), ("多文档 QA", 3, 7), ("合成", 7, 9), ("代码", 9, 10), ("", 10, 11)]
data = [("H2O", [0.428, 0.429, 0.308, 0.112, 0.101, 0.231, 0.208, 0.704, 0.421, 0.092, 0.303]),
        ("InfLLM", [0.474, 0.517, 0.356, 0.306, 0.250, 0.277, 0.257, 0.766, 0.486, 0.143, 0.383]),
        ("Quest", [0.495, 0.561, 0.365, 0.295, 0.245, 0.293, 0.257, 0.792, 0.478, 0.135, 0.392]),
        ("Exact-Top", [0.502, 0.605, 0.397, 0.321, 0.288, 0.316, 0.291, 0.810, 0.548, 0.156, 0.423]),
        ("全注意力", [0.512, 0.623, 0.409, 0.350, 0.305, 0.324, 0.294, 0.830, 0.560, 0.163, 0.437]),
        ("NSA", [0.503, 0.624, 0.432, 0.437, 0.356, 0.307, 0.341, 0.905, 0.550, 0.232, 0.469])]
TW = W - 120
P.append(rect(60, TOP, TW, 340, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, TOP + 32, "LongBench（表 2）：灰色深浅 = 该列内排名，粗体加框 / 实心蓝 = 该列最高", 17, weight=800))
lx, c0 = 80, 210
cw = (TW - (c0 - 60) - 30) / len(cols)
gy = TOP + 62
for name, a, b in groups:
    if name:
        P.append(line(c0 + a * cw + 6, gy + 6, c0 + b * cw - 6, gy + 6, MUTED, 1))
        P.append(ctext(c0 + (a + b) / 2 * cw, gy - 4, name, 12, fill=MUTED, weight=700))
for j, cn in enumerate(cols):
    P.append(ctext(c0 + j * cw + cw / 2, gy + 24, cn, 12.5, fill=INK, weight=800 if cn == "平均" else 600))
for i, (m, vals) in enumerate(data):
    y = gy + 36 + i * 36
    ours = m == "NSA"
    P.append(text(lx, y + 24, m, 14, weight=800 if ours else 500, fill=BLUE if ours else (INK if m == "全注意力" else MUTED)))
    for j, v in enumerate(vals):
        col_vals = sorted({d[1][j] for d in data})
        rank = col_vals.index(v) / (len(col_vals) - 1)
        best = v == max(d[1][j] for d in data)
        if ours:
            fill, tc = (BLUE, "#FFFFFF") if best else (BLUE_L, INK)
        else:
            fill, tc = mix("#FFFFFF", FAINT, 0.12 + 0.5 * rank), INK
        P.append(rect(c0 + j * cw + 3, y + 3, cw - 6, 30, fill, INK if (best and not ours) else "none", 1.4 if (best and not ours) else 0, 4))
        P.append(ctext(c0 + j * cw + cw / 2, y + 18, f"{v:.3f}", 13, weight=800 if best else 400, fill=tc))
P.append(text(80, TOP + 326, "论文说去掉了几个所有模型得分都很低的子集，没有列出是哪些；列分组按论文表头", 12, fill=MUTED))

# ---------------- bottom: deltas ----------------
by = TOP + 358
BW = 760
P.append(rect(60, by, BW, 316, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, by + 32, "NSA 相对全注意力的差（表 2）", 16, weight=800))
fa, ns = data[4][1], data[5][1]
zx = 80 + 150 + 210
sc = 1900
for j, cn in enumerate(cols):
    y = by + 52 + j * 23
    d = ns[j] - fa[j]
    P.append(text(80, y + 12, cn, 12, weight=800 if cn == "平均" else 400))
    if d >= 0:
        P.append(rect(zx, y + 2, d * sc, 13, BLUE, "none", 0, 2))
        P.append(text(zx + d * sc + 6, y + 12, f"+{d:.3f}", 11.5, fill=BLUE, weight=700))
    else:
        P.append(rect(zx + d * sc, y + 2, -d * sc, 13, ORANGE, "none", 0, 2))
        P.append(text(zx + d * sc - 6, y + 12, f"{d:.3f}", 11.5, fill=ORANGE, weight=700, anchor="end"))
P.append(line(zx, by + 48, zx, by + 52 + 11 * 23, INK, 1))

# ---------------- NIAH ----------------
NX = 60 + BW + 18
NW = 420
P.append(rect(NX, by, NW, 316, "#FFFFFF", LINE, 1.2, 12))
P.append(text(NX + 20, by + 32, "64k 大海捞针（图 5）", 16, weight=800))
P.append(text(NX + 20, by + 54, "针放在任意深度、任意长度，全部找对", 12.5, fill=MUTED))
lens = ["1K", "8K", "15K", "22K", "29K", "36K", "43K", "50K", "57K", "64K"]
gx, gy2, c = NX + 70, by + 72, 30
for r in range(6):
    for k in range(10):
        P.append(rect(gx + k * c, gy2 + r * 28, c - 2, 26, GREEN, "none", 0, 2))
for k, l in enumerate(lens):
    if k % 3 == 0 or k == 9:
        P.append(ctext(gx + k * c + c / 2, gy2 + 6 * 28 + 14, l, 11, fill=MUTED))
P.append(text(gx - 10, gy2 + 16, "0%", 11, fill=MUTED, anchor="end"))
P.append(text(gx - 10, gy2 + 5 * 28 + 16, "100%", 11, fill=MUTED, anchor="end"))
P.append(text(gx - 46, gy2 + 90, "深度", 11, fill=MUTED))
P.append(text(NX + 20, by + 300, "每格 = 检索准确率 1.0（按论文图 5 重画，格子数简化）", 11.5, fill=MUTED))

# ---------------- reading notes ----------------
RX = NX + NW + 18
RW = W - 60 - RX
P.append(rect(RX, by, RW, 316, PANEL, LINE, 1.2, 12))
P.append(text(RX + 20, by + 32, "怎样读", 16, weight=800))
svg, _ = bullets(RX + 20, by + 62, [
    "预算 2560 = NSA 处理 32k 序列时平均激活的 token 数；本文代码按位置平均算出约 2540",
    "Exact-Top 是理想的 token 级 top-n，仍比全注意力低 0.014：事后稀疏确实掉分",
    "NSA 比 Exact-Top 高 0.046，支持“稀疏要从预训练开始”",
    "涨得最多的是多跳 QA（HPQ、2Wiki）和代码（LCC）；MFQA-en、GovRpt、PassR-zh 略低",
], RW - 40, 12.5, 1.45, 8)
P.append(svg)
P.append(footer(6))
render("06-long-context", "".join(P))
