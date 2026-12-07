"""06 · 数据质量改变最优分配（§3.3，表 4）+ 去重（§2.1，表 1）。数值取自原文。"""
from lib import *

P = []
P.append(header("数据质量越高，新增算力越应该给模型",
                "橙 = DeepSeek 在三份数据上的拟合；灰 = 前人结论；左下为表 1 的去重率。“质量”排序为论文的内部评估",
                6, "Scaling Laws ④"))

# ---------------- left: exponent ladder ----------------
lx, ly, lw, lh = 60, 176, 900, 450
P.append(rect(lx, ly, lw, lh, "#FFFFFF", LINE, 1.4, 14))
P.append(text(lx + 22, ly + 32, "表 4 · 模型规模指数 a（M_{opt} 或 N_{opt} ∝ C^{a}），数据指数 b = 1 − a", 17, weight=700))
ax, aw = lx + 300, lw - 360
lo, hi = 0.40, 0.76
X = lambda v: ax + aw * (v - lo) / (hi - lo)
rows = [("DeepSeek · 早期内部数据", 0.450, ORANGE, "质量 低"),
        ("Chinchilla · MassiveText", 0.49, FAINT, ""),
        ("DeepSeek · 当前内部数据", 0.524, ORANGE, "质量 中"),
        ("DeepSeek · OpenWebText2", 0.578, ORANGE, "质量 高"),
        ("OpenAI · OpenWebText2", 0.73, FAINT, "")]
for i, (nm, v, col, q) in enumerate(rows):
    y = ly + 80 + i * 66
    P.append(text(lx + 22, y + 22, nm, 15, weight=700 if col == ORANGE else 400, fill=INK if col == ORANGE else MUTED))
    P.append(rect(ax, y + 4, X(v) - ax, 30, col if col == ORANGE else LINE, "none", 0, 6))
    P.append(text(X(v) + 10, y + 25, f"a = {v:.3f}".rstrip("0") if v in (0.49, 0.73) else f"a = {v:.3f}", 15,
                  weight=700, fill=col if col == ORANGE else MUTED))
    if q:
        P.append(text(X(v) + 100, y + 25, q, 13, fill=ORANGE))
for v in (0.4, 0.5, 0.6, 0.7):
    P.append(line(X(v), ly + 70, X(v), ly + 384, LINE, 1, dash="3 4"))
    P.append(text(X(v), ly + 402, f"{v:.1f}", 12.5, fill=MUTED, anchor="middle"))
P.append(text(lx + 22, ly + lh - 18, "同一套 IsoFLOP 方法，只换数据：质量 低 → 中 → 高，a 依次 0.450 → 0.524 → 0.578", 14, weight=700, fill=ORANGE))

# ---------------- left bottom: dedup ----------------
dy = ly + lh + 16
P.append(rect(lx, dy, lw, 860 - dy, PANEL, "none", 0, 14))
P.append(text(lx + 22, dy + 32, "表 1 · 去重范围越大，去掉得越多（Common Crawl）", 15.5, weight=700))
dumps = [1, 2, 6, 12, 16, 22, 41, 91]
rates = [22.2, 46.7, 55.7, 69.9, 75.7, 76.3, 81.6, 89.8]
bx, bw = lx + 40, (lw - 80) / 8
base = dy + 176
for i, (n, r) in enumerate(zip(dumps, rates)):
    h = r * 1.2
    col = BLUE if n == 91 else BLUE_L
    P.append(rect(bx + i * bw + 14, base - h, bw - 28, h, col, "none", 0, 4))
    P.append(text(bx + i * bw + bw / 2, base - h - 8, f"{r}%", 13, anchor="middle", weight=700 if n in (1, 91) else 400))
    P.append(text(bx + i * bw + bw / 2, base + 18, f"{n} 个", 12.5, anchor="middle", fill=MUTED))
P.append(line(lx + 30, base, lx + lw - 30, base, INK, 1.2))

# ---------------- right ----------------
rx = lx + lw + 20
rw = W - 60 - rx
P.append(rect(rx, ly, rw, 260, ORANGE_LL, ORANGE, 1.5, 14))
P.append(text(rx + 22, ly + 34, "10 倍算力，模型放大多少？", 17, weight=700, fill=ORANGE))
for i, (lab, a) in enumerate([("早期数据 a=0.450", 0.45), ("当前数据 a=0.524", 0.524),
                              ("OWT2 a=0.578", 0.578), ("Kaplan a=0.73", 0.73)]):
    y = ly + 70 + i * 44
    k = 10 ** a
    P.append(text(rx + 22, y + 18, lab, 14))
    P.append(rect(rx + 200, y + 2, k * 44, 24, ORANGE if i < 3 else LINE, "none", 0, 5))
    P.append(text(rx + 208 + k * 44, y + 20, f"×{k:.1f}", 14, weight=700))
P.append(text(rx + 22, ly + 246, "数据只加 10^{b} 倍：×3.5 / ×3.0 / ×2.6 / ×1.9", 13, fill=MUTED))

iy = ly + 276
P.append(rect(rx, iy, rw, 220, "#FFFFFF", LINE, 1.4, 14))
P.append(text(rx + 22, iy + 34, "作者的直觉解释", 16, weight=700))
P.append(text(rx + 22, iy + 66, ["高质量数据逻辑清晰、可预测性强，",
                                 "充分训练后“没什么可学的了”，",
                                 "继续加数据不如加模型；",
                                 "噪声多的数据则需要更多 token",
                                 "才能把信号学出来。"], 14, lh=1.6))

my = iy + 236
P.append(rect(rx, my, rw, 860 - my, BLUE_LL, BLUE, 1.3, 14))
P.append(text(rx + 22, my + 34, "三层含义", 16, weight=700, fill=BLUE))
P.append(text(rx + 22, my + 66, ["① 解释了 Kaplan 与 Chinchilla 的分歧",
                                 "② 缩放律不能跨数据集照搬，换数据就重拟合",
                                 "③ a 可以反过来当作数据质量的间接指标",
                                 "局限：只有三个数据点，质量无量化定义"], 14, lh=1.65))

P.append(footer(6))
render("06-data-quality", "".join(P))
