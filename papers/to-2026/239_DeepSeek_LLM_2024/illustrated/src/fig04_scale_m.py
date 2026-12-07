"""04 · 用 M 代替 N（§3.2，公式 2，表 3，附录 A.2）。柱高 = 表 3 的比值。"""
from lib import *

P = []
P.append(header("模型规模怎么量：用非嵌入 FLOPs/token M 代替参数量 N",
                "灰 = 前人的两种口径 6N₁、6N₂；橙 = DeepSeek 的 M；柱高 = 表 3 中 6N/M 的比值（1.0 = 与 M 相同）",
                4, "Scaling Laws ②"))

# ---------------- left: three formulas ----------------
lx, ly, lw = 60, 180, 700
items = [
    ("6N₁ = 72 · n_{layer} · d^{2}", "Kaplan：非嵌入参数 × 6", "每层 12d² 参数（注意力投影 4d² + FFN 8d²），每参数每 token 6 次运算",
     "漏掉注意力计算（QKᵀ、AV 没有参数）", MUTED, PANEL),
    ("6N₂ = 72 · n_{layer} · d^{2} + 6 · n_{vocab} · d", "Chinchilla：全部参数 × 6", "在 6N₁ 上加词表矩阵",
     "漏掉注意力计算，又算进了对能力贡献小的词表", MUTED, PANEL),
    ("M = 72 · n_{layer} · d^{2} + 12 · n_{layer} · d · l_{seq}", "DeepSeek：非嵌入 FLOPs/token", "加上注意力：每 token 与 l_{seq} 个位置做点积，前向 4·d·l、前后向 12·d·l",
     "去掉词表；算力精确写成 C = M · D", ORANGE, ORANGE_LL),
]
for i, (f, who, why, miss, col, fl) in enumerate(items):
    y = ly + i * 150
    P.append(rect(lx, y, lw, 136, fl, col, 1.6 if col == ORANGE else 1.2, 12))
    P.append(text(lx + 22, y + 32, who, 15, weight=700, fill=col if col == ORANGE else INK))
    P.append(text(lx + 22, y + 70, f, 21, family=MATH, weight=700, fill=col if col == ORANGE else INK))
    P.append(text(lx + 22, y + 100, why, 13.5, fill=MUTED))
    P.append(text(lx + 22, y + 122, ("✓ " if col == ORANGE else "✗ ") + miss, 13.5,
                  fill=ORANGE if col == ORANGE else INK, weight=600))

P.append(rect(lx, ly + 460, lw, 210, BLUE_LL, BLUE, 1.2, 12))
P.append(text(lx + 22, ly + 492, "为什么要紧：缩放律是“小模型拟合 → 大模型外推”", 15.5, weight=700, fill=BLUE))
P.append(text(lx + 22, ly + 524, ["小模型的横坐标量错 50%，拟合出的斜率就会偏；",
                                  "外推到 1000 倍算力时，误差被放大。",
                                  "附录 A.2：同一批 IsoFLOP 实验，按三种口径分别重拟合——",
                                  "**6N₁ 高估**大模型表现，**6N₂ 低估**，**M 预测最准**；",
                                  "三者在大算力下差别不大，在小算力下差别明显。"], 14, lh=1.6))

# ---------------- right: Table 3 bars ----------------
rx, ry, rw, rh = 790, 180, 750, 670
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.4, 14))
P.append(text(rx + 22, ry + 32, "表 3 · 6N/M 随模型变大趋近 1（n_{vocab} = 102400，l_{seq} = 4096）", 16, weight=700))
rows = [("8 × 512", 352e6, 0.43, 1.32), ("12 × 768", 963e6, 0.53, 1.02), ("24 × 1024", 3.02e9, 0.60, 0.81),
        ("24 × 2048", 9.66e9, 0.75, 0.88), ("32 × 4096", 45.1e9, 0.85, 0.91), ("40 × 5120", 85.6e9, 0.88, 0.92),
        ("80 × 8192", 419e9, 0.92, 0.94)]
ax = rx + 170
scale = 318
y0 = ry + 80
P.append(text(rx + 22, y0 - 10, "层 × 宽  ·  M", 13, fill=MUTED, weight=600))
P.append(rect(ax + 250, y0 - 26, 18, 14, LINE, "none", 0, 3))
P.append(text(ax + 274, y0 - 14, "6N₁/M", 13, fill=MUTED))
P.append(rect(ax + 350, y0 - 26, 18, 14, "#6B7280", "none", 0, 3))
P.append(text(ax + 374, y0 - 14, "6N₂/M", 13, fill=MUTED))
for i, (nm, m, r1, r2) in enumerate(rows):
    y = y0 + i * 78
    P.append(text(rx + 22, y + 22, nm, 15, weight=700))
    ms = f"{m/1e9:.3g}B" if m >= 1e9 else f"{m/1e6:.0f}M"
    P.append(text(rx + 22, y + 44, "M = " + ms, 13, fill=MUTED))
    P.append(rect(ax, y + 4, r1 * scale, 24, LINE, "none", 0, 4))
    P.append(text(ax + r1 * scale - 8, y + 21, f"{r1:.2f}", 13.5, fill=INK, weight=700, anchor="end"))
    P.append(rect(ax, y + 32, r2 * scale, 24, "#6B7280", "none", 0, 4))
    P.append(text(ax + r2 * scale - 8, y + 49, f"{r2:.2f}", 13.5, fill="#FFFFFF", weight=700, anchor="end"))
# reference line at 1.0
P.append(line(ax + scale, y0 - 4, ax + scale, y0 + 7 * 78 - 10, ORANGE, 2.2, dash="6 5"))
P.append(text(ax + scale, y0 + 7 * 78 + 10, "1.0 = 与 M 一致", 13, fill=ORANGE, anchor="middle", weight=700))
P.append(text(ax + scale + 130, y0 + 100, ["8 层 512 宽：", "6N₁ 低估 57%", "6N₂ 高估 32%"], 13.5, fill=ORANGE, weight=600, lh=1.5))
P.append(text(rx + 22, ry + rh - 18, "小模型：d 接近 l_{seq}，注意力占比大 → 6N₁ 低估；词表占比大 → 6N₂ 高估（最大约 ±50%）", 13, fill=MUTED))

P.append(footer(4))
render("04-model-scale-m", "".join(P))
