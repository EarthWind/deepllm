"""02 · 两种架构：CBOW 与 Skip-gram（1301 §3.1–3.2、图 1；1310 式 1–2）"""
from lib import *

P = []
P.append(header("两种架构：CBOW 用上下文猜中心词，Skip-gram 用中心词猜上下文",
                "按论文图 1 重画；蓝 = 输入侧词向量 v（最后拿来用的那张表），橙 = 输出侧向量 v′ 与预测目标",
                2, "核心机制 A · 1301 §3"))

ctx = ["w(t−2)", "w(t−1)", "w(t+1)", "w(t+2)"]


def col_tokens(x, y0, toks, col, fl, w=130, h=40, gap=14):
    out = []
    ys = []
    for i, t in enumerate(toks):
        y = y0 + i * (h + gap)
        out.append(rect(x, y, w, h, fl, col, 1.5, 8))
        out.append(ctext(x + w / 2, y + h / 2, t, 17, fill=col, weight=700, family=MONO))
        ys.append(y + h / 2)
    return "".join(out), ys


# ---------- panel A: CBOW ----------
ax, ay, aw, ah = 60, 172, 720, 436
P.append(rect(ax, ay, aw, ah, "#FFFFFF", LINE, 1.2, 12))
P.append(text(ax + 22, ay + 36, "CBOW：Continuous Bag-of-Words", 19, weight=800, fill=BLUE))
P.append(text(ax + 22, ay + 62, "输入 → 投影（求和 / 平均）→ 输出", 14, fill=MUTED))
s, ys = col_tokens(ax + 40, ay + 92, ctx, BLUE, BLUE_LL)
P.append(s)
px, py = ax + 300, ay + 92 + 1.5 * 54 + 20
P.append(rect(px - 60, py - 40, 120, 80, PANEL2, INK, 1.6, 10))
P.append(ctext(px, py - 10, "SUM", 19, weight=800))
P.append(ctext(px, py + 16, "取平均", 13.5, fill=MUTED))
for y in ys:
    P.append(path(f"M{ax + 172},{y} C{ax + 210},{y} {px - 100},{py} {px - 62},{py}", INK, 1.5, arrow=True))
P.append(arrow(px + 62, py, px + 158, py, INK, 1.8))
P.append(rect(px + 162, py - 26, 130, 52, ORANGE_LL, ORANGE, 1.6, 8))
P.append(ctext(px + 227, py, "w(t)", 19, fill=ORANGE, weight=800, family=MONO))
P.append(text(ax + 40, ay + 348, ["· 各位置共用同一张输入矩阵，向量直接求平均，所以词序不影响投影（图中只画 4 个）",
                                  "· 论文最佳设置：前 4 个 + 后 4 个词（N = 8），分类器预测中间的词",
                                  "· 叫 CBOW 是因为它用的是上下文的连续向量，而不是普通词袋的计数"], 14.5, lh=1.6))

# ---------- panel B: Skip-gram ----------
bx = ax + aw + 20
bw = W - 60 - bx
P.append(rect(bx, ay, bw, ah, "#FFFFFF", LINE, 1.2, 12))
P.append(text(bx + 22, ay + 36, "Skip-gram", 19, weight=800, fill=BLUE))
P.append(text(bx + 22, ay + 62, "输入 → 投影（就是 v_{w(t)} 本身）→ 对每个上下文位置各做一次分类", 14, fill=MUTED))
qx, qy = bx + 40, py - 23
P.append(rect(qx, qy, 130, 46, BLUE_LL, BLUE, 1.6, 8))
P.append(ctext(qx + 65, qy + 23, "w(t)", 19, fill=BLUE, weight=800, family=MONO))
P.append(arrow(qx + 132, py, qx + 196, py, INK, 1.8))
P.append(rect(qx + 200, py - 40, 120, 80, PANEL2, INK, 1.6, 10))
P.append(ctext(qx + 260, py - 10, "投影", 18, weight=800))
P.append(ctext(qx + 260, py + 16, "v_{w(t)}", 15, fill=MUTED, family=MONO))
s, ys2 = col_tokens(qx + 470, ay + 92, ctx, ORANGE, ORANGE_LL)
P.append(s)
for y in ys2:
    P.append(path(f"M{qx + 322},{py} C{qx + 380},{py} {qx + 420},{y} {qx + 466},{y}", INK, 1.5, arrow=True))
P.append(text(bx + 40, ay + 348, ["· 目标（1310 式 1）：最大化 (1/T) Σ_{t} Σ_{−c≤j≤c, j≠0} log p(w_{t+j} | w_{t})",
                                  "· 每个中心词要做 2R 次分类，比 CBOW 慢（1301 表 5：3 天 vs 1 天）",
                                  "· 语义类比明显更好（第 7 张：640 维时语义 55% vs CBOW 24%）"], 14.5, lh=1.6))

# ---------- bottom left: dynamic window ----------
cy = 626
P.append(rect(60, cy, 760, 214, BLUE_LL, BLUE, 1.4, 12))
P.append(text(82, cy + 32, "动态窗口：远处的词采样得更少（1301 §3.2，实验用 C = 10）", 16, weight=800, fill=BLUE))
P.append(text(82, cy + 58, "每个中心词先抽 R ∈ {1, …, C}，再取前后各 R 个词。距离 d 的词被选中的概率 = (C − d + 1) / C（自己算）", 13.5, fill=INK))
bx0, by0, bh = 100, cy + 184, 84
bw_ = 54
for d in range(1, 11):
    p = (10 - d + 1) / 10
    x = bx0 + (d - 1) * (bw_ + 8)
    P.append(rect(x, by0 - bh * p, bw_, bh * p, BLUE if d <= 3 else mix(BLUE, "#FFFFFF", 0.45), "none", 0, 3))
    P.append(ctext(x + bw_ / 2, by0 - bh * p - 12, f"{p:.1f}", 12.5, fill=INK))
    P.append(ctext(x + bw_ / 2, by0 + 12, f"d={d}", 12, fill=MUTED))
P.append(text(bx0 + 10 * (bw_ + 8) + 10, by0 - 50, ["近的词", "权重大"], 13.5, fill=BLUE, weight=700))

# ---------- bottom right: full softmax bottleneck ----------
sx = 840
sw = W - 60 - sx
P.append(rect(sx, cy, sw, 214, ORANGE_LL, ORANGE, 1.4, 12))
P.append(text(sx + 22, cy + 32, "两种架构都卡在同一个地方：输出层的 softmax（1310 式 2）", 16, weight=800, fill=ORANGE))
P.append(text(sx + 22, cy + 84, "p(w_{O} | w_{I}) = exp(v′_{wO}^{⊤} v_{wI}) / Σ_{w=1..W} exp(v′_{w}^{⊤} v_{wI})", 20, family=MATH))
P.append(text(sx + 22, cy + 130, ["· 每个词有两套向量：输入向量 v（蓝）和输出向量 v′（橙）",
                                  "· 分母要对整个词表求和：W 通常是 10⁵–10⁷，梯度代价正比于 W",
                                  "· 解决办法：层次 softmax（第 3 张）或负采样（第 4 张）"], 14.5, lh=1.55))

P.append(footer(2))
render("02-cbow-vs-skipgram", "".join(P))
