"""05 · IsoFLOP 与最优分配（§3.2，公式 3–4，图 4–5）。
U 形曲线来自一个合成 loss 曲面（与 code/deepseek_llm_scaling_minimal.py 相同），只示意方法，不是论文原始数据；
公式与 7B / 67B 的对照数字按公式 (4) 计算。"""
import math
from lib import *

P = []
P.append(header("IsoFLOP：每个算力预算找一个谷底，把谷底连成幂律",
                "左：U 形曲线为合成曲面示意（形状同图 4a，非原始数据）；右：公式 (4) 与“小实验预测大模型”（图 5）",
                5, "Scaling Laws ③"))

A, B = 0.5243, 0.4757
alpha = 0.30
beta = alpha * A / B
loss = lambda m, d: 0.55 + 420.0 / m**alpha + 900.0 / d**beta
m_opt = lambda c: 0.1715 * c**A
budgets = [1e17 * (3e20 / 1e17) ** (i / 7) for i in range(8)]

# ---------------- left: IsoFLOP curves ----------------
lx, ly, lw, lh = 60, 176, 860, 520
P.append(rect(lx, ly, lw, lh, "#FFFFFF", LINE, 1.4, 14))
P.append(text(lx + 22, ly + 32, "① IsoFLOP 曲线：8 个预算（1e17 → 3e20），每个约 10 种分配", 17, weight=700))
P.append(text(lx + 22, ly + 54, "同一条曲线上 C = M · D 固定：往右模型变大、数据变少；纵轴为验证集 bits-per-byte（示意）", 13, fill=MUTED))
ax, ay, aw, ah = lx + 80, ly + 80, lw - 120, lh - 150
curves = []
for c in budgets:
    pts = []
    for k in range(-14, 15):
        m = m_opt(c) * 10 ** (k * 0.06)
        pts.append((m, loss(m, c / m)))
    curves.append((c, pts))
allm = [m for _, pts in curves for m, _ in pts]
alll = [v for _, pts in curves for _, v in pts]
mx0, mx1 = math.log10(min(allm)), math.log10(max(allm))
ymin, ymax = 1.2, 3.5
X = lambda m: ax + aw * (math.log10(m) - mx0) / (mx1 - mx0)
Y = lambda v: ay + ah * (1 - (v - ymin) / (ymax - ymin))
P.append(line(ax, ay + ah, ax + aw, ay + ah, INK, 1.4))
P.append(line(ax, ay, ax, ay + ah, INK, 1.4))
for e in range(math.ceil(mx0), math.floor(mx1) + 1):
    P.append(line(X(10**e), ay + ah, X(10**e), ay + ah + 5, INK, 1.2))
    P.append(text(X(10**e), ay + ah + 22, f"1e{e}", 12.5, fill=MUTED, anchor="middle"))
P.append(text(ax + aw / 2, ay + ah + 46, "模型规模 M（非嵌入 FLOPs/token，对数轴）", 13, fill=MUTED, anchor="middle"))
P.append(text(lx + 30, ay + ah / 2, "loss（越低越好）", 13, fill=MUTED, anchor="middle", rotate=-90))
valleys = []
for i, (c, pts) in enumerate(curves):
    col = mix("#CBD5E1", "#334155", i / 7)
    d = []
    for m, v in pts:
        if v <= ymax:
            d.append(f"{'M' if not d else 'L'}{X(m):.1f},{Y(v):.1f}")
    P.append(path(" ".join(d), col, 2.0))
    mv, vv = min(pts, key=lambda p: p[1])
    valleys.append((X(mv), Y(vv)))
    lab = f"{c:.0e}".replace("e+", "e")
    end = [p for p in pts if p[1] <= ymax][-1]
    if i in (0, 3, 7):
        P.append(text(X(end[0]) + 4, Y(end[1]) + 4, lab, 12, fill=col, weight=700))
d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(valleys))
P.append(path(d, ORANGE, 2.6, dash="7 5"))
for x, y in valleys:
    P.append(circle(x, y, 6, ORANGE, "#FFFFFF", 1.6))
P.append(text(ax + aw * 0.60, ay + 70, "谷底 = 该预算下的最优分配", 15, fill=ORANGE, weight=700))
P.append(text(ax + aw * 0.60, ay + 96, "橙色虚线 = 谷底连线 → 拟合 M_{opt} ∝ C^{a}", 13.5, fill=ORANGE))
P.append(poly_arrow([(ax + aw * 0.60 - 8, ay + 64), (valleys[1][0] + 16, valleys[1][1] - 8)], ORANGE, 1.6))

# procedure strip
sy = ly + lh + 16
P.append(rect(lx, sy, lw, 860 - sy, PANEL, "none", 0, 14))
P.append(text(lx + 22, sy + 32, "拟合步骤", 15.5, weight=700))
P.append(text(lx + 22, sy + 62, ["每个模型的学习率、batch 由公式 (1) 给出 → 每个点都在近似最优处",
                                 "在独立的 1 亿 token 验证集上测 bits-per-byte → 每个预算取谷底",
                                 "对 8 个谷底做 log M_{opt} ~ log C 线性回归 → 得到指数 a"], 14, lh=1.6))

# ---------------- right: formulas + prediction ----------------
rx = lx + lw + 20
rw = W - 60 - rx
P.append(rect(rx, ly, rw, 236, ORANGE_LL, ORANGE, 1.6, 14))
P.append(text(rx + 22, ly + 34, "② 公式 (4)：最优分配", 17, weight=700, fill=ORANGE))
P.append(text(rx + 22, ly + 82, "M_{opt} = 0.1715 · C^{0.5243}", 24, family=MATH, weight=700, fill=ORANGE))
P.append(text(rx + 22, ly + 126, "D_{opt} = 5.8316 · C^{0.4757}", 24, family=MATH, weight=700))
P.append(text(rx + 22, ly + 166, ["0.5243 + 0.4757 = 1，0.1715 × 5.8316 ≈ 1 → M_{opt}·D_{opt} = C",
                                  "比 Chinchilla（a = 0.49）略偏向模型"], 13.5, fill=INK, lh=1.6))

py = ly + 252
P.append(rect(rx, py, rw, 210, BLUE_LL, BLUE, 1.4, 14))
P.append(text(rx + 22, py + 34, "③ 图 5：用小实验预测大模型", 17, weight=700, fill=BLUE))
# small schematic: gray dots + dashed line + two stars
gx, gy, gw, gh = rx + 30, py + 56, rw - 60, 100
P.append(line(gx, gy + gh, gx + gw, gy + gh, INK, 1.2))
P.append(line(gx, gy, gx, gy + gh, INK, 1.2))
f = lambda u: gy + 12 + (gh - 24) * (1 - math.exp(-2.2 * u)) / (1 - math.exp(-2.2))
dd = " ".join(f"{'M' if i == 0 else 'L'}{gx + gw * i / 40:.1f},{f(i / 40):.1f}" for i in range(41))
P.append(path(dd, FAINT, 2, dash="6 5"))
for u in (0.0, 0.08, 0.16, 0.24, 0.32, 0.40):
    P.append(circle(gx + gw * u, f(u), 5, "#FFFFFF", MUTED, 1.8))
for u, nm in ((0.82, "7B"), (1.0, "67B")):
    P.append(text(gx + gw * u, f(u) + 8, "★", 24, fill=BLUE, anchor="middle"))
    P.append(text(gx + gw * u - 4, f(u) - 14, nm, 13, fill=BLUE, weight=700, anchor="end"))
P.append(text(gx + gw / 2, gy + gh + 22, "算力 C（对数，示意）", 12, fill=MUTED, anchor="middle"))
P.append(text(rx + 22, py + 196, "最大 3e20 的实验，准确预测了约 1000 倍算力的 7B / 67B", 13.5, weight=700, fill=BLUE))

ty = py + 226
P.append(rect(rx, ty, rw, 860 - ty, "#FFFFFF", LINE, 1.4, 14))
P.append(text(rx + 22, ty + 32, "按公式 (4) 自己算一遍（非论文原文）", 15.5, weight=700))
rows = [("", "实际 M", "实际 D", "M_{opt}", "D_{opt}"),
        ("7B", "4.2e10", "2.0e12", "1.8e11", "4.7e11"),
        ("67B", "5.0e11", "2.0e12", "6.5e11", "1.5e12")]
xs = [rx + 22, rx + 100, rx + 210, rx + 320, rx + 430]
for r, row in enumerate(rows):
    for k, v in enumerate(row):
        P.append(text(xs[k], ty + 66 + r * 30, v, 14, weight=700 if r == 0 or k == 0 else 400,
                      fill=MUTED if r == 0 else INK))
P.append(text(rx + 22, ty + 164, ["67B 接近算力最优；7B 用了约 4 倍于最优的数据，", "换来同尺寸下更强、更便宜部署的小模型。"], 13.5,
              fill=ORANGE, weight=600, lh=1.5))

P.append(footer(5))
render("05-isoflop-allocation", "".join(P))
