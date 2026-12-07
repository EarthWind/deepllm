"""03 · 超参数缩放律（§3.1，公式 1，图 2–3）。
直线按公式 (1) 计算；灰带为“近似最优区”的示意宽度；星号为表 2 的实际超参数。"""
import math
from lib import *

P = []
P.append(header("超参数缩放律：算力越大，batch 越大、学习率越小",
                "实线 = 公式 (1) 在拟合区间 1e17–2e19；虚线 = 外推；灰带 = 近似最优区（示意）；蓝星 = 表 2 实际取值（7B / 67B）",
                3, "Scaling Laws ①"))

C7, C67 = 8.46e22, 9.95e23
eta = lambda c: 0.3118 * c ** -0.125
bopt = lambda c: 0.2920 * c ** 0.3271


def loglog(x0, y0, w, h, title, sub, ylab, ymin, ymax, fn, stars, yfmt, band):
    out = [rect(x0, y0, w, h, "#FFFFFF", LINE, 1.4, 14),
           text(x0 + 22, y0 + 32, title, 17, weight=700), text(x0 + 22, y0 + 54, sub, 13, fill=MUTED)]
    ax, ay, aw, ah = x0 + 84, y0 + 80, w - 120, h - 150
    lx0, lx1 = 17, 24
    ly0, ly1 = math.log10(ymin), math.log10(ymax)
    X = lambda c: ax + aw * (math.log10(c) - lx0) / (lx1 - lx0)
    Y = lambda v: ay + ah * (1 - (math.log10(v) - ly0) / (ly1 - ly0))
    out.append(line(ax, ay + ah, ax + aw, ay + ah, INK, 1.4))
    out.append(line(ax, ay, ax, ay + ah, INK, 1.4))
    for e in range(lx0, lx1 + 1):
        out.append(line(X(10**e), ay + ah, X(10**e), ay + ah + 5, INK, 1.2))
        out.append(text(X(10**e), ay + ah + 22, f"1e{e}", 12.5, fill=MUTED, anchor="middle"))
    out.append(text(ax + aw / 2, ay + ah + 46, "算力 C（FLOPs，对数轴）", 13, fill=MUTED, anchor="middle"))
    e = math.floor(ly0)
    while e <= ly1:
        v = 10**e
        if ymin <= v <= ymax:
            out.append(line(ax - 5, Y(v), ax, Y(v), INK, 1.2))
            out.append(text(ax - 10, Y(v) + 4, yfmt(v), 12.5, fill=MUTED, anchor="end"))
        e += 1
    out.append(text(x0 + 24, ay + ah / 2, ylab, 13, fill=MUTED, anchor="middle", rotate=-90))
    # fit-range shading
    out.append(rect(X(1e17), ay, X(2e19) - X(1e17), ah, PANEL, "none", 0, 0))
    out.append(text((X(1e17) + X(2e19)) / 2, ay + 20, "拟合区间", 13, fill=MUTED, anchor="middle", weight=600))
    # band
    up, lo = [], []
    for i in range(41):
        c = 10 ** (17 + 7 * i / 40)
        up.append((X(c), max(ay, Y(fn(c) * band))))
        lo.append((X(c), min(ay + ah, Y(fn(c) / band))))
    d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in up + lo[::-1]) + " Z"
    out.append(path(d, "none", 0, fill=PANEL2, opacity=0.9))
    # line: solid in fit range, dashed beyond
    seg = lambda a, b: " ".join(f"{'M' if i == 0 else 'L'}{X(10**(a+(b-a)*i/30)):.1f},{Y(fn(10**(a+(b-a)*i/30))):.1f}" for i in range(31))
    out.append(path(seg(17, math.log10(2e19)), ORANGE, 3))
    out.append(path(seg(math.log10(2e19), 24), ORANGE, 2.4, dash="8 6"))
    for name, c, v in stars:
        x, y = X(c), Y(v)
        out.append(text(x, y + 7, "★", 26, fill=BLUE, anchor="middle"))
        out.append(text(x - 12, y - 14, name, 14, weight=700, fill=BLUE, anchor="end"))
    # redraw axes and labels on top of the shaded areas
    out.append(rect(ax + 2, ay + ah + 1, aw + 20, 30, "#FFFFFF", "none", 0, 0))
    out.append(line(ax, ay + ah, ax + aw, ay + ah, INK, 1.4))
    out.append(line(ax, ay, ax, ay + ah, INK, 1.4))
    for e in range(lx0, lx1 + 1):
        out.append(line(X(10**e), ay + ah, X(10**e), ay + ah + 5, INK, 1.2))
        out.append(text(X(10**e), ay + ah + 22, f"1e{e}", 12.5, fill=MUTED, anchor="middle"))
    # 1e20 validation marker
    out.append(line(X(1e20), ay + 30, X(1e20), ay + ah, BLUE, 1.4, dash="3 4"))
    out.append(text(X(1e20) + 6, ay + ah - 10, "1e20 验证（图 2b）", 12.5, fill=BLUE))
    return "".join(out)


top, pw, ph = 172, 520, 470
P.append(loglog(60, top, pw, ph, "B_{opt} = 0.2920 · C^{0.3271}", "图 3(a)：batch size（token）随算力上升",
                "batch size（token）", 1e5, 1e8, bopt,
                [("7B", C7, 2304 * 4096), ("67B", C67, 4608 * 4096)],
                lambda v: f"1e{int(round(math.log10(v)))}", 1.8))
P.append(loglog(60 + pw + 20, top, pw, ph, "η_{opt} = 0.3118 · C^{−0.1250}", "图 3(b)：学习率随算力下降",
                "峰值学习率", 1e-4, 1e-2, eta,
                [("7B", C7, 4.2e-4), ("67B", C67, 3.2e-4)],
                lambda v: f"1e{int(round(math.log10(v)))}", 1.5))

# bottom strip under plots
fy = top + ph + 16
P.append(rect(60, fy, 2 * pw + 20, 196, PANEL, "none", 0, 14))
P.append(text(84, fy + 34, "按公式自己算一遍（非论文原文）：C = M · D，D = 2T", 16, weight=700))
rows = [("", "M（FLOPs/token）", "C", "公式 η", "实际 η", "公式 B（序列）", "实际 B"),
        ("7B", "4.23e10", "8.46e22", "4.25e-4", "4.2e-4", "≈2252", "2304"),
        ("67B", "4.97e11", "9.95e23", "3.12e-4", "3.2e-4", "≈5043", "4608")]
xs = [84, 150, 330, 470, 600, 730, 900]
for r, row in enumerate(rows):
    for k, v in enumerate(row):
        P.append(text(xs[k], fy + 72 + r * 34, v, 14.5, weight=700 if r == 0 or k == 0 else 400,
                      fill=MUTED if r == 0 else (BLUE if k in (4, 6) else INK)))
P.append(text(84, fy + 172, "学习率几乎完全吻合；batch 在同一量级（67B 偏小约 9%，仍在宽带内）。67B 实际用 GQA，M 按稠密近似计算。", 13.5, fill=MUTED))

# ---------------- right column: procedure ----------------
rx = 60 + 2 * pw + 40
rw = W - 60 - rx
P.append(rect(rx, top, rw, 420, ORANGE_LL, ORANGE, 1.5, 14))
P.append(text(rx + 22, top + 34, "四步拟合流程（§3.1）", 17, weight=700, fill=ORANGE))
steps = [("网格搜索", ["1e17 FLOPs、177M FLOPs/token 模型", "误差在很宽的范围内都平稳（图 2a）"]),
         ("定义近似最优", ["误差 ≤ 最小值 × (1 + **0.25%**)", "的配置都算 near-optimal"]),
         ("跨算力拟合", ["1e17 → 2e19，复用 multi-step 第一阶段", "对 near-optimal 点拟合幂律"]),
         ("外推验证", ["1e20 FLOPs、2.94B FLOPs/token 模型", "公式落在最优区中间（图 2b）"])]
for i, (t, sub) in enumerate(steps):
    y = top + 78 + i * 84
    P.append(step_badge(rx + 36, y, i + 1, ORANGE, 13))
    P.append(text(rx + 60, y + 6, t, 15.5, weight=700))
    P.append(text(rx + 60, y + 30, sub, 13.5, fill=INK, lh=1.45))

ly = top + 440
P.append(rect(rx, ly, rw, 860 - ly - 0, "#FFFFFF", LINE, 1.4, 14))
P.append(text(rx + 22, ly + 32, "论文自己承认的局限", 16, weight=700))
P.append(text(rx + 22, ly + 64, ["只考虑了算力 C 一个因素；Kaplan、McCandlish",
                                 "认为最优 batch 只与目标 loss 有关。",
                                 "同算力、不同模型/数据分配时，最优区",
                                 "也略有不同，留待后续研究。"], 13.5, lh=1.6))
P.append(footer(3))
render("03-hyperparameter-scaling", "".join(P))
