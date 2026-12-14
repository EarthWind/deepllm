"""03 · 能量模型、坍缩、对比与正则（论文图 8–11）"""
from lib import *

P = [header("不预测 y，只问 x 和 y 相不相容", "§4.1–4.3：用能量 F(x, y) 代替概率；难点是防止能量面“变平”（坍缩），作者主张用正则化而不是对比样本", 3, "03 · 能量模型与坍缩")]

# ---- left: energy curve
lx, ly, lw, lh = 60, 175, 470, 655
P.append(rect(lx, ly, lw, lh, PANEL, LINE, 1.2, 12))
P.append(text(lx + 22, ly + 36, "能量模型（图 8–9）", 19, weight=800))
P.append(text(lx + 22, ly + 66, wrap("给定 x，能量对每个候选 y 打分：相容→低，不相容→高。不必归一化成概率。", lw - 44, 14), 14, fill=MUTED))
px, py, pw, ph = lx + 50, ly + 130, lw - 90, 200
P.append(line(px, py + ph, px + pw, py + ph, INK, 1.4))
P.append(line(px, py, px, py + ph, INK, 1.4))
P.append(text(px + pw, py + ph + 24, "y", 16, family=MATH, italic=True, anchor="end"))
P.append(text(px + 10, py + 4, "F(x, y)", 14, family=MATH))
def X(v): return px + (v + 2.5) / 5 * pw
def Y(e): return py + ph - min(e, 2.4) / 2.4 * (ph - 10)
pts = []
for i in range(201):
    v = -2.5 + 5 * i / 200
    e = min((v + 1) ** 2, (v - 1) ** 2)
    pts.append(f"{X(v):.1f},{Y(e):.1f}")
P.append(path("M" + " L".join(pts), ORANGE, 2.6))
P.append(path(f"M{X(-2.5)},{Y(0.15)} L{X(2.5)},{Y(0.15)}", MUTED, 2, dash="7 5"))
for v in (-1, 1):
    P.append(circle(X(v), Y(0) , 6, INK, INK, 1))
P.append(text(X(-1), py + ph + 24, "左支", 13, fill=MUTED, anchor="middle"))
P.append(text(X(1), py + ph + 24, "右支", 13, fill=MUTED, anchor="middle"))
P.append(text(X(0), Y(1.0) - 12, "两井之间能量升高", 13, fill=ORANGE, weight=700, anchor="middle"))
P.append(text(lx + 22, py + ph + 52, "橙线：两个能量井（正常）　灰虚线：坍缩，处处一样低", 13, fill=MUTED, weight=700))
P.append(text(lx + 22, ly + 420, "带潜变量 z 时（式 4–5）：", 15, weight=700))
P.append(text(lx + 22, ly + 452, "ž = argmin_{z} E_{w}(x, y, z)", 16, family=MATH))
P.append(text(lx + 22, ly + 482, "F_{w}(x, y) = E_{w}(x, y, ž)", 16, family=MATH))
P.append(text(lx + 22, ly + 520, wrap("z 装的是“只看 x 推不出来”的信息。示意：车到岔路口，z ∈ {左, 右}，能量面是两个二次井取最小。", lw - 44, 14), 14, fill=MUTED, lh=1.5))
P.append(text(lx + 22, ly + 620, "示意：本文代码 jepa_ami_minimal.py 第 1 部分", 12.5, fill=FAINT))

# ---- middle: four architectures
mx, my, mw = 556, 175, 500
P.append(text(mx, my + 26, "哪些架构会坍缩（图 10）", 19, weight=800))
cards = [("(a) 确定性预测 / 回归", "每个 x 只出一个 ỹ，只有 y = ỹ 能量为 0", False),
         ("(b) 带潜变量的生成架构", "z 容量太大（如与 y 同维）时，任何 y 都能找到 z 让能量为 0", True),
         ("(c) 自编码器", "表示容量太大时学成恒等映射，整个 y 空间重建误差为 0", True),
         ("(d) 联合嵌入架构（JEA）", "编码器忽略输入、输出同一个常数，整个空间能量为 0", True)]
y = my + 50
for name, why, can in cards:
    P.append(rect(mx, y, mw, 140, "#FFFFFF", LINE, 1.2, 12))
    P.append(text(mx + 20, y + 36, name, 17, weight=800))
    P.append(tag(mx + mw - 120, y + 18, "会坍缩" if can else "不会坍缩", fill=MUTED if can else INK, size=13))
    P.append(text(mx + 20, y + 72, wrap(why, mw - 40, 14.5), 14.5, fill=INK, lh=1.5))
    y += 152

# ---- right: contrastive vs regularized
rx, ry, rw = 1080, 175, 460
P.append(text(rx, ry + 26, "怎样防坍缩（图 11）", 19, weight=800))
import random
random.seed(3)
data = [(random.gauss(0, 1), random.gauss(0, 0.35)) for _ in range(14)]
def mini(x0, y0, title, mode):
    out = [rect(x0, y0, rw, 250, "#FFFFFF", LINE, 1.2, 12), text(x0 + 18, y0 + 32, title, 16, weight=800)]
    cx, cy = x0 + rw / 2, y0 + 132
    if mode == "reg":
        out.append(f'<ellipse cx="{cx}" cy="{cy}" rx="150" ry="44" transform="rotate(-18 {cx} {cy})" fill="{ORANGE_LL}" stroke="{ORANGE}" stroke-width="2"/>')
        out.append(text(x0 + 18, y0 + 236, "正则项压缩低能量区的“体积”，把数据“收缩包裹”住", 13, fill=ORANGE, weight=700))
    else:
        out.append(f'<ellipse cx="{cx}" cy="{cy}" rx="175" ry="58" transform="rotate(-18 {cx} {cy})" fill="{ORANGE_LL}" stroke="{ORANGE}" stroke-width="1.5" stroke-dasharray="6 5"/>')
        for (a, b) in [(-1.6, 1.3), (1.5, -1.2), (0.3, 1.6), (-0.4, -1.5), (1.9, 0.6)]:
            sx, sy = cx + a * 70, cy + b * 40
            out.append(f'<path d="M{sx-6},{sy-6} L{sx+6},{sy+6} M{sx-6},{sy+6} L{sx+6},{sy-6}" stroke="{MUTED}" stroke-width="2.2"/>')
            out.append(arrow(sx, sy - 8, sx, sy - 26, MUTED, 1.4))
        out.append(text(x0 + 18, y0 + 236, "压低数据的能量，抬高对比样本 ×（灰）的能量", 13, fill=MUTED, weight=700))
    for a, b in data:
        X_, Y_ = cx + a * 62 * 1.0, cy + b * 40 - a * 18
        out.append(circle(X_, Y_, 4.5, INK, INK, 1))
    return "".join(out)
P.append(mini(rx, ry + 50, "对比方法：SimCLR、MoCo、GAN、MAE…", "con"))
P.append(mini(rx, ry + 316, "正则化方法：VICReg、稀疏编码、VAE…", "reg"))
P.append(rect(rx, ry + 580, rw, 75, ORANGE_LL, ORANGE_L, 1, 10))
P.append(text(rx + 16, ry + 608, wrap("作者的理由：对比样本数在最坏情况下随表示维度**指数增长**（维度灾难）；正则化方法不受此限", rw - 32, 14), 14, lh=1.45))
P.append(footer(3))
render("03-ebm-collapse", "".join(P))
