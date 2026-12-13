"""02 · 偏差校正：式 (1)–(4) 推导 + 不校正时步长曲线（自己算）+ §6.4 VAE 结论"""
import math
from lib import *
from sim import uncorrected_ratio, polyline

P = []
P.append(header("偏差校正：m、v 从 0 起步，前几步会被拉向 0",
                "蓝 = 有偏的滑动平均；橙 = 除以 1−βᵗ 后的校正量；灰 = 不校正（≈ 带动量的 RMSProp）。推导照 §3，曲线自己算",
                2, "初始化偏差 · §3 / §6.4"))

ty = 172
cw = (W - 120 - 40) / 3
th = 452

# ---------- col 1: derivation ----------
x = 60
P.append(rect(x, ty, cw, th, "#FFFFFF", LINE, 1.2, 12))
P.append(step_badge(x + 34, ty + 32, 1))
P.append(text(x + 58, ty + 38, "§3 的推导（以 v 为例，m 完全类似）", 17, weight=800))
P.append(text(x + 24, ty + 84, "把递推 v_{t} = β₂v_{t−1} + (1−β₂)g_{t}^{2} 展开，v₀ = 0：", 14))
P.append(text(x + 24, ty + 124, "v_{t} = (1 − β₂) Σ_{i=1..t} β₂^{t−i} · g_{i}^{2}", 18, family=MATH, fill=BLUE))
P.append(text(x + cw - 24, ty + 124, "(1)", 14, fill=MUTED, anchor="end"))
P.append(text(x + 24, ty + 162, "两边取期望：", 14))
P.append(text(x + 24, ty + 200, "E[v_{t}] = E[g_{t}^{2}] · (1 − β₂) Σ β₂^{t−i} + ζ", 18, family=MATH))
P.append(text(x + 24, ty + 240, "　　　 = E[g_{t}^{2}] · (1 − β₂^{t}) + ζ", 18, family=MATH, fill=ORANGE, weight=700))
P.append(text(x + cw - 24, ty + 240, "(4)", 14, fill=MUTED, anchor="end"))
P.append(text(x + 24, ty + 284, ["ζ：二阶矩平稳时为 0；不平稳时，只要 β 让", "久远梯度的权重足够小，ζ 也很小。",
                                 "剩下的因子 (1 − β₂^{t}) 完全来自“用 0 初始化”，",
                                 "所以算法 1 直接除以它。"], 14, lh=1.6))
P.append(rect(x + 20, ty + 392, cw - 40, 44, ORANGE_LL, ORANGE, 1.2, 8))
P.append(ctext(x + cw / 2, ty + 414, "v̂_{t} = v_{t} / (1 − β₂^{t})　　m̂_{t} = m_{t} / (1 − β₁^{t})", 16, fill=ORANGE, weight=700, family=MATH))

# ---------- col 2: curve ----------
x = 60 + cw + 20
P.append(rect(x, ty, cw, th, "#FFFFFF", LINE, 1.2, 12))
P.append(step_badge(x + 34, ty + 32, 2))
P.append(text(x + 58, ty + 38, "不校正会怎样：恒定梯度 g = 1", 17, weight=800))
P.append(text(x + 24, ty + 64, "纵轴 = 每步大小 / α；β₁=0.9，β₂=0.999（自己算）", 13, fill=MUTED))
px, py, pw, ph = x + 64, ty + 92, cw - 100, 270
P.append(rect(px, py, pw, ph, "none", LINE, 1, 0))
ymax = 7.0
T = 1000
def X(t):
    return px + math.log10(t) / 3 * pw
def Y(v):
    return py + ph - v / ymax * ph
for v in (1, 2, 3, 4, 5, 6, 7):
    P.append(line(px, Y(v), px + pw, Y(v), PANEL2, 1))
    P.append(text(px - 8, Y(v) + 5, str(v), 12, fill=MUTED, anchor="end"))
for t in (1, 10, 100, 1000):
    P.append(ctext(X(t), py + ph + 16, f"t={t}", 12, fill=MUTED))
r = uncorrected_ratio(T)
P.append(polyline([(X(t + 1), Y(v)) for t, v in enumerate(r)], FAINT, 2.6))
P.append(polyline([(X(1), Y(1)), (X(T), Y(1))], ORANGE, 2.8))
pk = max(range(T), key=lambda i: r[i])
P.append(circle(X(pk + 1), Y(r[pk]), 5, FAINT, FAINT))
P.append(text(X(pk + 1) + 10, Y(r[pk]) - 6, f"峰值 {r[pk]:.2f}α（t = {pk + 1}）", 13, weight=700, fill=MUTED))
P.append(circle(X(1), Y(r[0]), 5, FAINT, FAINT))
P.append(text(X(1) + 10, Y(r[0]) + 18, f"第 1 步 {r[0]:.2f}α", 13, weight=700, fill=MUTED))
P.append(circle(X(T), Y(r[-1]), 4, FAINT, FAINT))
P.append(text(X(1) + 10, Y(0.45), f"右端 t=1000 时仍有 {r[-1]:.2f}α", 13, fill=MUTED))
P.append(text(X(T) - 4, Y(1) + 22, "校正后恒为 1.00α", 13, weight=700, fill=ORANGE, anchor="end"))
P.append(text(x + 24, ty + 418, ["原因：v 的偏差（1−β₂ᵗ）比 m 的（1−β₁ᵗ）消失得慢得多，", "分母偏小 → 步子偏大"], 13.5, lh=1.5, weight=600))

# ---------- col 3: table ----------
x = 60 + 2 * (cw + 20)
P.append(rect(x, ty, cw, th, ORANGE_LL, ORANGE, 1.4, 12))
P.append(step_badge(x + 34, ty + 32, 3, ORANGE))
P.append(text(x + 58, ty + 38, "第一步有多大：(1−β₁)/√(1−β₂)", 17, weight=800, fill=ORANGE))
P.append(text(x + 24, ty + 64, "恒定梯度、α = 10⁻³，第 1 步（自己算）", 13, fill=MUTED))
rows = [("β₁", "β₂", "校正", "不校正"),
        ("0.9", "0.999", "1.0α", "3.2α"),
        ("0.9", "0.9999", "1.0α", "10α"),
        ("0", "0.9999", "1.0α", "100α")]
cx = [x + 30, x + 110, x + 230, x + 340]
for k, row in enumerate(rows):
    yy = ty + 106 + k * 40
    if k == 0:
        P.append(line(x + 24, yy + 14, x + cw - 24, yy + 14, ORANGE, 1))
    for j, c in enumerate(row):
        col = MUTED if k == 0 else (ORANGE if j == 2 else (INK if j < 2 else MUTED))
        P.append(text(cx[j], yy, c, 15 if k else 13.5, weight=700 if (k == 0 or j >= 2) else 500, fill=col, family=MATH if k else FONT))
P.append(text(x + 24, ty + 284, ["β₂ 越接近 1，v 的初始偏差越大。§3 末尾：", "稀疏梯度恰恰需要小的 1−β₂ 才能估准二阶矩，",
                                 "而这正是不校正时初始步子最大的情形。",
                                 "最后一行 β₁=0 不校正即 RMSProp 式的起步。"], 14, lh=1.6))
P.append(text(x + 24, ty + 418, "期望检查（自己算）：t=1/5/10 时 v̂ ≈ E[g²] = 1.25 ✓", 13.5, weight=600))

# ---------- bottom: §6.4 ----------
by = ty + th + 20
bh = H - 60 - by
P.append(rect(60, by, W - 120, bh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(84, by + 36, "§6.4 实验：VAE 上校正与不校正的对比（论文图 4，此处只转述结论）", 17, weight=800))
P.append(text(84, by + 64, "VAE：单隐层 500 个 softplus 单元、50 维高斯隐变量；扫 β₁ ∈ {0, 0.9}，β₂ ∈ {0.99, 0.999, 0.9999}，log₁₀α ∈ [−5, −1]", 14, fill=MUTED))
items = [("β₂ 接近 1 + 不校正", "训练不稳定，在前几个 epoch 尤其明显", FAINT),
         ("最好结果", "小的 1−β₂ 配合偏差校正；越到训练后期越明显（梯度更稀疏）", ORANGE),
         ("总结", "不管超参怎么取，Adam 都与 RMSProp 持平或更好", INK)]
iw = (W - 168 - 2 * 16) / 3
for k, (a, b, col) in enumerate(items):
    xx = 84 + k * (iw + 16)
    P.append(rect(xx, by + 84, iw, bh - 104, "#FFFFFF", col if col != INK else LINE, 1.3, 10))
    P.append(text(xx + 18, by + 116, a, 15, weight=800, fill=col if col != FAINT else MUTED))
    P.append(text(xx + 18, by + 146, b, 13.5))

P.append(footer(2))
render("02-bias-correction", "".join(P))
