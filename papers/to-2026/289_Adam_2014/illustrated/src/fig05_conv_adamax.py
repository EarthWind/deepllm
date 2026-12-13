"""05 · 收敛分析（§4，后被指出有误）+ AdaMax（§7.1）+ 时间平均（§7.2）"""
from lib import *

P = []
P.append(header("收敛分析与 AdaMax：一个 O(√T) 的 regret 界，一个用 max 代替平方根的变体",
                "蓝 = 理论设定与结论；橙 = AdaMax 与时间平均；灰 = 后来的更正（Reddi 等 2018）。数值标“自己算”的来自 code/adam_minimal.py",
                5, "理论与扩展 · §4 / §7 / 附录 10.1"))

ty = 172
cw = (W - 120 - 20) / 2
th = 480

# ---------- left: convergence ----------
x = 60
P.append(rect(x, ty, cw, th, "#FFFFFF", LINE, 1.2, 12))
P.append(step_badge(x + 34, ty + 32, 1, BLUE))
P.append(text(x + 58, ty + 38, "§4 在线凸优化框架（Zinkevich 2003）", 17, weight=800))
P.append(text(x + 24, ty + 84, "R(T) = Σ_{t=1..T} [ f_{t}(θ_{t}) − f_{t}(θ*) ]", 19, family=MATH, fill=BLUE))
P.append(text(x + cw - 24, ty + 84, "(5)", 14, fill=MUTED, anchor="end"))
P.append(text(x + 24, ty + 112, "每一步先给出 θ_{t}，再看到凸损失 f_{t}；θ* 是事后看来最好的固定点", 13.5, fill=MUTED))
P.append(text(x + 24, ty + 150, "定理 4.1 的条件：", 14.5, weight=800))
conds = ["梯度有界：‖∇f_{t}‖₂ ≤ G，‖∇f_{t}‖_{∞} ≤ G_{∞}",
         "迭代点之间距离有界：‖θ_{n} − θ_{m}‖ ≤ D（∞ 范数 ≤ D_{∞}）",
         "γ = β₁² / √β₂ < 1",
         "步长衰减 α_{t} = α / √t；动量衰减 β_{1,t} = β₁ λ^{t−1}，λ ∈ (0, 1)"]
for k, c in enumerate(conds):
    P.append(text(x + 40, ty + 180 + k * 28, "· " + c, 14))
P.append(rect(x + 20, ty + 292, cw - 40, 64, BLUE_LL, BLUE, 1.2, 8))
P.append(text(x + 38, ty + 320, "结论：R(T) = O(√T)，平均 regret R(T)/T = O(1/√T) → 0（推论 4.2）", 15, weight=700, fill=BLUE))
P.append(text(x + 38, ty + 344, "稀疏特征时，自适应方法可达 O(log d · √T)，优于非自适应的 O(√(dT))", 13.5))
P.append(rect(x + 20, ty + 368, cw - 40, 96, PANEL, FAINT, 1.2, 8, dash="5 4"))
P.append(text(x + 38, ty + 394, "后来的更正（不在本文中）", 14.5, weight=800, fill=MUTED))
P.append(text(x + 38, ty + 418, ["Reddi、Kale、Kumar（ICLR 2018 最佳论文）指出证明有误，并构造了一维在线",
                                 "凸问题让 Adam 收敛到最差点。自己算（C=3，β₁=0，β₂=0.1）：Adam 停在 x = +1，",
                                 "平均 regret 0.665；AMSGrad（v 取历史最大值）到达最优点 x = −1，0.007"], 13, lh=1.5))

# ---------- right: AdaMax ----------
x = 60 + cw + 20
P.append(rect(x, ty, cw, th, ORANGE_LL, ORANGE, 1.4, 12))
P.append(step_badge(x + 34, ty + 32, 2, ORANGE))
P.append(text(x + 58, ty + 38, "§7.1 AdaMax：把 L² 推广到 L^{p}，令 p → ∞", 17, weight=800, fill=ORANGE))
P.append(text(x + 24, ty + 84, "v_{t} = β₂^{p} v_{t−1} + (1 − β₂^{p}) |g_{t}|^{p}", 17, family=MATH))
P.append(text(x + cw - 24, ty + 84, "(6)", 14, fill=MUTED, anchor="end"))
P.append(text(x + 24, ty + 122, "u_{t} = lim_{p→∞} v_{t}^{1/p} = max(β₂^{t−1}|g₁|, …, β₂|g_{t−1}|, |g_{t}|)", 16, family=MATH))
P.append(text(x + cw - 24, ty + 122, "(11)", 14, fill=MUTED, anchor="end"))
P.append(text(x + 24, ty + 164, "u_{t} = max(β₂ · u_{t−1}, |g_{t}|)", 21, family=MATH, weight=700, fill=ORANGE))
P.append(text(x + cw - 24, ty + 164, "(12)", 14, fill=MUTED, anchor="end"))
P.append(text(x + 24, ty + 196, "算法 2：θ_{t} ← θ_{t−1} − (α / (1 − β₁^{t})) · m_{t} / u_{t}　默认 α=0.002，β₁=0.9，β₂=0.999", 13.5))
# Lp table
P.append(text(x + 24, ty + 234, "同一条梯度序列上 v_{t}^{1/p} 随 p 的变化（自己算）：", 14, weight=700))
lp = [(2, 0.24200), (8, 1.41029), (32, 2.05133), (128, 2.20107), (512, 2.23102)]
bx0, bw = x + 120, cw - 240
for k, (p, v) in enumerate(lp):
    yy = ty + 250 + k * 30
    P.append(text(x + 40, yy + 16, f"p = {p}", 13.5, family=MATH))
    P.append(rect(bx0, yy + 4, v / 2.3 * bw, 16, mix(ORANGE, "#FFFFFF", 0.55), "none", 0, 3))
    P.append(text(bx0 + bw + 24, yy + 17, f"{v:.3f}", 13, weight=700))
rv = 2.23501
P.append(line(bx0 + rv / 2.3 * bw, ty + 246, bx0 + rv / 2.3 * bw, ty + 404, ORANGE, 1.6, dash="4 3"))
P.append(text(bx0 + rv / 2.3 * bw - 6, ty + 420, f"递推 (12) 给出 {rv:.3f}", 13, weight=700, fill=ORANGE, anchor="end"))
P.append(text(x + 24, ty + 446, ["两个好处：u 不需要偏差校正（max 不会被 0 初值拉低）；",
                                 "步长上界更简单 |Δ_{t}| ≤ α（自己算：稀疏梯度下最大 0.228α）"], 13.5, lh=1.5, weight=600))

# ---------- bottom: temporal averaging ----------
by = ty + th + 20
bh = H - 60 - by
P.append(rect(60, by, W - 120, bh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(84, by + 36, "§7.2 时间平均：对参数本身也做一次带校正的滑动平均", 17, weight=800))
P.append(text(84, by + 70, "平均参数 A_{t} ← β₂ · A_{t−1} + (1 − β₂) · θ_{t}，A₀ = 0；　校正后取 A_{t} / (1 − β₂^{t})", 18, fill=ORANGE, weight=700))
P.append(text(84, by + 100, "最后一个迭代点带着随机噪声；Polyak–Ruppert 平均能改善 SGD 的收敛（Moulines & Bach 2011），这里换成指数平均，只在循环里加一行", 13.5, fill=MUTED))
vals = [("最后一个迭代点", "1.858", INK), ("不校正的 EMA", "0.530", FAINT), ("校正后的 EMA", "2.044", ORANGE), ("真值", "2.000", BLUE)]
vw = (W - 168 - 3 * 16) / 4
for k, (a, b, col) in enumerate(vals):
    xx = 84 + k * (vw + 16)
    P.append(rect(xx, by + 116, vw, 36, "#FFFFFF", col if col not in (INK, FAINT) else LINE, 1.2, 8))
    P.append(text(xx + 16, by + 139, a + ("（自己算）" if k < 3 else ""), 13.5, fill=MUTED))
    P.append(text(xx + vw - 16, by + 142, b, 19, weight=800, family=MATH, fill=col if col != FAINT else MUTED, anchor="end"))

P.append(footer(5))
render("05-convergence-adamax", "".join(P))
