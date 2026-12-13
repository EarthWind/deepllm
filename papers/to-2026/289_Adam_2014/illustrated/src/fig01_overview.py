"""01 · 方法总览：算法 1 的七行 + 默认超参 + §2 的高效写法"""
from lib import *

P = []
P.append(header("方法总览：算法 1 的循环体只有七行",
                "蓝 = 梯度与一阶矩 m；橙 = 本文的关键部件（偏差校正、m̂/√v̂ 更新）；黑 = 二阶矩 v 与其余中性部件。所有运算逐元素",
                1, "算法 · Algorithm 1 / §2"))

ty = 172
lw = 820
# ---------- left: Algorithm 1 ----------
P.append(rect(60, ty, lw, 470, "#FFFFFF", LINE, 1.2, 12))
P.append(text(84, ty + 36, "算法 1（照原文重排）", 17, weight=800))
P.append(text(84, ty + 62, "Require：α 步长；β₁, β₂ ∈ [0, 1) 两个矩估计的衰减率；f(θ) 随机目标；θ₀ 初始参数", 13.5, fill=MUTED))
P.append(text(84, ty + 92, "m₀ ← 0，v₀ ← 0，t ← 0", 17, family=MATH))
P.append(text(84, ty + 122, "while θ_{t} 没收敛 do", 17, family=MATH, weight=700))
lines = [
    ("t ← t + 1", 1, INK, "时间步计数（偏差校正要用 t）"),
    ("g_{t} ← ∇_{θ} f_{t}(θ_{t−1})", 2, BLUE, "在当前 minibatch 上求随机梯度"),
    ("m_{t} ← β₁ · m_{t−1} + (1 − β₁) · g_{t}", 3, BLUE, "一阶矩：梯度的滑动平均（有偏）"),
    ("v_{t} ← β₂ · v_{t−1} + (1 − β₂) · g_{t}^{2}", 4, INK, "二阶原点矩：g² 的滑动平均（有偏）"),
    ("m̂_{t} ← m_{t} / (1 − β₁^{t})", 5, ORANGE, "偏差校正（第 2 页）"),
    ("v̂_{t} ← v_{t} / (1 − β₂^{t})", 6, ORANGE, "偏差校正（第 2 页）"),
    ("θ_{t} ← θ_{t−1} − α · m̂_{t} / (√v̂_{t} + ε)", 7, ORANGE, "每个坐标各自的步长（第 3 页）"),
]
yy = ty + 158
for code, n, col, note in lines:
    if n:
        P.append(step_badge(112, yy - 6, n, col, r=12))
    P.append(text(140, yy, code, 17, family=MATH, fill=col, weight=600 if n else 400))
    if note:
        P.append(text(lw + 40, yy, note, 13.5, fill=MUTED, anchor="end"))
    yy += 36
P.append(text(84, yy + 2, "end while；return θ_{t}", 17, family=MATH, weight=700))
P.append(text(84, ty + 452, "g_{t}^{2} 表示逐元素平方 g_{t} ⊙ g_{t}；β^{t} 表示 β 的 t 次方。", 13.5, fill=MUTED))

# ---------- right: defaults ----------
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(rect(rx, ty, rw, 228, ORANGE_LL, ORANGE, 1.4, 12))
P.append(text(rx + 22, ty + 36, "默认超参数（算法 1 标题）", 17, weight=800, fill=ORANGE))
dfl = [("α = 0.001", "步长：每步大约能走多远"),
       ("β₁ = 0.9", "m 的有效窗口 ≈ 1/(1−β₁) = 10 步"),
       ("β₂ = 0.999", "v 的有效窗口 ≈ 1000 步"),
       ("ε = 10⁻⁸", "防止除零的小常数")]
for k, (a, b) in enumerate(dfl):
    yy = ty + 76 + k * 36
    P.append(text(rx + 22, yy, a, 17, family=MATH, weight=700))
    P.append(text(rx + 160, yy, b, 14))
P.append(text(rx + 22, ty + 212, "“有效窗口”是常用的近似说法（自己算），原文只给数值", 12.5, fill=MUTED))

P.append(rect(rx, ty + 244, rw, 226, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 22, ty + 278, "名字与定位（§1）", 17, weight=800))
P.append(text(rx + 22, ty + 308, ["Adam = **ada**ptive **m**oment estimation：",
                                  "从梯度的一阶、二阶矩估计出每个参数",
                                  "各自的自适应学习率。",
                                  "目标：结合 AdaGrad（擅长稀疏梯度）与",
                                  "RMSProp（擅长在线、非平稳目标）的优点。"], 14.5, lh=1.6))
P.append(text(rx + 22, ty + 452, "小注：名字由 Ivo Danihelka、Tom Schaul 起（致谢）；作者顺序靠抛硬币决定（脚注）", 12.5, fill=MUTED))

# ---------- bottom ----------
by = ty + 470 + 20
bh = H - 60 - by
cw = (W - 120 - 40) / 3
cards = [
    ("§2 更高效的写法（牺牲一点清晰度）",
     ["把最后三行换成：",
      "α_{t} = α · √(1 − β₂^{t}) / (1 − β₁^{t})",
      "θ_{t} ← θ_{t−1} − α_{t} · m_{t} / (√v_{t} + ε̂)",
      "ε = 0 时与算法 1 完全相同；ε̂ 与 ε 不是同一个数",
      "（第 1 步 ε̂ 相当于 ε·√(1−β₂) ≈ 0.032ε，自己算）"], BLUE),
    ("代价：两个与 θ 同形的向量",
     ["状态只有 m 和 v，每步 O(n) 的逐元素运算，",
      "只需一阶梯度；对比之下 SFO 等拟牛顿法",
      "的内存随 minibatch 分块数线性增长（§5）。",
      "到大模型时代，这两个向量就是显存大头",
      "（第 7 页）。"], INK),
    ("论文列出的五个优点（§1）",
     ["① 更新幅度对梯度的缩放不变",
      "② 步长大致被超参数 α 约束",
      "③ 不要求目标平稳",
      "④ 适用于稀疏梯度",
      "⑤ 自然地带有一种步长退火"], ORANGE),
]
for k, (h, body, col) in enumerate(cards):
    x = 60 + k * (cw + 20)
    P.append(rect(x, by, cw, bh, "#FFFFFF", LINE, 1.2, 12))
    P.append(text(x + 22, by + 34, h, 16, weight=800, fill=col))
    P.append(text(x + 22, by + 66, body, 14, lh=1.6, family=FONT))

P.append(footer(1))
render("01-method-overview", "".join(P))
