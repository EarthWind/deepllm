"""07 · 论文之后：AMSGrad（收敛反例）、AdamW（解耦权重衰减）、大模型里的显存账本"""
from lib import *

P = []
P.append(header("论文之后：一个反例、一个修正、一本显存账",
                "橙 = 修正后的做法（AMSGrad、AdamW）；灰 = 原始 Adam 的问题；蓝 = 大模型里的实际配置。本页内容都不在原论文里，数值自己算",
                7, "后续 · Reddi 2018 / Loshchilov & Hutter 2019 / 大模型"))

ty = 172
cw = (W - 120 - 40) / 3
th = 452

# ---------- col 1: AMSGrad ----------
x = 60
P.append(rect(x, ty, cw, th, "#FFFFFF", LINE, 1.2, 12))
P.append(step_badge(x + 34, ty + 32, 1, ORANGE))
P.append(text(x + 58, ty + 38, "AMSGrad：v 不许变小", 17, weight=800))
P.append(text(x + 24, ty + 66, "Reddi、Kale、Kumar，ICLR 2018 最佳论文", 13, fill=MUTED))
P.append(text(x + 24, ty + 104, ["问题：v 是滑动平均，一个罕见的大梯度很快被", "“忘掉”，有效学习率 α/√v 随之变大。§4 证明里",
                                 "隐含要求它单调不增，Adam 并不保证。"], 14, lh=1.55))
P.append(text(x + 24, ty + 196, "反例：f_{t}(x) = C·x（每 3 步一次），否则 −x，x ∈ [−1, 1]", 13.5, weight=600))
# number line
nx, ny, nw = x + 50, ty + 254, cw - 100
P.append(line(nx, ny, nx + nw, ny, INK, 1.6))
for v, lab in ((-1, "−1"), (0, "0"), (1, "+1")):
    xx = nx + (v + 1) / 2 * nw
    P.append(line(xx, ny - 6, xx, ny + 6, INK, 1.4))
    P.append(ctext(xx, ny + 22, lab, 13, fill=MUTED))
P.append(circle(nx, ny, 9, ORANGE, ORANGE))
P.append(ctext(nx, ny - 26, "AMSGrad", 13, fill=ORANGE, weight=800))
P.append(circle(nx + nw, ny, 9, FAINT, FAINT))
P.append(ctext(nx + nw, ny - 26, "Adam", 13, fill=MUTED, weight=800))
P.append(ctext(nx, ny + 44, "最优点", 12.5, fill=MUTED))
P.append(ctext(nx + nw, ny + 44, "最差点", 12.5, fill=MUTED))
P.append(text(x + 24, ty + 340, "自己算（C = 3，β₁ = 0，β₂ = 1/(1+C²) = 0.1）：", 13.5, weight=600))
P.append(text(x + 24, ty + 368, "Adam 停在 +1，平均 regret 0.665", 14, fill=MUTED, weight=700))
P.append(text(x + 24, ty + 394, "AMSGrad 到 −1，平均 regret 0.007", 14, fill=ORANGE, weight=700))
P.append(rect(x + 20, ty + 410, cw - 40, 30, ORANGE_LL, ORANGE, 1, 6))
P.append(ctext(x + cw / 2, ty + 425, "修正：v̂_{t} = max(v̂_{t−1}, v_{t})", 14, fill=ORANGE, weight=700, family=MATH))

# ---------- col 2: AdamW ----------
x = 60 + cw + 20
P.append(rect(x, ty, cw, th, ORANGE_LL, ORANGE, 1.4, 12))
P.append(step_badge(x + 34, ty + 32, 2, ORANGE))
P.append(text(x + 58, ty + 38, "AdamW：权重衰减别进梯度", 17, weight=800, fill=ORANGE))
P.append(text(x + 24, ty + 66, "Loshchilov & Hutter，arXiv 2017 / ICLR 2019", 13, fill=MUTED))
P.append(text(x + 24, ty + 104, "Adam + L2：g ← g + λθ，衰减项也被 √v̂ 除掉", 14, weight=600))
P.append(text(x + 24, ty + 132, "AdamW：θ ← θ − α(m̂/(√v̂+ε) + λθ)", 15.5, family=MATH, weight=700, fill=ORANGE))
P.append(text(x + 24, ty + 168, "两个权重从 +1 出发，2000 步后的值（自己算）：", 13.5, weight=600))
rows = [("", "梯度大而噪", "梯度极小"),
        ("Adam + L2", "+1.434", "−0.017"),
        ("AdamW", "+0.468", "+0.090"),
        ("纯衰减", "0.135", "0.135")]
cx = [x + 24, x + 200, x + 330]
for k, row in enumerate(rows):
    yy = ty + 204 + k * 34
    for j, c in enumerate(row):
        col = MUTED if k == 0 else (ORANGE if k == 2 and j else INK)
        P.append(text(cx[j], yy, c, 14 if k == 0 else 15, weight=700 if (k and j) or k == 0 else 600, fill=col,
                      family=MATH if (k and j) else FONT))
P.append(text(x + 24, ty + 356, ["Adam + L2：梯度大的权重几乎没被衰减，梯度小的", "被衰减得过狠；AdamW 对两者施加同一个收缩因子",
                                 "（大梯度那个还随噪声随机游走）"], 13.5, lh=1.55))

# ---------- col 3: memory ----------
x = 60 + 2 * (cw + 20)
P.append(rect(x, ty, cw, th, "#FFFFFF", LINE, 1.2, 12))
P.append(step_badge(x + 34, ty + 32, 3, BLUE))
P.append(text(x + 58, ty + 38, "大模型里：m、v 就是显存大头", 17, weight=800))
P.append(text(x + 24, ty + 70, "fp32 的 m + v = 8 字节/参数；混合精度全部状态 16 字节/参数", 13, fill=MUTED))
P.append(text(x + 24, ty + 90, "（fp16 权重 2 + 梯度 2 + fp32 主权重 4 + m 4 + v 4，ZeRO 的算法）", 12.5, fill=MUTED))
mem = [("Transformer base 65M", 0.5, 1.0), ("GPT-3 175B", 1400, 2800), ("Llama 3 405B", 3240, 6480)]
for k, (n, mv, tot) in enumerate(mem):
    yy = ty + 130 + k * 70
    P.append(text(x + 24, yy, n, 14.5, weight=700))
    fmt = (lambda g: f"{g:.1f} GB" if g < 10 else f"{g / 1000:.2f} TB")
    P.append(text(x + 24, yy + 28, "m + v：", 13.5, fill=MUTED))
    P.append(text(x + 90, yy + 28, fmt(mv), 16, weight=800, fill=BLUE, family=MATH))
    P.append(text(x + 220, yy + 28, "全部：", 13.5, fill=MUTED))
    P.append(text(x + 270, yy + 28, fmt(tot), 16, weight=800, family=MATH))
P.append(text(x + 24, ty + 352, "大模型常见配置（如 GPT-3）：Adam β₁=0.9、β₂=0.95，", 13.5))
P.append(text(x + 24, ty + 376, "权重衰减 0.1；后来多用 AdamW。", 13.5))
P.append(text(x + 24, ty + 412, ["省显存的后续：ZeRO 分片优化器状态、Adafactor", "分解二阶矩、8-bit 优化器状态等"], 13, fill=MUTED, lh=1.5))

# ---------- bottom: timeline ----------
by = ty + th + 20
bh = H - 60 - by
P.append(rect(60, by, W - 120, bh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(84, by + 36, "时间线", 17, weight=800))
events = [("2011", "AdaGrad", FAINT), ("2012", "RMSProp（课程讲义）", FAINT), ("2014-12", "Adam arXiv v1", ORANGE),
          ("2015", "ICLR 2015 发表", ORANGE), ("2017-01", "arXiv v9（本图解依据）", ORANGE), ("2018", "AMSGrad 反例", MUTED),
          ("2019", "AdamW 发表于 ICLR", ORANGE), ("2025", "ICLR 时间检验奖", INK)]
lx0, lx1 = 120, W - 120
ly = by + 98
P.append(line(lx0, ly, lx1, ly, LINE, 3))
step = (lx1 - lx0) / (len(events) - 1)
for k, (d, e, col) in enumerate(events):
    xx = lx0 + k * step
    P.append(circle(xx, ly, 9, col, col))
    P.append(ctext(xx, ly - 30, d, 15, weight=800, fill=col if col != FAINT else MUTED))
    P.append(ctext(xx, ly + 32, e, 13.5))
P.append(text(84, by + bh - 18, "今天大模型训练默认的优化器仍是 Adam 家族（主要是 AdamW）；本文的两条滑动平均和偏差校正几乎原样保留", 13.5, fill=MUTED))

P.append(footer(7))
render("07-after-the-paper", "".join(P))
