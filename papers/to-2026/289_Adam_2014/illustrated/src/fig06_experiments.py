"""06 · 实验：§6.1–§6.4 的设置与论文自己的结论 + 一个自己跑的玩具比赛"""
import math
from lib import *

P = []
P.append(header("实验：从凸的逻辑回归到 CNN，Adam 都不比最好的基线差",
                "橙 = Adam；灰 = 基线（SGD+Nesterov、AdaGrad、RMSProp、AdaDelta、SFO）。上排只转述论文图 1–4 的结论，不重画曲线；下排是自己跑的玩具问题",
                6, "实验 · §6"))

ty = 172
cw = (W - 120 - 3 * 16) / 4
th = 370
exps = [
    ("§6.1 逻辑回归（图 1）", "凸目标，不用担心局部极小",
     ["MNIST：784 维像素，L2 正则，batch 128；α_{t} = α/√t（与 §4 理论一致）",
      "IMDB：1 万维词袋，极稀疏，50% dropout"],
     ["MNIST：Adam ≈ SGD+Nesterov，都快于 AdaGrad",
      "IMDB：AdaGrad 大幅领先 Nesterov；Adam 与 AdaGrad 一样快"]),
    ("§6.2 多层网络（图 2）", "非凸，§4 的理论不覆盖",
     ["2 个隐藏层 × 1000 ReLU，batch 128",
      "(a) 带 dropout；(b) 确定性目标 + L2，对比拟牛顿法 SFO"],
     ["dropout 下 Adam 收敛最好",
      "SFO 每次迭代慢 5–10 倍，内存随 minibatch 数线性增长；遇到 dropout 不收敛"]),
    ("§6.3 卷积网络（图 3）", "CIFAR-10，c64-c64-c128-1000",
     ["3 段 5×5 卷积 + 3×3 池化（步幅 2），1000 ReLU 全连接",
      "输入白化；输入层与全连接层 dropout；45 个 epoch"],
     ["前 3 个 epoch Adam、AdaGrad 都下降很快；之后 AdaGrad 明显变慢",
      "v̂ 几个 epoch 后趋于 0、被 ε 主导，主要靠 m 降方差",
      "比 SGD+动量只略好，但省去按层手调学习率"]),
    ("§6.4 偏差校正（图 4）", "VAE，β₁ × β₂ × α 网格",
     ["β₁ ∈ {0, 0.9}，β₂ ∈ {0.99, 0.999, 0.9999}",
      "log₁₀α 从 −5 到 −1"],
     ["β₂ 接近 1 时不校正会不稳定",
      "任何超参下 Adam 都 ≥ RMSProp（第 2 页）"]),
]
for k, (h, sub, setup, res) in enumerate(exps):
    x = 60 + k * (cw + 16)
    P.append(rect(x, ty, cw, th, "#FFFFFF", LINE, 1.2, 12))
    P.append(text(x + 18, ty + 34, h, 16, weight=800))
    P.append(text(x + 18, ty + 58, sub, 12.5, fill=MUTED))
    P.append(tag(x + 18, ty + 74, "设置", fill=MUTED, size=12, h=22))
    yy = ty + 118
    for s in setup:
        lines = wrap(s, cw - 40, 13)
        P.append(text(x + 18, yy, lines, 13, lh=1.45))
        yy += 13 * 1.45 * len(lines) + 6
    yy = max(yy + 8, ty + 200)
    P.append(tag(x + 18, yy, "论文结论", fill=ORANGE, size=12, h=22))
    yy += 44
    for s in res:
        lines = wrap("· " + s, cw - 40, 13.5)
        P.append(text(x + 18, yy, lines, 13.5, lh=1.45, weight=500))
        yy += 13.5 * 1.45 * len(lines) + 6

# ---------- bottom: toy race ----------
by = ty + th + 20
bh = H - 60 - by
P.append(rect(60, by, W - 120, bh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(84, by + 34, "自己跑的玩具比赛（code/adam_minimal.py 第 7 节）：只演示机制，不是基准", 16.5, weight=800))
P.append(text(84, by + 58, "所有方法相同初始化，学习率从一个小网格里手挑；论文的做法是在稠密网格上搜索后报告最好设置（§6 开头）", 12.5, fill=MUTED))
half = (W - 168 - 24) / 2
races = [("(a) 病态二次型（曲率 100 与 1，300 步带噪梯度）最终损失，对数刻度",
          [("SGD", 1.28e-3), ("Momentum", 3.45e-6), ("AdaGrad", 3.30e-6), ("RMSProp", 1.18e-3), ("Adam", 2.06e-5)], True),
         ("(b) 稀疏词袋逻辑回归，5 个 epoch，batch 32 的训练 NLL",
          [("SGD", 0.4320), ("Nesterov", 0.4357), ("AdaGrad", 0.2275), ("RMSProp", 0.4212), ("Adam", 0.2857)], False)]
for j, (title, data, logs) in enumerate(races):
    x = 84 + j * (half + 24)
    P.append(text(x, by + 90, title, 13.5, weight=700))
    lx, lw = x + 100, half - 190
    for k, (n, v) in enumerate(data):
        yy = by + 102 + k * 28
        col = ORANGE if n == "Adam" else (BLUE if n == "AdaGrad" and not logs else FAINT)
        if logs:
            frac = (math.log10(v) + 6.5) / (math.log10(2e-3) + 6.5)
            lab = f"{v:.2e}"
        else:
            frac = v / 0.45
            lab = f"{v:.4f}"
        P.append(text(lx - 10, yy + 17, n, 13.5, anchor="end", weight=700 if n == "Adam" else 500))
        P.append(rect(lx, yy + 4, frac * lw, 18, col, "none", 0, 3))
        P.append(text(lx + frac * lw + 8, yy + 18, lab, 12.5, weight=700, fill=col if col != FAINT else MUTED))
P.append(text(84, by + bh - 12, "读法：(a) 动量和 AdaGrad 在这个确定步数下更低，Adam 居中——没有哪个优化器处处最好；(b) 按坐标自适应的 AdaGrad、Adam 明显好于一个学习率走天下的 SGD，与 §6.1 的 IMDB 结论同向",
              12.5, fill=MUTED))

P.append(footer(6))
render("06-experiments", "".join(P))
