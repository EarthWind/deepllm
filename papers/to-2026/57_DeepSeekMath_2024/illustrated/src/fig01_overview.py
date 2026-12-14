"""01 · 方法总览：三阶段、每阶段的数据 / 配置 / 产出（§2.3、§3、§4.2）"""
from lib import *

P = []
P.append(header("方法总览：继续预训练 → SFT → GRPO，三个阶段各出一个 7B 模型",
                 "看到一个分数，先问它来自哪个模型、什么评测协议。蓝 = 数据与预训练；橙 = GRPO 强化学习",
                 1, "总览 · §2.3 / §3 / §4"))

ty = 176
colw = (W - 120 - 2 * 30) / 3
cols = [
    ("① 继续预训练", "§2.3", BLUE, BLUE_LL, "DeepSeekMath-Base 7B"),
    ("② 数学监督微调", "§3", INK, PANEL, "DeepSeekMath-Instruct 7B"),
    ("③ 强化学习（GRPO）", "§4", ORANGE, ORANGE_LL, "DeepSeekMath-RL 7B"),
]
ch = 470
for k, (t, sec, col, fill, out) in enumerate(cols):
    x = 60 + k * (colw + 30)
    P.append(rect(x, ty, colw, ch, "#FFFFFF", col if k != 1 else LINE, 1.6, 14))
    P.append(rect(x, ty, colw, 52, fill, "none", 0, 14))
    P.append(text(x + 22, ty + 34, t, 20, weight=800, fill=col))
    P.append(text(x + colw - 22, ty + 34, sec, 14, fill=MUTED, anchor="end", weight=600))
    if k < 2:
        P.append(arrow(x + colw + 4, ty + ch / 2, x + colw + 26, ty + ch / 2, INK, 2.2))
    # output box
    P.append(rect(x + 20, ty + ch - 76, colw - 40, 56, fill, col, 1.8, 10))
    P.append(ctext(x + colw / 2, ty + ch - 48, "产出：" + out, 16, fill=col, weight=800))

# ---- column 1: data mixture bar ----
x = 60
P.append(text(x + 22, ty + 86, "起点：DeepSeek-Coder-Base-v1.5 7B", 15, weight=700))
P.append(text(x + 22, ty + 108, "取学习率衰减前的检查点（表 4 中带 † 的那一行）", 12.5, fill=MUTED))
P.append(text(x + 22, ty + 142, "500B token 的数据配比", 15, weight=700))
mix_ = [("DeepSeekMath Corpus", 56, BLUE), ("GitHub 代码", 20, mix(BLUE, "#FFFFFF", 0.35)),
        ("arXiv", 10, mix(BLUE, "#FFFFFF", 0.55)), ("中英通用文本", 10, mix(BLUE, "#FFFFFF", 0.7)),
        ("AlgebraicStack", 4, mix(BLUE, "#FFFFFF", 0.82))]
bx, bw_ = x + 22, colw - 44
cx_ = bx
for lab, p, c in mix_:
    w = bw_ * p / 100
    P.append(rect(cx_, ty + 154, w, 30, c, "#FFFFFF", 1.2, 3))
    cx_ += w
for i, (lab, p, c) in enumerate(mix_):
    yy = ty + 210 + i * 24
    P.append(rect(bx, yy - 12, 14, 14, c, "none", 0, 3))
    P.append(text(bx + 22, yy, f"{lab}", 13.5))
    P.append(text(bx + bw_, yy, f"{p}% ≈ {p*5}B", 13.5, anchor="end", weight=700, fill=BLUE if i == 0 else INK))
P.append(text(bx, ty + 346, wrap("120B 的语料被读了约 280B token，约 2.3 遍（自己算）。峰值学习率 4.2e-4，batch 10M token。", bw_, 13), 13, fill=MUTED, lh=1.45))

# ---- column 2: SFT ----
x = 60 + colw + 30
P.append(text(x + 22, ty + 86, "776K 条中英文数学样本，三种解题格式", 15, weight=700))
fmts = [("CoT", "自然语言一步步推导 → 答案"),
        ("PoT", "写 Python 程序 → 执行结果就是答案"),
        ("工具集成", "推理与代码交替，读执行结果再继续")]
for i, (a, b) in enumerate(fmts):
    yy = ty + 106 + i * 48
    P.append(chip(x + 22, yy, 96, 36, a, size=15, weight=700))
    P.append(text(x + 132, yy + 24, b, 13.5))
P.append(text(x + 22, ty + 270, "来源", 14, weight=700))
P.append(text(x + 22, ty + 294, wrap("英文：GSM8K / MATH 题配工具式解答，MathInstruct 子集，Lila-OOD 训练集；中文：K-12 题，76 个子主题，CoT + 工具式解答。", colw - 44, 13), 13, lh=1.45, fill=MUTED))
P.append(text(x + 22, ty + 368, "500 步 · batch 256 · 恒定学习率 5e-5 · 拼接到 4K", 13, weight=600))

# ---- column 3: RL ----
x = 60 + 2 * (colw + 30)
P.append(text(x + 22, ty + 86, "只用 SFT 里 GSM8K / MATH 类的 CoT 题", 15, weight=700))
P.append(text(x + 22, ty + 108, "约 144K 题；其他题刻意不用，用来看域外效果", 12.5, fill=MUTED))
rl = [("每题采样", "G = 64 个回答"), ("奖励", "奖励模型打分（基于 Base 7B）"),
      ("优势", "组内 (r − 均值) / 标准差"), ("价值模型", "不要"), ("KL 系数 β", "0.04，直接加在损失里"),
      ("策略学习率", "1e-6"), ("最大长度 / batch", "1024 / 1024"), ("每次探索后", "只更新 1 次")]
for i, (a, b) in enumerate(rl):
    yy = ty + 128 + i * 28
    P.append(rect(x + 22, yy, colw - 44, 25, PANEL if i % 2 == 0 else "#FFFFFF", "none", 0, 4))
    P.append(text(x + 32, yy + 18, a, 13.5, weight=600))
    P.append(text(x + colw - 32, yy + 18, b, 13.5, anchor="end", fill=ORANGE if a in ("价值模型", "优势") else INK, weight=700 if a in ("价值模型", "优势") else 400))

# ---- bottom: score ladder ----
by = ty + ch + 30
bh = 150
P.append(rect(60, by, W - 120, bh, PANEL, LINE, 1.2, 12))
P.append(text(84, by + 30, "MATH 上的五个数字，各自对应不同的模型与协议", 16, weight=800))
items = [("36.2", "Base · 少样本 CoT", BLUE), ("46.8", "Instruct · CoT Top-1", INK),
         ("51.7", "RL · CoT Top-1", ORANGE), ("58.8", "RL · 工具集成 Top-1", ORANGE), ("60.9", "RL · 64 路自洽投票", ORANGE)]
iw = (W - 168 - 4 * 16) / 5
for i, (v, lab, col) in enumerate(items):
    xx = 84 + i * (iw + 16)
    P.append(rect(xx, by + 46, iw, 58, "#FFFFFF", col if col != INK else LINE, 1.4, 10))
    P.append(text(xx + 18, by + 84, v, 24, weight=800, fill=col))
    P.append(text(xx + 92, by + 81, lab, 13.5, weight=600))
P.append(text(84, by + 134, "把 36.2 → 51.7 整段叫作“GRPO 的增益”是错的：GRPO 在同协议下贡献的是 46.8 → 51.7（+4.9）。", 13.5, weight=600))

P.append(footer(1))
render("01-method-overview", "".join(P))
