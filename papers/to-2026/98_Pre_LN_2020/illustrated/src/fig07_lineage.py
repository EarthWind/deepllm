"""07 · 归一化位置的演化：本文之前、本文、之后。上方时间线，下方四种放置方式的公式。"""
from lib import *

P = []
P.append(header("从 Post-LN 到 Pre-RMSNorm：本文给“为什么改”补上了理由",
                "灰 = Post-LN 路线；蓝 = Pre-Norm 路线；橙 = 本文。下方为四种常见的归一化放置方式",
                7, "历史与后续"))

# ---------------- timeline ----------------
ty = 372
x0, x1 = 100, 1500
P.append(line(x0, ty, x1, ty, LINE, 3))
years = [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024]


def XY(y):
    return x0 + (x1 - x0) * (y - 2017) / 7.3


for yv in years:
    P.append(circle(XY(yv), ty, 6, "#FFFFFF", INK, 1.6))
    P.append(text(XY(yv), ty + 30, str(yv), 14, weight=700, fill=MUTED, anchor="middle"))

events = [  # (x-year, up?, level, title, sub, color)
    (2017.0, True, 0, "Transformer", "Post-LN + warm-up", MUTED),
    (2018.2, False, 0, "BERT", "Post-LN", MUTED),
    (2018.5, True, 1, "tensor2tensor · Baevski & Auli", "已用 Pre-LN", BLUE),
    (2019.1, False, 1, "GPT-2", "Pre-LN + 最后一层 LN", BLUE),
    (2019.6, True, 0, "Wang et al. · RMSNorm", "深层用 Pre-LN；只除均方根", BLUE),
    (2020.1, False, 0, "本文", "解释 warm-up 与 LN 位置", ORANGE),
    (2020.5, True, 1, "Admin", "Post-LN 的初始化修正", MUTED),
    (2021.3, False, 1, "CogView Sandwich-LN", "子层前后都加 LN", BLUE),
    (2022.2, True, 0, "DeepNet / DeepNorm", "Post-LN 训到 1000 层", MUTED),
    (2023.1, False, 0, "LLaMA 等", "Pre-Norm + RMSNorm 成默认", BLUE),
    (2024.0, True, 1, "Gemma 2 · OLMo 2", "再调整 norm 位置求稳定", BLUE),
]
for yv, up, lvl, t, s, col in events:
    x = XY(yv)
    h = 52 + lvl * 74
    yb = ty - h if up else ty + h
    P.append(line(x, ty, x, yb, col, 1.4, dash="3 3"))
    P.append(circle(x, ty, 7 if col == ORANGE else 5, col, col, 1))
    bw = max(estimate_width(t, 15), estimate_width(s, 13)) + 28
    by = yb - 56 if up else yb
    P.append(rect(x - bw / 2, by, bw, 56, ORANGE_LL if col == ORANGE else "#FFFFFF", col, 1.4 if col != ORANGE else 2,
                  8))
    P.append(text(x, by + 23, t, 15, weight=700, fill=col if col != MUTED else INK, anchor="middle"))
    P.append(text(x, by + 44, s, 13, fill=MUTED, anchor="middle"))

# ---------------- four placements ----------------
cy = 636
P.append(text(60, cy - 20, "四种放置方式（F = 注意力或 FFN 子层）", 17, weight=700))
cards = [
    ("Post-LN", "x ← LN(x + F(x))", "原始 Transformer、BERT", "主干上有 LN；需要 warm-up", MUTED),
    ("Pre-LN / Pre-RMSNorm", "x ← x + F(LN(x))", "GPT-2、LLaMA 等主流 LLM", "主干恒等；范数随深度增长", BLUE),
    ("Sandwich / 前后都加", "x ← x + LN(F(LN(x)))", "CogView、Gemma 2/3", "再压一次子层输出的尺度", BLUE),
    ("DeepNorm", "x ← LN(α·x + F(x))，α > 1", "DeepNet", "放大残差 + 缩小初始化", MUTED),
]
cw = (1480 - 3 * 20) / 4
for i, (k, f, who, note, col) in enumerate(cards):
    x = 60 + i * (cw + 20)
    P.append(rect(x, cy, cw, 200, BLUE_LL if col == BLUE else PANEL, col if col == BLUE else LINE, 1.4, 10))
    P.append(text(x + 18, cy + 34, k, 16.5, weight=700, fill=col if col == BLUE else INK))
    P.append(rect(x + 18, cy + 52, cw - 36, 44, "#FFFFFF", LINE, 1, 6))
    P.append(text(x + 30, cy + 80, f, 14.5, family=MONO, fill=INK))
    P.append(text(x + 18, cy + 130, who, 14, weight=600))
    P.append(text(x + 18, cy + 160, note, 13.5, fill=MUTED))

P.append(footer(7))
render("07-norm-lineage", "".join(P))
