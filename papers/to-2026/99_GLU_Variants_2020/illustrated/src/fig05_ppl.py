"""05 · 表 1：预训练困惑度（C4 留出集 log-perplexity）"""
from lib import *

P = []
P.append(header("表 1：门控变体的预训练困惑度全部低于 ReLU，只换激活几乎没变化",
                "灰 = ReLU 基线；橙 = 只换激活（GELU、Swish）；蓝 = 门控 FFN。参数与计算量全部相同",
                5, "关键结果 · §3.2 表 1"))

T = [("ReLU", 1.997, 0.005, 1.677, "base"), ("GELU", 1.983, 0.005, 1.679, "act"), ("Swish", 1.994, 0.003, 1.683, "act"),
     ("GLU", 1.982, 0.006, 1.663, "gate"), ("Bilinear", 1.960, 0.005, 1.648, "gate"), ("GEGLU", 1.942, 0.004, 1.633, "gate"),
     ("SwiGLU", 1.944, 0.010, 1.636, "gate"), ("ReGLU", 1.953, 0.003, 1.645, "gate")]
COL = {"base": "#94A3B8", "act": ORANGE, "gate": BLUE}

def chart(x, y, w, h, key, lo, hi, title, sub, err=False):
    out = [rect(x, y, w, h, "#FFFFFF", LINE, 1.2, 12)]
    out.append(text(x + 22, y + 34, title, 17, weight=700))
    out.append(text(x + 22, y + 58, sub, 13, fill=MUTED))
    rows = sorted(T, key=lambda r: r[key])
    px, pw = x + 120, (w - 300 if err else w - 200)
    X = lambda v: px + (v - lo) / (hi - lo) * pw
    top = y + 86
    for t in [lo + k * (hi - lo) / 4 for k in range(5)]:
        out.append(line(X(t), top - 6, X(t), top + 8 * 46, LINE, 1, dash="3 3"))
        out.append(text(X(t), top + 8 * 46 + 20, f"{t:.3f}", 12, fill=MUTED, anchor="middle", family=MONO))
    base = [r for r in T if r[0] == "ReLU"][0][key]
    out.append(line(X(base), top - 10, X(base), top + 8 * 46, "#94A3B8", 1.6))
    for i, r in enumerate(rows):
        yy = top + i * 46
        col = COL[r[4]]
        v = r[key]
        out.append(text(x + 22, yy + 24, r[0], 15, weight=800 if r[4] == "gate" else 600, fill=col if r[4] != "base" else INK))
        out.append(rect(px, yy + 8, X(v) - px, 24, col, col, 1, 4))
        if err:
            sd = r[2]
            out.append(line(X(v - sd), yy + 20, X(v + sd), yy + 20, INK, 1.6))
            out.append(line(X(v - sd), yy + 13, X(v - sd), yy + 27, INK, 1.6))
            out.append(line(X(v + sd), yy + 13, X(v + sd), yy + 27, INK, 1.6))
            lab = f"{v:.3f} ±{r[2]:.3f}"
        else:
            lab = f"{v:.3f}"
        if err:
            out.append(text(x + w - 20, yy + 26, lab, 13.5, weight=700, family=MONO, anchor="end"))
        else:
            out.append(text(X(v) + 10, yy + 26, lab, 13.5, weight=700, family=MONO))
    return "".join(out)

P.append(chart(60, 178, 740, 520, 3, 1.62, 1.70, "524,288 步（完整训练）", "log-perplexity，越低越好；横轴从 1.62 起；灰竖线 = ReLU", err=False))
P.append(chart(820, 178, 720, 520, 1, 1.92, 2.00, "65,536 步（4 次运行均值 ± 标准差）", "横轴从 1.92 起；误差线 = 论文给出的标准差", err=True))

by = 718
P.append(rect(60, by, W - 120, 120, PANEL, "none", 0, 12))
P.append(text(84, by + 34, "相对 ReLU 的改善（配套代码第 4 节算出）", 15.5, weight=700))
cards = [("GEGLU", "−0.044", "困惑度 × 0.957", BLUE), ("SwiGLU", "−0.041", "困惑度 × 0.960", BLUE),
         ("Bilinear", "−0.029", "没有激活也赢", BLUE), ("GELU / Swish", "+0.002 / +0.006", "只换激活：无改善", ORANGE),
         ("65K 步 GEGLU", "≈ 11σ", "差距远大于运行间噪声", INK)]
for i, (n, v, s, col) in enumerate(cards):
    x = 84 + i * 292
    P.append(text(x, by + 74, v, 22, weight=800, fill=col))
    P.append(text(x, by + 100, f"{n} · {s}", 13, fill=MUTED))
P.append(footer(5))
render("05-perplexity-results", "".join(P))
