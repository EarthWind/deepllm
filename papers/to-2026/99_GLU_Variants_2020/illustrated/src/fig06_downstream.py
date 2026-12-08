"""06 · 表 2–4：下游任务（GLUE、SuperGLUE、SQuAD 开发集，单次微调）"""
from lib import *

P = []
P.append(header("表 2–4：下游任务上门控变体多数领先，但单次微调、噪声不小",
                "灰 = ReLU 基线（浅灰带 = ReLU ± T5 原文报告的标准差）；橙 = 只换激活；蓝 = 门控；虚线框 = T5 原文（同一模型，预训练用了 dropout）",
                6, "下游任务 · §3.3 表 2–4"))

names = ["ReLU", "GELU", "Swish", "GLU", "GEGLU", "Bilinear", "SwiGLU", "ReGLU"]
kind = {"ReLU": "base", "GELU": "act", "Swish": "act"}
COL = {"base": "#94A3B8", "act": ORANGE, "gate": BLUE}
data = {
    "GLUE 平均（表 2）": ([83.80, 83.86, 83.60, 84.20, 84.12, 83.79, 84.36, 84.67], 83.28, 0.235, 83.0, 85.0),
    "SuperGLUE 平均（表 3）": ([72.76, 72.98, 72.40, 73.95, 73.96, 73.81, 74.56, 73.66], 71.36, 0.416, 71.0, 75.0),
    "SQuAD v1.1 F1（表 4）": ([90.87, 90.79, 90.76, 90.69, 91.12, 91.06, 91.03, 91.18], 88.81, 0.226, 88.5, 91.5),
}
pw_total = (W - 120 - 2 * 20) / 3
for k, (title, (vals, t5, sd, lo, hi)) in enumerate(data.items()):
    x = 60 + k * (pw_total + 20)
    y = 178
    P.append(rect(x, y, pw_total, 520, "#FFFFFF", LINE, 1.2, 12))
    P.append(text(x + 20, y + 34, title, 17, weight=700))
    px, pw = x + 100, pw_total - 170
    X = lambda v: px + (v - lo) / (hi - lo) * pw
    top = y + 70
    base = vals[0]
    P.append(rect(X(base - sd), top - 6, X(base + sd) - X(base - sd), 9 * 42 + 2, "#E5E7EB", "none", 0, 0))
    best = max(vals)
    for i, (n, v) in enumerate(zip(names, vals)):
        yy = top + i * 42
        col = COL[kind.get(n, "gate")]
        P.append(text(x + 20, yy + 24, n, 14, weight=700, fill=col if col != "#94A3B8" else INK))
        P.append(rect(px, yy + 8, X(v) - px, 22, col, col, 1, 4))
        P.append(text(X(v) + 8, yy + 25, f"{v:.2f}", 13.5, weight=800 if v == best else 500, family=MONO))
    yy = top + 8 * 42
    P.append(text(x + 20, yy + 24, "T5 原文", 13.5, fill=MUTED))
    P.append(rect(px, yy + 8, X(t5) - px, 22, "#FFFFFF", MUTED, 1.4, 4, dash="4 3"))
    P.append(text(X(t5) + 8, yy + 25, f"{t5:.2f}", 13.5, family=MONO, fill=MUTED))
    for t in [lo, (lo + hi) / 2, hi]:
        P.append(text(X(t), top + 9 * 42 + 18, f"{t:g}", 12, anchor="middle", fill=MUTED, family=MONO))
    delta = best - base
    P.append(text(x + 20, y + 506, f"最好 − ReLU = +{delta:.2f}，约 {delta / sd:.1f} 个标准差（σ = {sd}）", 13.5, weight=700, fill=BLUE))

by = 718
P.append(rect(60, by, W - 120, 120, PANEL, "none", 0, 12))
P.append(text(84, by + 34, "怎么读这三张表", 15.5, weight=700))
P.append(text(84, by + 66, ["· 没有一个变体在三张表上都第一：GLUE 是 ReGLU，SuperGLUE 是 SwiGLU，SQuAD F1 是 ReGLU；每个任务都只微调了一次。",
                            "· 门控的优势在 SuperGLUE 上最清楚（SwiGLU 高 1.8，约 4σ）；T5 原文那一行更低，作者归因于预训练时用了 dropout。"], 14, lh=1.65))
P.append(footer(6))
render("06-downstream-results", "".join(P))
