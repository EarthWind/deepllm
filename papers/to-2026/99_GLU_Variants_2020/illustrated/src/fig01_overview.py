"""01 · 方法总览：一个模板（式 6）+ 八个被比较的 FFN + 实验平台（§3）"""
from lib import *

P = []
P.append(header("方法总览：一个模板，填两个空，比八种 FFN",
                "空 ① = 激活函数（橙）；空 ② = 要不要第二条线性路径 V 并逐元素相乘（蓝）。其余条件全部相同",
                1, "全流程 · §1–3"))

# ---------- left: template ----------
lx, ly, lw, lh = 60, 178, 600, 500
P.append(rect(lx, ly, lw, lh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 22, ly + 34, "FFN 模板（无 bias，T5 写法）", 17, weight=700))
cx = lx + 300
P.append(box(cx - 80, ly + 420, 160, 44, "x ∈ R^{768}", 15, fill=PANEL2, stroke=LINE, weight=700))
P.append(box(cx - 200, ly + 320, 150, 52, "W", 17, fill=PANEL2, stroke=INK, weight=700, sub="768 × d_{ff}", sub_size=12))
P.append(box(cx + 50, ly + 320, 150, 52, "V", 17, fill=BLUE_LL, stroke=BLUE, color=BLUE, weight=700, sub="768 × d_{ff}", sub_size=12, sub_color=BLUE, dash="6 4"))
P.append(box(cx - 200, ly + 226, 150, 50, "① 激活", 17, fill=ORANGE_LL, stroke=ORANGE, color=ORANGE, weight=800))
P.append(circle(cx, ly + 186, 22, BLUE, BLUE, 1))
P.append(ctext(cx, ly + 186, "⊗", 22, fill="#FFFFFF", weight=800))
P.append(text(cx + 32, ly + 178, "② 门控", 15, weight=800, fill=BLUE))
P.append(box(cx - 80, ly + 92, 160, 52, "W_{2}", 17, fill=PANEL2, stroke=INK, weight=700, sub="d_{ff} × 768", sub_size=12))
P.append(poly_arrow([(cx - 20, ly + 420), (cx - 20, ly + 396), (cx - 125, ly + 396), (cx - 125, ly + 374)], INK, 1.6))
P.append(poly_arrow([(cx + 20, ly + 420), (cx + 20, ly + 396), (cx + 125, ly + 396), (cx + 125, ly + 374)], BLUE, 1.6, dash="6 4"))
P.append(arrow(cx - 125, ly + 320, cx - 125, ly + 278, INK, 1.6))
P.append(poly_arrow([(cx - 125, ly + 226), (cx - 125, ly + 186), (cx - 24, ly + 186)], INK, 1.6))
P.append(poly_arrow([(cx + 125, ly + 320), (cx + 125, ly + 186), (cx + 24, ly + 186)], BLUE, 1.6, dash="6 4"))
P.append(arrow(cx, ly + 164, cx, ly + 146, INK, 1.6))
P.append(text(lx + 22, ly + 76, "没有 ② 时（虚线去掉），⊗ 退化为直连，就是标准 FFN", 13, fill=MUTED))

# ---------- right: 8 rows ----------
rx, ry, rw = 680, 178, 860
P.append(rect(rx, ry, rw, 500, PANEL, LINE, 1.2, 12))
P.append(text(rx + 22, ry + 34, "参与比较的 8 种 FFN（式 2、3、6）", 17, weight=700))
hdr = [("名称", rx + 22), ("公式", rx + 170), ("① 激活", rx + 560), ("② 门控", rx + 680), ("d_{ff}", rx + 780)]
for t, x in hdr:
    P.append(text(x, ry + 70, t, 13.5, weight=700, fill=MUTED))
rows = [("ReLU", "max(xW_{1}, 0) W_{2}", "ReLU", False, "3072", True),
        ("GELU", "GELU(xW_{1}) W_{2}", "GELU", False, "3072", False),
        ("Swish", "Swish_{1}(xW_{1}) W_{2}", "Swish", False, "3072", False),
        ("GLU", "(σ(xW) ⊗ xV) W_{2}", "sigmoid", True, "2048", False),
        ("Bilinear", "(xW ⊗ xV) W_{2}", "无", True, "2048", False),
        ("ReGLU", "(max(0, xW) ⊗ xV) W_{2}", "ReLU", True, "2048", False),
        ("GEGLU", "(GELU(xW) ⊗ xV) W_{2}", "GELU", True, "2048", False),
        ("SwiGLU", "(Swish_{1}(xW) ⊗ xV) W_{2}", "Swish", True, "2048", False)]
for i, (n, f, a, g, dff, base) in enumerate(rows):
    y = ry + 104 + i * 46
    if i == 3:
        P.append(line(rx + 22, y - 30, rx + rw - 22, y - 30, LINE, 1.2))
    if g:
        P.append(rect(rx + 12, y - 28, rw - 24, 40, BLUE_LL, "none", 0, 6))
    P.append(text(rx + 22, y, n, 15.5, weight=800, fill=BLUE if g else (MUTED if base else INK)))
    P.append(text(rx + 170, y, f, 15, family=MATH))
    P.append(text(rx + 560, y, a, 14, fill=ORANGE if a != "无" else MUTED, weight=700))
    P.append(text(rx + 680, y, "✓" if g else "—", 15, fill=BLUE if g else MUTED, weight=800))
    P.append(text(rx + 780, y, dff, 14, family=MONO))
P.append(text(rx + 22, ry + 478, "上 3 行：只换激活（橙）；下 5 行：加门控（蓝底），门路上再分别配 5 种激活", 13, fill=MUTED))

# ---------- bottom: setup ----------
by = 698
P.append(rect(60, by, W - 120, 140, PANEL, "none", 0, 12))
P.append(text(84, by + 32, "实验平台：完全沿用 T5-base，只换 FFN（§3）", 15.5, weight=700))
items = [("模型", ["encoder-decoder 各 12 层", "d_{model} 768 · 12 头"]),
         ("预训练", ["C4 span 填空 · 524,288 步", "batch 128 · 不用 dropout"]),
         ("测方差", ["每种结构另训 4 个", "65,536 步的短模型"]),
         ("微调", ["GLUE + SuperGLUE + SQuAD", "混合，只微调一次"]),
         ("指标", ["C4 留出集 log-ppl", "各任务开发集最好分"])]
for i, (t, ls) in enumerate(items):
    x = 84 + i * 292
    P.append(text(x, by + 66, t, 14, weight=800, fill=INK))
    P.append(text(x, by + 92, ls, 13.5, lh=1.5, fill=INK))
P.append(footer(1))
render("01-method-overview", "".join(P))
