"""03 · 架构对比：三种注意力掩码、五种结构（§3.2，Figure 3–4，Table 2）"""
from lib import *

P = []
P.append(header("架构对比：Encoder–Decoder + 去噪目标在全部 7 项上最好",
                "区分架构的关键是注意力掩码；为公平比较，按参数量 P 和计算量 M 对齐（§3.2，Figure 3–4，Table 2）",
                3, "§3.2 架构"))

y0 = 176
# ---------------- left top: masks ----------------
lw = 640
P.append(rect(60, y0, lw, 300, "#FFFFFF", LINE, 1.4, 14))
P.append(text(84, y0 + 36, "三种自注意力掩码（Figure 3）", 17, weight=700))
P.append(text(84, y0 + 58, "行 = 输出位置 y_{i}，列 = 输入位置 x_{j}；深色 = 允许注意", 12.5, fill=MUTED))
masks = [("全可见", "Encoder / BERT", lambda r, c: True),
         ("因果", "Decoder / 语言模型", lambda r, c: c <= r),
         ("带前缀的因果", "Prefix LM（前 3 个为前缀）", lambda r, c: c <= r or c < 3)]
cell = 26
for k, (nm, sub, fn) in enumerate(masks):
    gx = 100 + k * 205
    gy = y0 + 86
    P.append(grid(gx, gy, 5, 5, cell, fill_fn=lambda r, c, fn=fn: (BLUE if k != 2 or c >= 3 else ORANGE)
                  if fn(r, c) else PANEL2, stroke="#FFFFFF", sw=2))
    P.append(text(gx + 65, gy + 152, nm, 14.5, weight=700, anchor="middle"))
    P.append(text(gx + 65, gy + 172, sub, 12, fill=MUTED, anchor="middle"))
P.append(text(84, y0 + 284, "Prefix LM 在前缀（橙）上双向可见，在目标上因果；分类时它就很像 BERT。", 12.5))

# ---------------- left bottom: five structures ----------------
sy = y0 + 320
P.append(rect(60, sy, lw, 354, PANEL, LINE, 1.2, 14))
P.append(text(84, sy + 34, "参与比较的五种结构（§3.2.2）", 17, weight=700))
P.append(text(84, sy + 56, "P = 一个 12 层 BERT_{BASE} 大小栈的参数；M = 12+12 层 Enc-Dec 处理一对样本的 FLOPs", 12, fill=MUTED))
structs = [("Encoder-decoder", "12 + 12 层", "2P", "M", True),
           ("Enc-dec, shared", "编解码共享参数", "P", "M", False),
           ("Enc-dec, 6 layers", "6 + 6 层", "P", "M/2", False),
           ("Language model", "12 层，全因果", "P", "M", False),
           ("Prefix LM", "12 层，输入部分全可见", "P", "M", False)]
P.append(text(420, sy + 88, "参数", 12.5, weight=700, fill=MUTED, anchor="middle"))
P.append(text(500, sy + 88, "计算", 12.5, weight=700, fill=MUTED, anchor="middle"))
for i, (nm, sub, pp, mm, star) in enumerate(structs):
    y = sy + 100 + i * 46
    P.append(rect(72, y, lw - 24, 40, BLUE_LL if star else "#FFFFFF", BLUE if star else "none", 1.2, 8))
    P.append(text(86, y + 26, ("★ " if star else "") + nm, 14, weight=700, fill=BLUE if star else INK, family=FONT))
    P.append(text(270, y + 26, sub, 12.5, fill=MUTED))
    P.append(text(420, y + 26, pp, 15, weight=700, anchor="middle"))
    P.append(text(500, y + 26, mm, 15, weight=700, anchor="middle"))
P.append(text(84, sy + 342, "L+L 层 Enc-Dec 的参数 ≈ 2L 层 LM，计算量 ≈ L 层 LM：各自只处理输入或输出。", 12, fill=MUTED))

# ---------------- right: Table 2 ----------------
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(rect(rx, y0, rw, 674, "#FFFFFF", LINE, 1.4, 14))
P.append(text(rx + 22, y0 + 36, "结果（Table 2）：每种结构 × 两种预训练目标", 17, weight=700))
lgx = rx + 22
for nm, col in [("去噪目标", ORANGE), ("语言模型目标", FAINT)]:
    P.append(circle(lgx + 7, y0 + 60, 7, col, col, 1))
    P.append(text(lgx + 20, y0 + 65, nm, 12.5))
    lgx += estimate_width(nm, 12.5) + 50

t2 = {  # name: (denoising GLUE, SQuAD, SGLUE), (LM GLUE, SQuAD, SGLUE)
    "Encoder-decoder": ((83.28, 80.88, 71.36), (79.56, 76.02, 64.29)),
    "Enc-dec, shared": ((82.81, 80.63, 70.73), (79.60, 76.35, 63.50)),
    "Enc-dec, 6 layers": ((80.88, 77.59, 68.42), (78.67, 75.32, 64.06)),
    "Language model": ((74.70, 61.14, 55.02), (73.78, 53.81, 56.51)),
    "Prefix LM": ((81.82, 78.94, 68.11), (79.68, 76.87, 64.86)),
}
metrics = [("GLUE", 0, 70, 86), ("SQuAD (EM)", 1, 50, 84), ("SuperGLUE", 2, 50, 74)]
pw = (rw - 44 - 2 * 16) / 3
for m, (mn, idx, lo, hi) in enumerate(metrics):
    px = rx + 22 + m * (pw + 16)
    py = y0 + 86
    P.append(rect(px, py, pw, 384, PANEL, "none", 0, 10))
    P.append(text(px + pw / 2, py + 26, mn, 14, weight=700, anchor="middle"))
    P.append(text(px + pw / 2, py + 44, f"横轴 {lo}–{hi}", 11, fill=MUTED, anchor="middle"))
    X = lambda v: px + 14 + (pw - 28) * (v - lo) / (hi - lo)
    for i, (nm, (dn, lm)) in enumerate(t2.items()):
        y = py + 78 + i * 62
        P.append(text(px + 14, y - 8, nm, 11.5, weight=700 if i == 0 else 400, fill=BLUE if i == 0 else INK))
        P.append(line(px + 14, y + 10, px + pw - 14, y + 10, LINE, 1))
        P.append(line(X(lm[idx]), y + 10, X(dn[idx]), y + 10, ORANGE_L, 6))
        P.append(circle(X(lm[idx]), y + 10, 6, FAINT, FAINT, 1))
        P.append(circle(X(dn[idx]), y + 10, 7, ORANGE, ORANGE, 1))
        P.append(text(X(dn[idx]), y + 32, f"{dn[idx]}", 11, fill=ORANGE, weight=700, anchor="middle"))

ky = y0 + 490
P.append(rect(rx + 16, ky, rw - 32, 170, BLUE_LL, "none", 0, 10))
P.append(text(rx + 34, ky + 30, "怎么读", 15, weight=700, fill=BLUE))
P.append(text(rx + 34, ky + 58, [
    "① 标准 Encoder–Decoder + 去噪：7 项全部第一（GLUE 83.28）。参数 2P，但计算量与 P 参数的 LM 相同。",
    "② 编解码共享参数只掉一点（82.81），参数减半；层数减半（M/2）则明显变差（80.88）。",
    "③ 共享参数的 Enc-Dec 胜过 Prefix LM（81.82）：显式的 cross-attention 有用。",
    "④ 纯因果 LM 最差，SQuAD 只有 61.14；图中三项上去噪目标几乎总胜过 LM 目标（仅 LM 结构的 SGLUE 例外）。"],
    12.5, lh=1.7))

P.append(footer(3))
render("03-architectures", "".join(P))
