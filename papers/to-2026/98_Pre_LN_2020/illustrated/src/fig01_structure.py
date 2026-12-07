"""01 · Post-LN 与 Pre-LN 的层结构（图 1、表 1）"""
from lib import *

P = []
P.append(header("唯一的区别：LayerNorm 挡在主干上，还是放进残差分支里",
                "灰 = Post-LN（原始 Transformer）；蓝 = Pre-LN；橙 = 主干上的 LayerNorm。依据图 1 与表 1",
                1, "两种结构"))


def vline(x, y1, y2, col=INK, sw=2.0):
    return arrow(x, y1, x, y2, col, sw)


# ---------------- Post-LN (left) ----------------
cx = 300
P.append(text(cx, 196, "Post-LN", 24, weight=800, anchor="middle"))
P.append(text(cx, 222, "x = LN(x + Sublayer(x))", 15, family=MONO, fill=MUTED, anchor="middle"))
P.append(ctext(cx, 254, "x_{l}", 20, family=MATH, weight=700))
bw = 190
# attention
P.append(vline(cx, 266, 296))
P.append(box(cx - bw / 2, 298, bw, 46, "Self-Attention", 17, PANEL, INK))
P.append(vline(cx, 344, 372))
P.append(plus_node(cx, 386))
P.append(poly_arrow([(cx, 280), (cx + 150, 280), (cx + 150, 386), (cx + 16, 386)], MUTED, 1.6))
P.append(vline(cx, 400, 424, ORANGE, 2.4))
P.append(box(cx - bw / 2, 426, bw, 42, "LayerNorm", 17, ORANGE_LL, ORANGE, 2.0, color=ORANGE, weight=700))
# ffn
P.append(vline(cx, 468, 500, ORANGE, 2.4))
P.append(box(cx - bw / 2, 502, bw, 46, "FFN", 17, PANEL, INK))
P.append(vline(cx, 548, 576))
P.append(plus_node(cx, 590))
P.append(poly_arrow([(cx, 484), (cx + 150, 484), (cx + 150, 590), (cx + 16, 590)], MUTED, 1.6))
P.append(vline(cx, 604, 628, ORANGE, 2.4))
P.append(box(cx - bw / 2, 630, bw, 42, "LayerNorm", 17, ORANGE_LL, ORANGE, 2.0, color=ORANGE, weight=700))
P.append(vline(cx, 672, 700))
P.append(ctext(cx, 716, "x_{l+1}", 20, family=MATH, weight=700))
P.append(rect(cx - 160, 742, 320, 40, PANEL2, "none", 0, 8))
P.append(ctext(cx, 762, "× L 层 → 直接接 softmax", 15.5, fill=INK, weight=600))
P.append(text(cx - 205, 452, ["主干上", "的 LN"], 14, fill=ORANGE, weight=700, anchor="middle"))
P.append(text(cx - 205, 656, ["主干上", "的 LN"], 14, fill=ORANGE, weight=700, anchor="middle"))

# ---------------- Pre-LN (middle) ----------------
mx = 860          # main residual line
bx = 760          # branch boxes center
P.append(text(810, 196, "Pre-LN", 24, weight=800, fill=BLUE, anchor="middle"))
P.append(text(810, 222, "x = x + Sublayer(LN(x))", 15, family=MONO, fill=MUTED, anchor="middle"))
P.append(ctext(mx, 254, "x_{l}", 20, family=MATH, weight=700, fill=BLUE))
bw2 = 170
# main identity path
P.append(path(f"M{mx},266 L{mx},372", BLUE, 3.4))
P.append(path(f"M{mx},400 L{mx},576", BLUE, 3.4))
P.append(path(f"M{mx},604 L{mx},690", BLUE, 3.4))
P.append(arrow(mx, 688, mx, 702, BLUE, 2.2))
P.append(plus_node(mx, 386, stroke=BLUE))
P.append(plus_node(mx, 590, stroke=BLUE))
# branch 1
P.append(poly_arrow([(mx, 282), (bx, 282), (bx, 296)], INK, 1.6))
P.append(box(bx - bw2 / 2, 298, bw2, 34, "LayerNorm", 15.5, BLUE_LL, BLUE, 1.6, color=BLUE, weight=700))
P.append(vline(bx, 332, 342))
P.append(box(bx - bw2 / 2, 344, bw2, 34, "Self-Attention", 15.5, PANEL, INK))
P.append(poly_arrow([(bx, 378), (bx, 386), (mx - 16, 386)], INK, 1.6))
# branch 2
P.append(poly_arrow([(mx, 486), (bx, 486), (bx, 500)], INK, 1.6))
P.append(box(bx - bw2 / 2, 502, bw2, 34, "LayerNorm", 15.5, BLUE_LL, BLUE, 1.6, color=BLUE, weight=700))
P.append(vline(bx, 536, 546))
P.append(box(bx - bw2 / 2, 548, bw2, 34, "FFN", 15.5, PANEL, INK))
P.append(poly_arrow([(bx, 582), (bx, 590), (mx - 16, 590)], INK, 1.6))
P.append(ctext(mx, 716, "x_{l+1}", 20, family=MATH, weight=700, fill=BLUE))
P.append(text(mx + 24, 480, ["恒等", "主干"], 15, fill=BLUE, weight=700))
P.append(rect(660, 742, 320, 40, BLUE_LL, "none", 0, 8))
P.append(ctext(820, 762, "× L 层 → **Final LayerNorm** → softmax", 15.5, fill=BLUE, weight=600))

P.append(line(1048, 180, 1048, 800, LINE, 1.2))

# ---------------- right: comparison ----------------
rx = 1080
P.append(text(rx, 200, "两种结构，五处不同", 19, weight=700))
rows = [
    ("主干上的 LN", "每个子层之后都有", "没有，主干是恒等路径"),
    ("输出之前", "直接接 softmax", "额外一层 Final LN"),
    ("隐状态尺度", "‖x^{post,5}‖^{2} ≈ 1.5d，不随层变", "随层数线性增长"),
    ("最后一层梯度", "O(d√ln d)，与 L 无关", "O(d√(ln d / L))"),
    ("warm-up", "必需，且步数敏感", "可以去掉"),
]
y = 228
P.append(text(rx + 136, y + 12, "Post-LN", 14.5, weight=700, fill=INK))
P.append(text(rx + 316, y + 12, "Pre-LN", 14.5, weight=700, fill=BLUE))
for i, (k, a, b) in enumerate(rows):
    yy = y + 30 + i * 84
    P.append(rect(rx, yy, 460, 74, PANEL if i % 2 == 0 else "#FFFFFF", LINE, 1.0, 8))
    P.append(text(rx + 14, yy + 42, k, 14.5, weight=700, fill=ORANGE if i >= 2 else INK))
    P.append(text(rx + 136, yy + 32, a.split("，")[0], 13.5, fill=INK))
    if "，" in a:
        P.append(text(rx + 136, yy + 56, a.split("，", 1)[1], 13.5, fill=MUTED))
    P.append(text(rx + 316, yy + 32, b.split("，")[0], 13.5, fill=BLUE, weight=600))
    if "，" in b:
        P.append(text(rx + 316, yy + 56, b.split("，", 1)[1], 13.5, fill=BLUE))

P.append(rect(rx, 690, 460, 92, ORANGE_LL, ORANGE, 1.3, 10))
P.append(text(rx + 18, 722, ["Pre-LN 不是本文发明：tensor2tensor、Baevski & Auli、", "Sparse Transformer、GPT-2 已在用。本文的贡献是",
                             "**解释为什么它不需要 warm-up**。"], 14, lh=1.5, fill=INK))

P.append(footer(1))
render("01-post-vs-pre", "".join(P))
