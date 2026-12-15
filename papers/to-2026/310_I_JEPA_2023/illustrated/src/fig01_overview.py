"""01 · 方法总览：三种自监督架构（图 2）+ I-JEPA 流程（图 3）"""
from lib import *

P = []
P.append(header("I-JEPA 的结构：上下文分支预测，目标分支出答案",
                "左：论文图 2 的三种自监督架构，差别在于损失算在哪里；右：论文图 3，I-JEPA 的一次前向",
                1, "01 · 方法总览"))

# ---------------- left: three architectures ----------------
LX, LW = 60, 520
cards = [
    ("(a) 联合嵌入架构 JEA", "SimCLR · BYOL · DINO · iBOT", "D(s_{x}, s_{y})", "两个视图的表示要相近；会坍缩", "jea"),
    ("(b) 生成架构", "MAE · BEiT · SimMIM", "D(ŷ, y)", "在像素 / token 上重建；z 容量小就不坍缩", "gen"),
    ("(c) 联合嵌入预测架构 JEPA", "I-JEPA", "D(ŝ_{y}, s_{y})", "在表示空间里预测；会坍缩，需要不对称", "jepa"),
]
cy = 176
ch = 206
for i, (t, who, loss, note, kind) in enumerate(cards):
    y = cy + i * (ch + 14)
    hl = kind == "jepa"
    P.append(rect(LX, y, LW, ch, BLUE_LL if hl else PANEL, BLUE if hl else LINE, 1.8 if hl else 1.2, 12))
    P.append(text(LX + 18, y + 30, t, 17, weight=800, fill=INK))
    P.append(text(LX + 18, y + 52, who, 13, fill=MUTED))
    # mini diagram
    bx = LX + 30
    by = y + 72
    P.append(chip(bx, by + 92, 70, 30, "x", PANEL2, LINE, INK, 15, 600))
    P.append(chip(bx + 230, by + 92, 70, 30, "y", PANEL2, LINE, INK, 15, 600))
    P.append(box(bx - 5, by + 42, 80, 36, "x-enc", 14, "#FFFFFF", INK, 1.4, 8, INK, 600))
    P.append(arrow(bx + 35, by + 92, bx + 35, by + 80, MUTED, 1.4))
    if kind == "jea":
        P.append(box(bx + 225, by + 42, 80, 36, "y-enc", 14, "#FFFFFF", INK, 1.4, 8, INK, 600))
        P.append(arrow(bx + 265, by + 92, bx + 265, by + 80, MUTED, 1.4))
        P.append(rect(bx + 100, by - 4, 110, 32, "#FFFFFF", INK, 1.4, 4))
        P.append(ctext(bx + 155, by + 12, loss, 14, family=MATH, weight=700))
        P.append(path(f"M{bx+35},{by+42} L{bx+100},{by+20}", MUTED, 1.4))
        P.append(path(f"M{bx+265},{by+42} L{bx+210},{by+20}", MUTED, 1.4))
    elif kind == "gen":
        P.append(box(bx + 110, by + 42, 90, 36, "decoder", 14, "#FFFFFF", INK, 1.4, 8, INK, 600))
        P.append(arrow(bx + 75, by + 60, bx + 108, by + 60, MUTED, 1.4))
        P.append(text(bx + 155, by + 104, "z", 14, fill=MUTED, anchor="middle", family=MATH, italic=True))
        P.append(arrow(bx + 155, by + 92, bx + 155, by + 80, MUTED, 1.3, dash="4 3"))
        P.append(rect(bx + 200, by - 4, 110, 32, "#FFFFFF", INK, 1.4, 4))
        P.append(ctext(bx + 255, by + 12, loss, 14, family=MATH, weight=700))
        P.append(path(f"M{bx+155},{by+42} L{bx+215},{by+28}", MUTED, 1.4))
        P.append(path(f"M{bx+265},{by+92} L{bx+280},{by+28}", MUTED, 1.4))
    else:
        P.append(box(bx + 225, by + 42, 80, 36, "y-enc", 14, ORANGE_LL, ORANGE, 1.6, 8, ORANGE, 700))
        P.append(arrow(bx + 265, by + 92, bx + 265, by + 80, MUTED, 1.4))
        P.append(box(bx + 110, by + 42, 90, 36, "predictor", 14, "#FFFFFF", BLUE, 1.6, 8, BLUE, 700))
        P.append(box(bx - 5, by + 42, 80, 36, "x-enc", 14, "#FFFFFF", BLUE, 1.6, 8, BLUE, 700))
        P.append(arrow(bx + 75, by + 60, bx + 108, by + 60, BLUE, 1.5))
        P.append(text(bx + 155, by + 104, "z", 14, fill=BLUE, anchor="middle", family=MATH, italic=True))
        P.append(arrow(bx + 155, by + 92, bx + 155, by + 80, BLUE, 1.3, dash="4 3"))
        P.append(rect(bx + 160, by - 4, 120, 32, "#FFFFFF", INK, 1.6, 4))
        P.append(ctext(bx + 220, by + 12, loss, 14, family=MATH, weight=700))
        P.append(path(f"M{bx+155},{by+42} L{bx+185},{by+28}", BLUE, 1.4))
        P.append(path(f"M{bx+265},{by+42} L{bx+255},{by+28}", ORANGE, 1.4))
    P.append(text(LX + 360, y + 92, wrap(note, 140, 13.5), 13.5, fill=BLUE if hl else MUTED, weight=600 if hl else 400))

# ---------------- right: I-JEPA pipeline ----------------
RX = 610
P.append(rect(RX, 176, W - 60 - RX, 646, "#FFFFFF", LINE, 1.2, 12))
P.append(text(RX + 22, 206, "I-JEPA 的一次前向（论文图 3）", 18, weight=800))
P.append(legend(RX + 22, 232, [(BLUE_L, BLUE, "上下文分支：梯度更新"), (ORANGE_L, ORANGE, "目标分支：EMA 更新，不回传梯度"),
                                (GRAY_P, LINE, "未使用的图块")], 13))

n, cell = 8, 19
ctx = rect_set(n, 0, 0, 8, 8)
tg = [rect_set(n, 1, 4, 3, 3), rect_set(n, 4, 0, 3, 2), rect_set(n, 5, 5, 3, 3)]
for t in tg:
    ctx -= t
ctx -= rect_set(n, 0, 7, 8, 1)
gx, gy = RX + 40, 300
# context row (top)
P.append(text(gx, gy - 12, "上下文块（去掉与目标重叠的图块）", 13.5, fill=BLUE, weight=700))
P.append(patch_grid(gx, gy, n, cell, ctx, []))
# full image (bottom)
gy2 = 560
P.append(text(gx, gy2 - 12, "整张图的全部图块", 13.5, fill=ORANGE, weight=700))
P.append(patch_grid(gx, gy2, n, cell, set(range(64)), [], tcolor=ORANGE).replace(BLUE_L, ORANGE_L))

ex = gx + n * cell + 50
P.append(arrow(gx + n * cell + 6, gy + 76, ex - 4, gy + 76, BLUE, 2))
P.append(vit_box(ex, gy + 30, 150, 92, "上下文编码器", ["f_{θ}（ViT）", "只处理可见图块"], BLUE))
P.append(arrow(gx + n * cell + 6, gy2 + 76, ex - 4, gy2 + 76, ORANGE, 2))
P.append(vit_box(ex, gy2 + 30, 150, 92, "目标编码器", ["f_{θ̄}（ViT）", "处理整张图"], ORANGE))
# EMA
P.append(path(f"M{ex+75},{gy+124} L{ex+75},{gy2+26}", ORANGE, 2, arrow=True, dash="7 5"))
P.append(text(ex + 86, (gy + gy2) / 2 + 40, "EMA", 14, fill=ORANGE, weight=700))
P.append(raw_text(ex + 86, (gy + gy2) / 2 + 64, f"{tbar()} ← m {tbar()} + (1 − m) θ", 16, fill=ORANGE))
P.append(text(ex + 86, (gy + gy2) / 2 + 88, "m：0.996 → 1.0", 13.5, fill=ORANGE, weight=700))

# predictor
px = ex + 200
P.append(arrow(ex + 152, gy + 76, px - 4, gy + 76, BLUE, 2))
P.append(text(ex + 160, gy + 64, "s_{x}", 15, fill=BLUE, weight=700, family=MATH))
P.append(vit_box(px, gy + 22, 170, 108, "预测器", ["g_{φ}（窄 ViT，384 维）", "输入：s_{x} + 位置 token", "每个目标块调用一次"], BLUE))
# mask tokens
P.append(text(px, gy - 40, "mask token = 共享向量 + 目标位置的位置编码", 13, fill=BLUE))
P.append(token_row(px + 10, gy - 28, 6, 18, BLUE_LL, BLUE))
P.append(arrow(px + 85, gy - 6, px + 85, gy + 20, BLUE, 1.6, dash="4 3"))

# outputs
ox = px + 220
P.append(arrow(px + 172, gy + 76, ox - 4, gy + 76, BLUE, 2))
P.append(text(ox, gy + 40, "预测 ŝ_{y}(1..M)", 15, fill=BLUE, weight=700))
for i in range(3):
    P.append(token_row(ox, gy + 56 + i * 26, 5, 18, BLUE_L, BLUE))
# targets
P.append(arrow(ex + 152, gy2 + 76, ox - 4, gy2 + 76, ORANGE, 2))
P.append(text(ex + 164, gy2 + 64, "s_{y} → 在输出上挖目标块", 13.5, fill=ORANGE, weight=700))

for i in range(3):
    P.append(token_row(ox, gy2 + 56 + i * 26, 5, 18, mix(ORANGE_L, ORANGE, 0.55 + 0.2 * i), ORANGE))
P.append(text(ox, gy2 + 150, "目标 s_{y}(1..M) · stop-grad", 15, fill=ORANGE, weight=700))

# loss
lx, ly = ox - 20, (gy + gy2) / 2 + 30
P.append(rect(lx, ly, 170, 76, "#FFFFFF", INK, 1.8, 6))
P.append(ctext(lx + 85, ly + 24, "损失（式 1）", 14, weight=700))
P.append(ctext(lx + 85, ly + 52, "Σ_{j∈Bi} ‖ŝ_{j} − s_{j}‖²", 15, family=MATH, weight=700))
P.append(arrow(ox + 55, gy + 136, ox + 55, ly - 2, BLUE, 1.6))
P.append(arrow(ox + 55, gy2 + 52, ox + 55, ly + 78, ORANGE, 1.6))

P.append(text(RX + 22, 808, "预训练结束后丢掉预测器，用目标编码器输出的平均池化当作图像表示", 14, fill=MUTED))
P.append(footer(1))
render("01-method-overview", "".join(P))
