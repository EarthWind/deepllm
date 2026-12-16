"""01 · 方法总览：JEPA 一般形式（图 2）+ 只有一个目标 + V-JEPA 的一次前向（图 3）"""
from lib import *

P = []
P.append(header("V-JEPA 的结构：遮住视频的一部分，在表示空间里预测它",
                "左：论文图 2 的 JEPA 一般形式，以及 V-JEPA 不用的东西；右：论文图 3，一个 16 帧片段的一次前向",
                1, "01 · 方法总览"))
TOP = 176

# ---------------- left top: JEPA (fig 2) ----------------
LX, LW = 60, 500
P.append(rect(LX, TOP, LW, 330, BLUE_LL, BLUE, 1.6, 12))
P.append(text(LX + 20, TOP + 32, "JEPA 的一般形式（论文图 2）", 17, weight=800))
P.append(text(LX + 20, TOP + 54, "从 x 的表示预测 y 的表示；z 告诉预测器 y 在哪里", 13, fill=MUTED))
bx, by = LX + 60, TOP + 96
P.append(chip(bx, by + 160, 90, 34, "x：可见部分", PANEL2, LINE, INK, 13.5, 600))
P.append(chip(bx + 270, by + 160, 90, 34, "y：被遮部分", PANEL2, LINE, INK, 13.5, 600))
P.append(box(bx, by + 92, 90, 40, "x-encoder", 14, "#FFFFFF", BLUE, 1.6, 8, BLUE, 700))
P.append(box(bx + 270, by + 92, 90, 40, "y-encoder", 14, ORANGE_LL, ORANGE, 1.6, 8, ORANGE, 700))
P.append(arrow(bx + 45, by + 158, bx + 45, by + 134, MUTED, 1.4))
P.append(arrow(bx + 315, by + 158, bx + 315, by + 134, MUTED, 1.4))
P.append(box(bx + 130, by + 92, 100, 40, "predictor", 14, "#FFFFFF", BLUE, 1.6, 8, BLUE, 700))
P.append(arrow(bx + 92, by + 112, bx + 128, by + 112, BLUE, 1.5))
P.append(text(bx + 180, by + 176, "z = Δ_{y}", 14, fill=BLUE, anchor="middle", family=MATH, weight=700))
P.append(arrow(bx + 180, by + 160, bx + 180, by + 134, BLUE, 1.3, dash="4 3"))
P.append(text(bx + 180, by + 194, "y 的时空位置", 12, fill=BLUE, anchor="middle"))
P.append(rect(bx + 120, by, 200, 38, "#FFFFFF", INK, 1.6, 6))
P.append(ctext(bx + 220, by + 19, "D(ŝ_{y}, s_{y}) = L1", 15, family=MATH, weight=700))
P.append(path(f"M{bx+180},{by+92} L{bx+190},{by+40}", BLUE, 1.5, arrow=True))
P.append(path(f"M{bx+315},{by+92} L{bx+260},{by+40}", ORANGE, 1.5, arrow=True))
P.append(text(bx + 160, by + 72, "ŝ_{y}", 14, fill=BLUE, weight=700, family=MATH))
P.append(text(bx + 300, by + 72, "s_{y}", 14, fill=ORANGE, weight=700, family=MATH))

# ---------------- left bottom: a single objective ----------------
ly = TOP + 346
P.append(rect(LX, ly, LW, 300, "#FFFFFF", LINE, 1.2, 12))
P.append(text(LX + 20, ly + 32, "只有一个训练目标：特征预测", 17, weight=800))
P.append(text(LX + 20, ly + 54, "论文摘要列出的“不用”（without ...）", 13, fill=MUTED))
nots = ["预训练的图像编码器", "文本", "负样本", "像素重建", "人工标签"]
for i, s in enumerate(nots):
    col, row = i % 2, i // 2
    cx, cy = LX + 20 + col * 236, ly + 76 + row * 46
    P.append(rect(cx, cy, 222, 34, PANEL, LINE, 1.1, 6))
    P.append(text(cx + 14, cy + 22, "✕", 15, fill=ORANGE, weight=800))
    P.append(text(cx + 38, cy + 22, s, 14.5, fill=MUTED))
P.append(text(LX + 20, ly + 236, ["数据：VideoMix2M，约 200 万段公开视频", "（HowTo100M + Kinetics-400/600/700 + SSv2）"], 13.5, fill=INK))

# ---------------- right: forward pass (fig 3) ----------------
RX = 590
RW = W - 60 - RX
P.append(rect(RX, TOP, RW, 646, "#FFFFFF", LINE, 1.2, 12))
P.append(text(RX + 22, TOP + 32, "V-JEPA 的一次前向（论文图 3）", 17, weight=800))
P.append(legend(RX + 22, TOP + 60, [(BLUE_L, BLUE, "上下文 x / 梯度更新"), (mix(ORANGE_L, ORANGE, 0.7), ORANGE, "被遮的 y / EMA，不回传梯度")], 13))

masked = sample_spatial_mask(5, 2, 0.7)
n, cell = 14, 9
s1x, s1y = RX + 34, 330
P.append(text(RX + 22, 272, "片段：16 帧 → 8×14×14 = 1568 个 token", 13, fill=MUTED, weight=700))
P.append(frame_stack(s1x, s1y, n, cell, masked, frames=4))
P.append(text(s1x, s1y + n * cell + 22, ["遮挡在时间上贯穿：", "每帧遮同样的位置"], 12.5, fill=ORANGE, weight=600))

ex = RX + 270
P.append(arrow(s1x + 190, s1y + 60, ex - 4, s1y + 60, BLUE, 2))
P.append(vit_box(ex, s1y + 14, 150, 92, "x-encoder", ["E_{θ}（ViT-L / H）", "只处理可见 token"], BLUE))
P.append(text(ex + 75, s1y + 126, "[N × d]", 13, fill=BLUE, anchor="middle", family=MONO))

px = ex + 210
P.append(arrow(ex + 152, s1y + 60, px - 4, s1y + 60, BLUE, 2))
P.append(text(px - 4, s1y - 64, "mask token = 可学习向量 + 3D 位置编码", 12.5, fill=BLUE))
P.append(token_row(px + 20, s1y - 50, 6, 18, BLUE_LL, BLUE))
P.append(arrow(px + 85, s1y - 28, px + 85, s1y + 6, BLUE, 1.5, dash="4 3"))
P.append(text(px + 92, s1y - 6, "[M × d]", 12, fill=BLUE, family=MONO))
P.append(vit_box(px, s1y + 8, 170, 104, "predictor", ["P_{φ}：12 层 × 384 维", "输入 = 上下文 + mask token", "只输出 mask token 位置"], BLUE))

ox = px + 222
P.append(arrow(px + 172, s1y + 60, ox - 4, s1y + 60, BLUE, 2))
P.append(text(ox, s1y + 14, "预测 ŝ", 14, fill=BLUE, weight=700))
for i in range(3):
    P.append(token_row(ox, s1y + 30 + i * 24, 5, 17, BLUE_L, BLUE, 4))
P.append(text(ox, s1y + 120, "[M × d]", 13, fill=BLUE, family=MONO))

# target branch
s2y = 626
P.append(frame_stack(s1x, s2y, n, cell, set(), frames=4, all_color=ORANGE_L))
P.append(text(s1x, s2y + n * cell + 22, "完整片段，不遮", 12.5, fill=ORANGE, weight=600))
P.append(arrow(s1x + 190, s2y + 60, ex - 4, s2y + 60, ORANGE, 2))
P.append(vit_box(ex, s2y + 14, 150, 92, "y-encoder", ["E_{θ̄}：x-encoder 的 EMA", "看完整片段"], ORANGE))
P.append(text(ex + 75, s2y + 126, "[L × d]，L = 1568", 13, fill=ORANGE, anchor="middle", family=MONO))
# EMA
P.append(path(f"M{ex+75},{s1y+136} L{ex+75},{s2y+10}", ORANGE, 2, arrow=True, dash="7 5"))
P.append(text(ex + 86, s1y + 180, "EMA", 14, fill=ORANGE, weight=700))
P.append(text(ex + 86, s1y + 202, "m：0.998 → 1.0", 13, fill=ORANGE, weight=600))

P.append(arrow(ex + 152, s2y + 60, ox - 4, s2y + 60, ORANGE, 2))
P.append(text(ex + 164, s2y + 30, ["只保留被遮位置，stop-grad", "（代码里先做 layer norm）"], 12, fill=ORANGE))
P.append(text(ox, s2y + 14, "目标 s", 14, fill=ORANGE, weight=700))
for i in range(3):
    P.append(token_row(ox, s2y + 30 + i * 24, 5, 17, mix(ORANGE_L, ORANGE, 0.5 + 0.2 * i), ORANGE, 4))

# loss
lx, ly2 = ox - 30, 505
P.append(rect(lx, ly2, 190, 80, "#FFFFFF", INK, 1.8, 6))
P.append(ctext(lx + 95, ly2 + 24, "L1 损失（式 1、式 2）", 14, weight=700))
P.append(ctext(lx + 95, ly2 + 54, "(1/M) Σ_{k} ‖ŝ_{k} − s_{k}‖_{1}", 15, family=MATH, weight=700))
P.append(arrow(ox + 55, s1y + 106, ox + 55, ly2 - 2, BLUE, 1.6))
P.append(arrow(ox + 55, s2y + 28, ox + 55, ly2 + 82, ORANGE, 1.6))

P.append(text(RX + 22, TOP + 632, "每个片段采 2 种掩码：x-encoder、预测器各跑 2 次，y-encoder 只跑 1 次；预训练后丢掉预测器", 13.5, fill=MUTED))
P.append(footer(1))
render("01-method-overview", "".join(P))
