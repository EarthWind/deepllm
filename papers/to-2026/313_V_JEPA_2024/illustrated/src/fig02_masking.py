"""02 · 3D multi-block 掩码：切 token、两种掩码、信息泄漏（示意）、四种策略（表 4）"""
import random
from lib import *

P = []
P.append(header("3D multi-block 掩码：遮大块，并且在时间上贯穿",
                "视频相邻帧几乎一样，只遮几帧会被“抄答案”；遮挡贯穿整段片段，模型只能从别的空间位置推断（§3.2、§4.4、附录 B、E.4）",
                2, "02 · 掩码策略"))
TOP = 176

# ---------------- tokenization strip ----------------
P.append(rect(60, TOP, 940, 112, PANEL, LINE, 1.2, 12))
P.append(text(80, TOP + 30, "先把视频切成 token（附录 B，图 7）", 15.5, weight=800))
steps = [("16 帧 × 224 × 224 × 3", "帧间隔 4，约 2 秒"), ("3D 卷积 2 × 16 × 16", "时间步长 2，空间步长 16"),
         ("8 × 14 × 14 × d", "+ 3D sin-cos 位置编码"), ("1568 × d", "展平；没有 [cls] token")]
sx = 80
for i, (a, b) in enumerate(steps):
    w = 196
    P.append(rect(sx, TOP + 46, w, 52, "#FFFFFF", LINE, 1.1, 8))
    P.append(ctext(sx + w / 2, TOP + 64, a, 14, weight=700))
    P.append(ctext(sx + w / 2, TOP + 86, b, 12, fill=MUTED))
    if i < 3:
        P.append(arrow(sx + w + 4, TOP + 72, sx + w + 30, TOP + 72, INK, 1.5))
    sx += w + 34

# ---------------- two masks ----------------
my = TOP + 128
P.append(rect(60, my, 940, 300, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, my + 30, "每个片段同时采两种掩码（橙 = 被遮的 y，蓝 = 上下文 x）", 15.5, weight=800))
n, cell = 14, 9
masks = [("short-range", 8, 0.15, sample_spatial_mask(11, 8, 0.15), "8 个块 × 每块 15%", "约 63%"),
         ("long-range", 2, 0.7, sample_spatial_mask(5, 2, 0.7), "2 个块 × 每块 70%", "约 82%")]
for i, (name, nb, sc, m, desc, ratio) in enumerate(masks):
    bx = 84 + i * 460
    P.append(frame_stack(bx, my + 112, n, cell, m, frames=4))
    tx = bx + 200
    P.append(text(tx, my + 84, name, 17, weight=800, fill=ORANGE))
    P.append(text(tx, my + 112, desc, 14))
    P.append(text(tx, my + 134, "长宽比 0.75–1.5，可重叠，取并集", 12.5, fill=MUTED))
    P.append(text(tx, my + 156, "时间上贯穿全部 8 个位置", 12.5, fill=MUTED))
    P.append(text(tx, my + 192, f"按官方代码模拟的掩码率：{ratio}", 13, fill=INK, weight=700))
    P.append(text(tx, my + 212, "（示意；论文说平均约 90%）", 12, fill=MUTED))
P.append(text(80, my + 284, "官方代码：同一批次块大小相同；上下文和目标都截到批内最短长度（multiblock3d.py:197、200），论文没提", 12.5, fill=MUTED))

# ---------------- leakage (schematic) ----------------
RX = 1020
RW = W - 60 - RX
P.append(rect(RX, TOP, RW, 428, "#FFFFFF", LINE, 1.2, 12))
P.append(text(RX + 20, TOP + 32, "为什么要遮大块：离线索有多远", 17, weight=800))
P.append(text(RX + 20, TOP + 56, wrap("被遮 token 到最近可见 token 的平均距离（单位：token，时空三维；本文代码第 3 部分，示意）", RW - 40, 12.5),
              12.5, fill=MUTED))
leak = [("逐 token 随机 90%", 1.13, False), ("random-tube[0.9]", 1.59, False),
        ("multi-block short", 2.20, True), ("multi-block long", 4.66, True)]
yy = TOP + 110
for lab, v, ours in leak:
    P.append(text(RX + 20, yy + 15, lab, 13.5, fill=BLUE if ours else INK, weight=700 if ours else 400))
    P.append(rect(RX + 190, yy + 2, RW - 260, 18, PANEL2, "none", 0, 3))
    P.append(hbar(RX + 190, yy + 2, RW - 260, 18, v / 5.0, BLUE if ours else FAINT, f"{v:.2f}", 13.5, BLUE if ours else INK))
    yy += 36
P.append(text(RX + 20, yy + 20, wrap("距离≈1：几乎每个被遮 token 旁边都有可见邻居，照着描就能猜对，学不到语义。", RW - 40, 13.5), 13.5, fill=INK))
P.append(text(RX + 20, yy + 84, wrap("贯穿时间：如果只遮某几帧，模型可以直接从前后帧的同一位置抄答案。", RW - 40, 13.5), 13.5, fill=INK))

# ---------------- table 4 ----------------
ty = TOP + 446
P.append(text(60, ty + 22, "四种遮法（表 4：ViT-L/16，K710+SSv2 预训练，冻结 + attentive probe，单视角 Top-1）", 15.5, weight=800))
P.append(text(W - 60, ty + 22, "示意：前面的帧在左下；causal 中被排除在 x 之外的帧整帧画橙色", 12, fill=FAINT, anchor="end"))
rng = random.Random(7)
tube = set(rng.sample(range(196), int(0.9 * 196)))
mb = sample_spatial_mask(5, 2, 0.7)
causal_front = sample_spatial_mask(21, 4, 0.15)
cards = [
    ("random-tube[0.9]", "随机遮 90% 的“管子”", [tube] * 4, (51.5, 46.4, 55.6), False,
     "零散小块，靠邻居就能猜"),
    ("causal multi-block[6]", "x 只来自前 6 帧", [causal_front, set(range(196)), set(range(196)), set(range(196))],
     (61.3, 49.8, 66.9), False, "只看过去，预测未来"),
    ("causal multi-block[12]", "x 只来自前 12 帧", [causal_front, causal_front, causal_front, set(range(196))],
     (71.9, 63.6, 72.2), False, "看得多一些，仍不如双向"),
    ("multi-block（默认）", "在整段视频上遮时空块", [mb] * 4, (72.9, 67.4, 72.8), True,
     "大块、贯穿时间、双向"),
]
cw = (W - 120 - 3 * 18) / 4
for i, (name, sub, m, vals, ours, note) in enumerate(cards):
    x = 60 + i * (cw + 18)
    y = ty + 40
    P.append(rect(x, y, cw, 188, BLUE_LL if ours else "#FFFFFF", BLUE if ours else LINE, 1.8 if ours else 1.2, 10))
    P.append(text(x + 14, y + 26, name, 15, weight=800, fill=BLUE if ours else INK))
    P.append(text(x + 14, y + 46, sub, 12, fill=MUTED))
    P.append(frame_stack(x + 18, y + 84, 14, 5, m, frames=4, dx=10, dy=-7, gap=0.8))
    for j, (lab, v) in enumerate(zip(["K400", "SSv2", "IN1K"], vals)):
        vx = x + 140 + j * 62
        P.append(ctext(vx + 24, y + 82, lab, 12, fill=MUTED, weight=700))
        P.append(ctext(vx + 24, y + 110, f"{v}", 19, weight=800, fill=BLUE if ours else INK))
    P.append(text(x + 14, y + 176, note, 12.5, fill=BLUE if ours else MUTED, weight=600 if ours else 400))
P.append(footer(2))
render("02-masking-3d", "".join(P))
