"""00 · 封面：一句话 + multi-block 掩码与 I-JEPA 前向缩略 + 关键数字"""
from lib import *

P = []
P.append(text(60, 92, "论文方法图解 · 共 8 张", 17, fill=MUTED, weight=700))
P.append(text(60, 150, "I-JEPA", 46, weight=800))
P.append(text(60, 200, "Self-Supervised Learning from Images with a", 25, weight=700))
P.append(text(60, 234, "Joint-Embedding Predictive Architecture", 25, weight=700))
P.append(text(60, 274, "第一个真正训练出来的 JEPA：用一个上下文块，预测同一张图里几个目标块的表示", 19, weight=600))
P.append(text(60, 302, "Assran, Duval, Misra, Bojanowski, Vincent, Rabbat, LeCun, Ballas · Meta AI FAIR 等 · arXiv 2023-01-19 · ICCV 2023",
              13, fill=MUTED))

P.append(rect(60, 322, 680, 214, PANEL, LINE, 1.4, 12))
P.append(text(84, 356, "一句话", 15, weight=700))
P.append(text(84, 390, ["遮住一张图的几个**大块**，让网络只看剩下的**上下文**，",
                        "去猜被遮块经过**目标编码器**之后的**表示**，而不是像素。",
                        "不需要把一张图增强成两个视图，ViT-H/14 在 16 张 A100 上",
                        "不到 72 小时训完，线性探测 ImageNet **79.3%**。",
                        "防坍缩靠 **EMA 目标编码器 + 不对称的预测器**，没有正则项。"], 16.5, lh=1.6))

P.append(text(60, 568, "目录", 15, weight=700, fill=MUTED))
toc = ["01 方法总览：三种架构与一次前向", "02 multi-block 掩码",
       "03 预测器：位置 token 与窄 ViT", "04 防坍缩：EMA 与不对称",
       "05 消融：掩码与预测目标", "06 主要结果与算力",
       "07 可视化、脉络与局限"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 350, 596 + row * 26, t, 14.5))

# ---------------- right: one multi-block sample + mini flow ----------------
rx, ry, rw, rh = 790, 60, 750, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "一次 multi-block 采样（16×16 图块，示意）", 18, weight=700))
P.append(legend(rx + 24, ry + 68, [(BLUE_L, BLUE, "上下文：编码器只看这些"),
                                     (ORANGE, ORANGE, "4 个目标块：各占 15–20%"),
                                     (GRAY_P, FAINT, "不用")], 13.5, 22))

N, cell = 16, 23
gx, gy = rx + 30, ry + 100
targets = [rect_set(N, 1, 8, 6, 7), rect_set(N, 3, 2, 7, 6), rect_set(N, 9, 7, 6, 7), rect_set(N, 7, 10, 7, 6)]
square = rect_set(N, 0, 0, 15, 15)
tall = set().union(*targets)
context = square - tall
P.append(patch_grid(gx, gy, N, cell, context, targets, show_ids=True))
ratio = len(context) / (N * N)
P.append(text(gx, gy + N * cell + 28, f"上下文 = 85–100% 的大块 − 与目标重叠的图块（这里占 {ratio:.0%}）", 13.5, fill=MUTED))

# mini flow on the right part
fx = gx + N * cell + 40
fw = rx + rw - 24 - fx
y0 = gy + 6
P.append(vit_box(fx, y0, fw, 64, "上下文编码器 f_{θ}", "ViT，只处理蓝色图块", BLUE, 16))
P.append(arrow(fx + fw / 2, y0 + 66, fx + fw / 2, y0 + 96, BLUE))
P.append(vit_box(fx, y0 + 98, fw, 64, "预测器 g_{φ}", "窄 ViT + 目标位置 token", BLUE, 16))
P.append(arrow(fx + fw / 2, y0 + 164, fx + fw / 2, y0 + 194, BLUE))
P.append(box(fx, y0 + 196, fw, 58, "L2：ŝ_{y} 对 s_{y}", 16, "#FFFFFF", INK, 1.6, 12, INK, 700,
             sub="只在目标块的图块上算", sub_size=12.5))
P.append(arrow(fx + fw / 2, y0 + 352, fx + fw / 2, y0 + 258, ORANGE))
P.append(vit_box(fx, y0 + 354, fw, 64, "目标编码器 f_{θ̄}", "看整张图；EMA，不回传梯度", ORANGE, 16))
P.append(text(fx + fw / 2 + 14, y0 + 296, ["目标 s_{y}，stop-grad", "EMA 动量 0.996 → 1.0"], 13.5, fill=ORANGE, weight=700))

P.append(rect(rx + 24, ry + 540, rw - 48, 58, BLUE_LL, BLUE_L, 1, 8))
P.append(ctext(rx + rw / 2, ry + 569, "损失算在表示空间：目标是“先编码整张图，再挖出目标块”的输出", 16, fill=INK, weight=600))

# ---------------- bottom numbers ----------------
nums = [("79.3%", "ImageNet 线性探测，ViT-H/14，300 epoch；MAE 1600 epoch 是 77.2%"),
        ("< 72 小时", "16 张 A100 训完 ViT-H/14，不到 1200 GPU 小时"),
        ("54.2 对 17.6", "1% 线性探测：multi-block 掩码对 MAE 式随机掩码（表 6）"),
        ("66.9 对 40.7", "预测表示对预测像素，只换预测目标（表 7）")]
bw = (W - 120 - 3 * 20) / 4
for i, (a, b) in enumerate(nums):
    x = 60 + i * (bw + 20)
    P.append(rect(x, 712, bw, 118, PANEL, LINE, 1.2, 12))
    P.append(text(x + 22, 762, a, 30, weight=800, fill=BLUE if i != 1 else INK))
    P.append(text(x + 22, 796, wrap(b, bw - 44, 14), 14, fill=MUTED))
P.append(footer(0))
render("00-cover", "".join(P))
