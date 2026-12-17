"""00 · 封面：一句话 + 一个 query 的三分支注意力缩略 + 关键数字"""
import random
from lib import *

P = []
P.append(text(60, 92, "论文方法图解 · 共 8 张", 17, fill=MUTED, weight=700))
P.append(text(60, 150, "NSA", 46, weight=800))
P.append(text(60, 200, "Native Sparse Attention: Hardware-Aligned", 25, weight=700))
P.append(text(60, 234, "and Natively Trainable Sparse Attention", 25, weight=700))
P.append(text(60, 274, "原生稀疏注意力：从预训练开始就稀疏，并且按 GPU 的读写方式设计", 19, weight=600))
P.append(text(60, 302, "Yuan, Gao, Dai 等 · DeepSeek-AI、北京大学、华盛顿大学 · arXiv 2502.11089（2025-02-16）· ACL 2025 最佳论文",
              13, fill=MUTED))

P.append(rect(60, 322, 680, 214, PANEL, LINE, 1.2, 12))
P.append(text(84, 356, "一句话", 15, weight=700))
P.append(text(84, 390, ["每个 query 不再看全部历史，而是三路并行：**压缩**（每 32 个",
                        "token 压成一个，看全局概要）、**选择**（按压缩分数挑 16 个",
                        "64-token 块看原文）、**滑窗**（最近 512 个），再用门控相加。",
                        "kernel 让同一 GQA 组的 16 个头共享读取的块；64k 时训练前向",
                        "**9.0×**、反向 **6.0×**，效果不低于全注意力。"], 16.5, lh=1.6))

P.append(text(60, 568, "目录", 15, weight=700, fill=MUTED))
toc = ["01 方法总览：三个分支", "02 压缩与选择",
       "03 为什么要“原生”稀疏", "04 硬件对齐的 kernel",
       "05 通用能力与推理", "06 长上下文",
       "07 效率、脉络与局限"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 350, 596 + row * 26, t, 14.5))

# ---------------- right: one query, three branches ----------------
rx, ry, rw, rh = 790, 60, 750, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "一个 query 在长序列上看什么（示意，每格 = 64 个 token）", 18, weight=700))
P.append(legend(rx + 24, ry + 68, [(ORANGE, ORANGE, "压缩"), (BLUE, BLUE, "选择"), (GREEN, GREEN, "滑窗")], 13.5, 22))
nb, c = 40, 14
sx = rx + 110
rng = random.Random(3)
score = [rng.random() ** 3 for _ in range(nb)]
for j in (11, 12, 27):
    score[j] = 0.9 + 0.1 * rng.random()
sel = sorted(range(1, nb - 2), key=lambda j: -score[j])[:5] + [0, nb - 2, nb - 1]
rows = [("全部历史", lambda j: ("#E5E7EB", None)),
        ("压缩", lambda j: (mix("#FFFFFF", ORANGE, 0.2 + 0.8 * score[j]), None)),
        ("选择", lambda j: (BLUE if j in sel else PANEL2, None)),
        ("滑窗", lambda j: (GREEN if j >= nb - 8 else PANEL2, None))]
for r, (nm, f) in enumerate(rows):
    y = ry + 120 + r * 70
    P.append(text(sx - 14, y + 11, nm, 14, weight=700, anchor="end",
                  fill=[MUTED, ORANGE, BLUE, GREEN][r]))
    for j in range(nb):
        P.append(rect(sx + j * c, y, c - 2, 14, f(j)[0], "none", 0, 2))
    if r == 1:
        P.append(text(sx, y + 36, "每 32 个 token（步长 16）压成 1 个：看得全，但细节模糊", 12.5, fill=MUTED))
    if r == 2:
        P.append(text(sx, y + 36, "按压缩分数挑 top-n 块（含开头 1 块和最近 2 块），读原始 token", 12.5, fill=MUTED))
    if r == 3:
        P.append(text(sx, y + 36, "最近 512 个 token 单独一路，防止局部模式抢走另外两路的学习", 12.5, fill=MUTED))
qx = sx + nb * c + 14
P.append(circle(qx + 10, ry + 127, 9, INK, INK, 1))
P.append(text(qx + 26, ry + 132, "q_{t}", 15, weight=700))

gy = ry + 420
P.append(box(rx + 60, gy, 190, 52, "压缩注意力 × g_{cmp}", 14, "#FFFFFF", ORANGE, 1.6, 10, INK, 700))
P.append(box(rx + 280, gy, 190, 52, "选择注意力 × g_{slc}", 14, "#FFFFFF", BLUE, 1.6, 10, INK, 700))
P.append(box(rx + 500, gy, 190, 52, "滑窗注意力 × g_{win}", 14, "#FFFFFF", GREEN, 1.6, 10, INK, 700))
P.append(plus_node(rx + rw / 2, gy + 92))
for x0, col in ((rx + 155, ORANGE), (rx + 375, BLUE), (rx + 595, GREEN)):
    P.append(arrow(x0, gy + 54, rx + rw / 2 + (x0 - rx - 375) * 0.06, gy + 78, col, 1.6))
P.append(text(rx + rw / 2 + 24, gy + 97, "输出 o_{t}；门控 g ∈ (0, 1) 由 MLP + sigmoid 给出", 13.5, fill=MUTED))

P.append(rect(rx + 24, ry + 540, rw - 48, 58, BLUE_LL, BLUE_L, 1, 8))
P.append(ctext(rx + rw / 2, ry + 569, "64k 时每个 query 约读 5.6k 个 token（8.6%），而且训练时就是这样稀疏地学", 16, fill=INK, weight=600))

# ---------------- bottom numbers ----------------
nums = [("9.0× / 6.0×", "64k 训练 kernel 前向 / 反向，对比 FlashAttention-2（图 6）"),
        ("11.6×", "64k 解码按读取量估计的加速（表 4，非实测延迟）"),
        ("0.469 对 0.437", "LongBench 平均：NSA 对全注意力（表 2）"),
        ("0.121 对 0.046", "AIME 24，8k 生成上限：蒸馏后的 NSA-R 对全注意力-R（表 3）")]
bw = (W - 120 - 3 * 20) / 4
for i, (a, b) in enumerate(nums):
    x = 60 + i * (bw + 20)
    P.append(rect(x, 712, bw, 118, PANEL, LINE, 1.2, 12))
    P.append(text(x + 22, 762, a, 30, weight=800, fill=BLUE))
    P.append(text(x + 22, 796, wrap(b, bw - 44, 14), 14, fill=MUTED))
P.append(footer(0))
render("00-cover", "".join(P))
