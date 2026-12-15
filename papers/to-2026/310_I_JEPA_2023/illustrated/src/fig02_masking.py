"""02 · multi-block 掩码：采样三步 + 四种策略对比（表 6）"""
import random
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../code"))
from i_jepa_minimal import sample_block  # noqa: E402
from lib import *

N = 16
P = []
P.append(header("multi-block 掩码：4 个中等目标块 + 1 个大上下文块",
                "目标要够大才有语义，上下文要够大、够分散才猜得出来；这是全文影响最大的设计（论文 §3、图 4、表 6）",
                2, "02 · 掩码策略"))

# ---------------- top: three steps on one sample ----------------
def _draw(seed):
    r = random.Random(seed)
    tg = [sample_block(r, (0.15, 0.2), (0.75, 1.5)) for _ in range(4)]
    return tg, sample_block(r, (0.85, 1.0), (1.0, 1.0))


# 选一个目标块彼此重叠较少、上下文不是整张图的样本，方便看清
best = max(range(200), key=lambda s: len(set().union(*_draw(s)[0])) - 3 * (len(_draw(s)[1]) == N * N))
targets, ctx_full = _draw(best)
ctx = set(ctx_full)
for t in targets:
    ctx -= t

cell = 13
gx0, gy0 = 80, 232
steps = [
    ("① 采 4 个目标块", "每块占全图 15%–20%，长宽比 0.75–1.5，可以互相重叠", set(), targets),
    ("② 采 1 个上下文块", "正方形，占全图 85%–100%，与目标独立采样", ctx_full, []),
    ("③ 去掉重叠部分", "上下文里与任何目标重叠的图块都删掉，防止抄答案", ctx, targets),
]
for i, (t, sub, c, tg) in enumerate(steps):
    x = gx0 + i * 340
    P.append(text(x, gy0 - 40, t, 17, weight=800, fill=INK))
    P.append(text(x, gy0 - 16, wrap(sub, 300, 13), 13, fill=MUTED, lh=1.3))
    P.append(patch_grid(x, gy0 + 22, N, cell, c, tg, show_ids=True))
    if i < 2:
        P.append(arrow(x + N * cell + 14, gy0 + 22 + N * cell / 2, x + 326, gy0 + 22 + N * cell / 2, INK, 1.8))
P.append(text(gx0, gy0 + N * cell + 54, f"示意：16×16 图块网格（ViT-H/14，224 像素），本次上下文剩 {len(ctx)} 个图块，占 {len(ctx) / N**2:.0%}",
              13, fill=MUTED))
P.append(legend(gx0, gy0 + N * cell + 80, [(BLUE_L, BLUE_L, "上下文图块（送进上下文编码器）"),
                                           (ORANGE, ORANGE, "目标块 1–4（在目标编码器输出上挖出）"),
                                           (GRAY_P, GRAY_P, "两者都不是")], 13))

# right: facts
fx = 1110
P.append(rect(fx, 180, W - 60 - fx, 300, PANEL, LINE, 1.2, 12))
P.append(text(fx + 22, 212, "实现上的三个细节", 17, weight=800))
s, y = bullets(fx + 22, 244, [
    "目标块是在**目标编码器的输出**上挖的：先编码整张图，再取块。每个目标表示都看过全图",
    "官方代码把同一批次的掩码截断到**批内最短**才能拼成张量：本文模拟单张图上下文约占 46%，每卡 128 张图时截断后约 26%，与表 6 的 0.25 吻合（示意）",
    "上下文编码器只处理上下文图块，所以只花约 1/4 的编码算力",
], W - 60 - fx - 44, 14, 1.5, 10)
P.append(s)

# ---------------- bottom: four strategies (Table 6) ----------------
by = 566
P.append(text(60, by, "四种掩码策略（表 6：ViT-B/16，300 epoch，1% ImageNet 线性探测）", 17, weight=800))
strategies = [
    ("multi-block（本文）", "4 个 15–20% 的块 · 上下文 0.25", 54.2, "multi"),
    ("rasterized", "1 个象限预测其余 3 个 · 上下文 0.25", 15.5, "raster"),
    ("block", "1 个 60% 的块 · 上下文是补集 0.4", 20.2, "block"),
    ("random", "随机 60% 图块 · 上下文是补集 0.4（MAE 式）", 17.6, "random"),
]
cw = (W - 120 - 3 * 20) / 4
c2 = 10
n2 = 12
for i, (name, sub, top1, kind) in enumerate(strategies):
    x = 60 + i * (cw + 20)
    hl = kind == "multi"
    P.append(rect(x, by + 18, cw, 250, BLUE_LL if hl else "#FFFFFF", BLUE if hl else LINE, 1.8 if hl else 1.2, 12))
    P.append(text(x + 18, by + 48, name, 16, weight=800, fill=BLUE if hl else INK))
    P.append(text(x + 18, by + 70, sub, 12.5, fill=MUTED))
    r = random.Random(5)
    if kind == "multi":
        tg = [sample_block(r, (0.15, 0.2), (0.75, 1.5), n2) for _ in range(4)]
        cx = set(range(n2 * n2))
        for t in tg:
            cx -= t
    elif kind == "raster":
        tg = [rect_set(n2, 0, 6, 6, 6), rect_set(n2, 6, 0, 6, 6), rect_set(n2, 6, 6, 6, 6)]
        cx = rect_set(n2, 0, 0, 6, 6)
    elif kind == "block":
        tg = [rect_set(n2, 1, 2, 9, 8)]
        cx = set(range(n2 * n2)) - tg[0]
    else:
        tg = [set(r.sample(range(n2 * n2), int(0.6 * n2 * n2)))]
        cx = set(range(n2 * n2)) - tg[0]
    P.append(patch_grid(x + 18, by + 88, n2, c2, cx, tg))
    # bar
    bx = x + 160
    bw = cw - 180
    P.append(text(bx, by + 110, "Top-1", 13, fill=MUTED))
    P.append(rect(bx, by + 122, bw, 22, PANEL2, "none", 0, 4))
    P.append(hbar(bx, by + 122, bw, 22, top1 / 60, BLUE if hl else FAINT))
    P.append(text(bx, by + 180, f"{top1}", 34, weight=800, fill=BLUE if hl else INK))
    P.append(text(bx, by + 204, "%", 13, fill=MUTED))
notes = ["上下文大且分散，目标是物体部件大小", "上下文和 multi-block 一样多，但只看到一角",
         "目标太大，一个块占了大半张图", "零散小块，看邻居就能猜，学不到语义"]
for i, s in enumerate(notes):
    x = 60 + i * (cw + 20)
    P.append(text(x + 18, by + 244, wrap(s, cw - 36, 13), 13, fill=BLUE if i == 0 else MUTED, weight=600 if i == 0 else 400))
P.append(footer(2))
render("02-multi-block-masking", "".join(P))
