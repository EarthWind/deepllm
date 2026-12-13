"""03 · 分层稀疏 indexer（图 5，§2.3.2）：Full 层扫全长并按块挑候选池，Reindex 层只在池内打分"""
import random
from lib import *

P = []
P.append(header("分层稀疏 indexer：解码器只有第一个 indexer 扫全长，其余 4 个只在 16,384 个候选里挑",
                "按论文图 5 重画。方块 = 一个位置；蓝框 = 被选中的块（块分 = 块内最大 index 分）；绿 = 各层最终选中的 Top-K。格子数与分值为示意",
                3, "核心机制 A · §2.3.2 · §4.2.1 · 图 5"))

rng = random.Random(7)
NB, BS = 10, 8  # 10 blocks x 8 positions (示意)
N = NB * BS
base = [rng.random() for _ in range(N)]
for i in (13, 14, 30, 52, 53, 69):
    base[i] += 1.3
full = [b + rng.gauss(0, 0.15) for b in base]
bscore = [max(full[b * BS:(b + 1) * BS]) for b in range(NB)]
bscore[NB - 1] = 99  # newest block pinned
KEEP = 5
keep = sorted(sorted(range(NB), key=lambda b: -bscore[b])[:KEEP])
TOPK = 4
full_top = sorted(sorted(range(N), key=lambda i: -full[i])[:TOPK])

cell, gap = 11, 1.5
x0 = 82


def row(y, scores, picks, pool=None, label="", sub="", show_blocks=False, grey_outside=False):
    out = [text(x0, y - 64, label, 15, weight=800), text(x0 + estimate_width(label, 15) + 12, y - 64, sub, 12.5, fill=MUTED)]
    hmax = 46
    for i, s in enumerate(scores):
        bx = x0 + i * cell + (i // BS) * 6
        inside = pool is None or (i // BS) in pool
        if grey_outside and not inside:
            out.append(rect(bx, y + 4, cell - gap, cell - gap, "#F1F5F9", "#E2E8F0", 0.8, 2))
            continue
        h = max(2, hmax * min(s, 2.4) / 2.4)
        col = G = "#16A34A"
        out.append(rect(bx, y - h - 2, cell - gap, h, "#BFDBFE" if i not in picks else "#86EFAC", "none", 0, 1))
        out.append(rect(bx, y + 4, cell - gap, cell - gap, "#DCFCE7" if i in picks else "#FFFFFF",
                        G if i in picks else LINE, 1.0, 2))
    if show_blocks:
        for b in pool:
            bx = x0 + b * BS * cell + b * 6 - 3
            out.append(rect(bx, y - 52, BS * cell + 4, 52 + cell + 8, "none", BLUE, 2.0, 4))
    return "".join(out)


# ---------------- left: visual ----------------
P.append(rect(60, 172, 1010, 560, "#FFFFFF", LINE, 1.2, 12))
y1 = 296
P.append(row(y1, full, full_top, pool=keep, label="① 解码器 Full 层（层 20）", sub="对全部可见位置打分，选出自己的 Top-K；同时按块取最大分，挑分最高的块",
             show_blocks=True))
P.append(tag(x0 + (NB - 1) * BS * cell + (NB - 1) * 6 - 20, y1 + 24, "最新块强制入选", BLUE_LL, BLUE, 11.5, 7, 22))
# pool arrow
py = 368
P.append(rect(x0, py, 930, 40, BLUE_LL, BLUE, 1.3, 8))
P.append(text(x0 + 16, py + 26, "共享候选池 = 被选块覆盖的所有位置。真实配置：最多 2,048 块 × 每块 8 个位置 = 16,384 个候选（Top-K = 512）", 13.5, weight=700, fill=BLUE))


for k, (seed, lab) in enumerate([(11, "② Reindex 层（层 24）"), (12, "③ Reindex 层（层 28）")]):
    r = random.Random(seed)
    own = [b + r.gauss(0, 0.5) for b in base]
    cand = [i for i in range(N) if i // BS in keep]
    picks = sorted(sorted(cand, key=lambda i: -own[i])[:TOPK])
    yy = 512 + k * 128
    P.append(row(yy, own, picks, pool=keep, label=lab, sub="借同一份主 KV 与 indexer K，只给池内位置打分，挑自己的 Top-K",
                 grey_outside=True))
    P.append(arrow(x0 + 465, py + 40, x0 + 465, yy - 82, BLUE, 1.4) if k == 0 else "")
P.append(text(x0, 700, "灰格 = 池外位置，深层 indexer 根本不看；两层的绿色选择彼此不同，也和 Full 层不同（示意）", 12.5, fill=MUTED))

# ---------------- right: why ----------------
rx, rw = 1090, 450
P.append(rect(rx, 172, rw, 250, BLUE_LL, BLUE, 1.4, 12))
P.append(text(rx + 22, 204, "每个 query 要打多少分（1M 上下文）", 15.5, weight=800, fill=BLUE))
P.append(text(rx + 22, 232, "解码器压缩率 m = 1：1M token 就有 1M 个主 KV 位置", 12.5, fill=MUTED))
items = [("Full（层 20）", "1,048,576", INK), ("每个 Reindex 层", "16,384", BLUE), ("Reuse 层", "0", BLUE)]
for j, (k, v, c) in enumerate(items):
    y = 272 + j * 40
    P.append(text(rx + 22, y, k, 14, weight=700))
    P.append(text(rx + rw - 22, y, v, 22, weight=800, fill=c, anchor="end"))
P.append(text(rx + 22, 392, ["池子大小固定 → 深层 indexer 的成本与上下文长度无关；", "1M 时少 64 倍（自己算）"], 12.5, fill=BLUE))

P.append(rect(rx, 438, rw, 294, PANEL, LINE, 1.2, 12))
P.append(text(rx + 22, 470, "要点（§2.3.2）", 15.5, weight=800))
pts = ["只用在 CED 的解码器；编码器的 3 个 Full 层仍各自扫全长",
       "不增加任何状态：候选来自浅层 indexer 已算好的分数",
       "块分取块内最大分；最新的块只写了一部分，强制入选，",
       "  否则会被更早的满块挤掉（官方 select_candidate_blocks）",
       "候选池决定“去哪找”，最终 Top-K 决定“读哪些主 KV”",
       "在后训练阶段引入，训练与推理用同一套候选限制",
       "  （train-aware），深层 indexer 就在这个搜索域里被优化",
       "思路来自先在块级打分剪枝的 HISA（Xu et al., 2026b）"]
for j, s_ in enumerate(pts):
    P.append(text(rx + 22, 504 + j * 27, s_, 12.5, fill=MUTED if s_.startswith("  ") else INK))

# ---------------- bottom strip ----------------
by = 752
P.append(rect(60, by, 1480, 96, "#FFFFFF", LINE, 1.2, 12))
P.append(text(82, by + 32, "跨层复用 + 分层 indexer 合起来，每个 decode token 的 indexer 工作量（自己算，按“打分位置 × indexer 头数”粗估）", 14.5, weight=800))
P.append(segs(82, by + 66, [("V4-Flash：21 个 CSA 层 × (1M / 4) × 64 头 ≈ ", INK, 400), ("352M", MUTED, 800), ("    |    ", FAINT, 400),
                             ("V4.1-Flash：编码器 3 × (1M / 2) × 32 + 解码器 (1M + 4 × 16,384) × 32 ≈ ", INK, 400),
                             ("86M", BLUE, 800), ("   约少 4 倍", BLUE, 700)], 13.5))

P.append(footer(3))
render("03-hierarchical-indexer", "".join(P))
