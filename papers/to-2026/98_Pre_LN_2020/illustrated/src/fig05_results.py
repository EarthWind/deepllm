"""05 · 去掉 warm-up 的 Pre-LN（§4、图 4–5）。所有数字取自原文；BERT 步数按上下文更正了原文笔误。"""
from lib import *

P = []
P.append(header("去掉 warm-up 后，Pre-LN 效果持平、收敛更快、能用更大的学习率",
                "灰 = Post-LN + warm-up（基线）；蓝 = Pre-LN 无 warm-up；橙 = 关键差距。优化器均为 Adam（β = 0.9, 0.98）",
                5, "实验三 · §4"))


def track(x, y, w, total, segs, unit, ticks):
    """Horizontal progress bars: segs = [(label, value, color, note)]."""
    out = []
    for i, (lab, v, col, note) in enumerate(segs):
        yy = y + i * 54
        out.append(text(x, yy + 22, lab, 14.5, weight=700, fill=col))
        bx = x + 150
        out.append(rect(bx, yy + 4, w, 26, PANEL2, "none", 0, 6))
        out.append(rect(bx, yy + 4, w * v / total, 26, col, "none", 0, 6))
        out.append(text(bx + w * v / total + 10, yy + 23, note, 14, weight=700, fill=col))
    for t in ticks:
        tx = x + 150 + w * t / total
        out.append(text(tx, y + len(segs) * 54 + 8, f"{t}{unit}", 12, fill=MUTED, anchor="middle"))
    return "".join(out)


# ---------------- panel 1: IWSLT ----------------
px, pw = 60, 720
P.append(rect(px, 176, pw, 300, "#FFFFFF", LINE, 1.3, 12))
P.append(text(px + 22, 210, "IWSLT14 De-En（图 4a、4b）", 17, weight=700))
P.append(text(px + 22, 236, "Pre-LN：lr 5e-4，无 warm-up，第 8 个 epoch × 0.1；Post-LN：warm-up 4000 步", 13.5, fill=MUTED))
P.append(text(px + 22, 272, "达到相同验证 loss / BLEU 所需的 epoch", 14.5, weight=600))
P.append(track(px + 22, 286, 440, 18, [("Post-LN", 15, MUTED, "第 15 个"), ("Pre-LN", 9, BLUE, "第 9 个")], "",
               [0, 3, 6, 9, 12, 15, 18]))
P.append(text(px + 22, 444, "最终两者持平：BLEU 约 34，验证 loss 约 4", 14.5, weight=700, fill=INK))

# ---------------- panel 2: WMT + RAdam ----------------
P.append(rect(px, 494, pw, 346, "#FFFFFF", LINE, 1.3, 12))
P.append(text(px + 22, 528, "WMT14 En-De（Transformer base，图 4c、4d）", 17, weight=700))
P.append(text(px + 22, 558, ["16 张 P40，每卡 8192 token；两组 lr：7e-4 / 1.5e-3", "Pre-LN 第 6 个 epoch 衰减后接 inverse sqrt；同样更快收敛、效果相当"],
              14, lh=1.6))
P.append(rect(px + 22, 624, pw - 44, 196, ORANGE_LL, ORANGE, 1.3, 10))
P.append(text(px + 42, 656, "对照 RAdam（IWSLT，线性衰减）", 16, weight=700, fill=ORANGE))
P.append(text(px + 42, 690, ["RAdam 能让 **Post-LN** 不用 warm-up 也训练得很好；",
                             "但对 **Pre-LN** 来说，RAdam 与 Adam 几乎没有区别。",
                             "→ 改 LN 的位置，影响大于换优化器（原文：“dominates”）"], 15, lh=1.65))

# ---------------- panel 3: BERT ----------------
qx, qw = 810, 730
P.append(rect(qx, 176, qw, 664, "#FFFFFF", LINE, 1.3, 12))
P.append(text(qx + 22, 210, "BERT-base 预训练（图 5）", 17, weight=700))
P.append(text(qx + 22, 236, "Wiki + 自行爬取的 BookCorpus，约 34 亿词；32 张 P40", 13.5, fill=MUTED))

cfg = [("Post-LN", "warm-up 1 万步", "lr_{max} = 1e-4", MUTED), ("Pre-LN", "无 warm-up", "从 3e-4 线性衰减", BLUE)]
for i, (k, a, b, col) in enumerate(cfg):
    x = qx + 22 + i * 344
    P.append(rect(x, 256, 330, 84, PANEL if i == 0 else BLUE_LL, LINE if i == 0 else BLUE, 1.2, 10))
    P.append(text(x + 18, 288, k, 16, weight=700, fill=col if i else INK))
    P.append(text(x + 18, 318, f"{a} · {b}", 14.5))

P.append(text(qx + 22, 380, "验证 loss 达到 1.69 所需步数（千步）", 14.5, weight=600))
P.append(track(qx + 22, 394, 430, 800, [("Post-LN", 700, MUTED, "约 700k"), ("Pre-LN", 500, BLUE, "约 500k")], "k",
               [0, 200, 400, 600, 800]))
P.append(rect(qx + 22, 530, qw - 44, 64, ORANGE_LL, ORANGE, 1.3, 10))
P.append(text(qx + 42, 568, "提速约 40%；差距 20 万步，远大于 warm-up 本身的 1 万步", 16, weight=700, fill=ORANGE))
P.append(text(qx + 22, 630, ["→ Pre-LN 的好处不只是省掉热身，而是**能承受更大的学习率**（3e-4 对 1e-4）",
                             "→ 作者给 Post-LN BERT 试过 3e-4，**优化发散**",
                             "→ 下游 MRPC、RTE（各 6 个种子，95% 置信区间）上 Pre-LN 也收敛更快"], 14.5, lh=1.75))
P.append(rect(qx + 22, 748, qw - 44, 74, PANEL2, "none", 0, 8))
P.append(text(qx + 40, 778, ["原文笔误：§4.2 写成“Post-LN 500k、Pre-LN 700k”，与同段“Pre-LN 更快、",
                             "提速 40%”矛盾；本图按上下文与图 5a 更正。"], 13.5, fill=MUTED, lh=1.5))

P.append(footer(5))
render("05-results", "".join(P))
