"""02 · 静态掩码 vs 动态掩码（§4.1，Table 1）"""
from lib import *

P = []
P.append(header("静态掩码 vs 动态掩码：同一句话，每次喂进去都换一种遮法",
                "BERT 在预处理时把掩码定死；RoBERTa 在每次把序列送进模型时重新随机生成（§4.1）",
                2, "§4.1 掩码时机"))

y0 = 176
# ---------------- left: epoch strips ----------------
lw = 940
P.append(rect(60, y0, lw, 350, "#FFFFFF", LINE, 1.4, 14))
P.append(text(84, y0 + 36, "同一条训练序列在 40 个 epoch 里看到的掩码", 18, weight=700))
P.append(text(84, y0 + 60, "每个格子 = 一个 epoch，格子里的数字 = 用的是哪一份掩码（顺序为示意）", 13, fill=MUTED))

cell, gx = 18, 236
for k in range(40):
    if k % 5 == 0:
        P.append(text(gx + k * cell + cell / 2, y0 + 96, str(k + 1), 10.5, fill=FAINT, anchor="middle"))

# static
sy = y0 + 110
P.append(text(84, sy + 26, "BERT：静态", 16, weight=700, fill=MUTED))
P.append(text(84, sy + 48, "数据复制 10 份", 12, fill=MUTED))
P.append(text(84, sy + 66, "每份一种掩码", 12, fill=MUTED))
shades = [mix("#F3F4F6", "#6B7280", t / 9) for t in range(10)]
for k in range(40):
    m = k % 10
    P.append(rect(gx + k * cell, sy + 8, cell - 2, 60, shades[m], "none", 0, 3))
    P.append(ctext(gx + k * cell + cell / 2 - 1, sy + 38, str(m + 1), 9.5, fill="#FFFFFF" if m > 4 else INK))
P.append(text(gx, sy + 92, "10 种掩码轮流出现：每种掩码被同一序列看到 4 次", 13.5, fill=INK, weight=600))

# dynamic
dy = sy + 120
P.append(text(84, dy + 26, "RoBERTa：动态", 16, weight=700, fill=ORANGE))
P.append(text(84, dy + 48, "不复制数据", 12, fill=MUTED))
P.append(text(84, dy + 66, "喂入时现场遮", 12, fill=MUTED))
import random
rng = random.Random(7)
for k in range(40):
    t = rng.random()
    P.append(rect(gx + k * cell, dy + 8, cell - 2, 60, mix(ORANGE_LL, ORANGE, 0.15 + 0.6 * t), "none", 0, 3))
P.append(text(gx, dy + 92, "每个 epoch 都是一种新掩码；训得越久、数据越多，这一点越重要", 13.5, fill=ORANGE, weight=600))

# ---------------- example sentence ----------------
ey = y0 + 370
P.append(rect(60, ey, lw, 304, PANEL, LINE, 1.2, 14))
P.append(text(84, ey + 34, "举例：同一句话在动态掩码下的三次读取（示意，非论文数据）", 16, weight=700))
toks = ["the", "cat", "sat", "on", "the", "warm", "mat", "today"]
reads = [(1, [1, 5]), (2, [3, 6]), (3, [0, 7])]
for r, (ep, masked) in enumerate(reads):
    y = ey + 62 + r * 66
    P.append(text(84, y + 30, f"第 {ep} 次", 14, weight=700, fill=ORANGE))
    x = 170
    for j, t in enumerate(toks):
        w = 88
        m = j in masked
        P.append(rect(x, y + 6, w - 8, 38, ORANGE_L if m else "#FFFFFF", ORANGE if m else LINE, 1.3, 7))
        P.append(ctext(x + (w - 8) / 2, y + 25, "[MASK]" if m else t, 14, fill=ORANGE if m else INK,
                       weight=700 if m else 400, family=MONO if m else FONT))
        x += w
P.append(text(84, ey + 284, "选哪些位置、怎样替换（15%，其中 80% [MASK]、10% 随机词、10% 不变）都与 BERT 相同，只有“何时决定”变了。", 13, fill=MUTED))

# ---------------- right: Table 1 ----------------
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(rect(rx, y0, rw, 674, BLUE_LL, BLUE, 1.5, 14))
P.append(text(rx + 22, y0 + 36, "结果（Table 1）", 18, weight=700, fill=BLUE))
P.append(text(rx + 22, y0 + 60, "BERT_{BASE}，开发集，5 个种子的中位数", 13, fill=MUTED))
hdr = ["", "SQuAD 2.0", "MNLI-m", "SST-2"]
cols = [rx + 22, rx + 230, rx + 340, rx + 450]
for c, h in zip(cols, hdr):
    P.append(text(c, y0 + 102, h, 13.5, weight=700))
rows = [("原论文 BERT", [76.3, 84.3, 92.8], MUTED), ("复现 · 静态", [78.3, 84.3, 92.5], INK),
        ("复现 · 动态", [78.7, 84.0, 92.9], ORANGE)]
for i, (nm, vals, col) in enumerate(rows):
    y = y0 + 124 + i * 56
    P.append(rect(rx + 12, y, rw - 24, 46, "#FFFFFF" if i < 2 else ORANGE_LL, "none", 0, 8))
    P.append(text(cols[0], y + 29, nm, 14.5, weight=700, fill=col))
    for c, v in zip(cols[1:], vals):
        P.append(text(c, y + 29, f"{v}", 16, weight=700, fill=col))
P.append(text(rx + 22, y0 + 324, "原论文数字取自 XLNet 论文报告的 BERT 结果；SQuAD 为 F1。", 12, fill=MUTED))

P.append(line(rx + 22, y0 + 350, rx + rw - 22, y0 + 350, BLUE_L, 2))
P.append(text(rx + 22, y0 + 384, "怎么读", 16, weight=700))
P.append(text(rx + 22, y0 + 416, ["① 静态复现 ≈ 原版 BERT：复现本身可信。",
                                   "② 动态 vs 静态：持平或略好，",
                                   "    SQuAD +0.4、SST-2 +0.4、MNLI −0.3。",
                                   "③ 收益不大，但不用把数据复制 10 份，",
                                   "    训练再久也不会反复看到同一种遮法。",
                                   "",
                                   "→ 之后所有实验都用动态掩码。"], 14, lh=1.62))

# ---------------- bottom ----------------
P.append(footer(2))
render("02-dynamic-masking", "".join(P))
