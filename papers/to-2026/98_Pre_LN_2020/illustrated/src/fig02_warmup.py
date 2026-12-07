"""02 · warm-up 对 Post-LN 有多重要（§3.2、图 2）。柱高为原文给出的 BLEU 数值；"≈34" 为原文 "around 34"。"""
from lib import *

P = []
P.append(header("Post-LN 离不开 warm-up，而且对 warm-up 步数很敏感",
                "IWSLT14 德译英，6-6 层 Post-LN；柱 = 原文报告的 BLEU。灰 = 无/短 warm-up；橙 = 关键对比",
                2, "实验一 · §3.2"))

# ---------------- left: bar chart ----------------
ax, ay, aw, ah = 130, 210, 760, 470
P.append(text(60, 190, "Adam（β = 0.9, 0.98），warm-up 之后统一 inverse sqrt 衰减", 16, weight=700))
P.append(line(ax, ay + ah, ax + aw, ay + ah, INK, 1.4))
P.append(line(ax, ay, ax, ay + ah, INK, 1.4))
for v in (0, 10, 20, 30, 40):
    yy = ay + ah * (1 - v / 40)
    P.append(line(ax - 5, yy, ax + aw, yy, LINE if v else INK, 1))
    P.append(text(ax - 12, yy + 5, str(v), 13, fill=MUTED, anchor="end"))
P.append(text(ax - 52, ay + ah / 2, "BLEU", 14, fill=MUTED, anchor="middle", rotate=-90))

bars = [
    ("无 warm-up", "两种 lr 中最好", 8.45, "8.45", FAINT),
    ("T = 500", "lr_{max} = 1e-3", 2.77, "2.77", FAINT),
    ("T = 500", "lr_{max} = 5e-4", 31.16, "31.16", MUTED),
    ("T = 4000", "lr_{max} = 5e-4 / 1e-3", 34, "≈ 34", BLUE),
]
bw, gap = 120, 64
x = ax + 50
for lab, sub, v, vs, col in bars:
    hh = ah * v / 40
    P.append(rect(x, ay + ah - hh, bw, hh, col, "none", 0, 4))
    P.append(text(x + bw / 2, ay + ah - hh - 12, vs, 20, weight=800, fill=col if col != FAINT else MUTED,
                  anchor="middle"))
    P.append(text(x + bw / 2, ay + ah + 28, lab, 15.5, weight=700, anchor="middle"))
    P.append(text(x + bw / 2, ay + ah + 52, sub, 13, fill=MUTED, anchor="middle"))
    x += bw + gap

# annotation: same lr, different warm-up
P.append(rect(ax + 20, ay + 40, 400, 62, ORANGE_LL, ORANGE, 1.4, 10))
P.append(text(ax + 220, ay + 66, "同样 lr_{max} = 1e-3：warm-up 500 步 → 2.77，", 15, weight=700,
              fill=ORANGE, anchor="middle"))
P.append(text(ax + 220, ay + 90, "4000 步 → 约 34", 15, weight=700, fill=ORANGE, anchor="middle"))

P.append(rect(60, 778, 830, 62, PANEL, "none", 0, 10))
P.append(text(80, 805, ["设定：IWSLT14 De-En（约 15.3 万句对）· 嵌入 512 / FFN 1024 / 4 头 · 10K BPE ·",
                        "batch 4096 token · label smoothing 0.1 · dropout 0.1（附录 A.1）"], 13.5, fill=MUTED, lh=1.5))

# ---------------- right: SGD + conclusions ----------------
rx, rw = 950, 590
P.append(rect(rx, 180, rw, 160, "#FFFFFF", LINE, 1.3, 12))
P.append(text(rx + 22, 214, "SGD 也一样（图 2b）", 17, weight=700))
P.append(text(rx + 22, 248, ["lr_{max} = 5e-3 或 1e-3，无 warm-up：", "15 个 epoch 后 BLEU **只略高于 0**",
                             "加 4000 步 warm-up 后能正常训练（整体仍不如 Adam）"], 15, lh=1.6))

P.append(rect(rx, 364, rw, 290, ORANGE_LL, ORANGE, 1.4, 12))
P.append(text(rx + 22, 400, "三个结论", 17, weight=700, fill=ORANGE))
concl = [("必需", "两种优化器不做 warm-up 都训练失败"),
         ("敏感", "T_{warmup} 成了要调的关键超参数，大模型调参很贵"),
         ("不只为 Adam", "RAdam 认为 warm-up 是在修正 Adam 早期方差；"),
         ("", "但 SGD 没有自适应学习率，也需要 warm-up")]
yy = 446
for i, (k, v) in enumerate(concl):
    if k:
        P.append(step_badge(rx + 36, yy - 6, [1, 2, 3][min(i, 2)], ORANGE, 13))
        P.append(text(rx + 60, yy, k, 15.5, weight=700))
    P.append(text(rx + 190, yy, v, 14.5))
    yy += 50 if i != 2 else 32

P.append(rect(rx, 698, rw, 142, BLUE_LL, BLUE, 1.2, 12))
P.append(text(rx + 22, 730, "warm-up 的代价", 16, weight=700, fill=BLUE))
P.append(text(rx + 22, 762, ["学习率从接近 0 线性升到 lr_{max}（式 1）：",
                             "lr(t) = t / T_{warmup} · lr_{max}，t ≤ T_{warmup}",
                             "前几千步几乎不前进，还多了一个敏感的超参数"], 14.5, lh=1.55))

P.append(footer(2))
render("02-warmup-experiment", "".join(P))
