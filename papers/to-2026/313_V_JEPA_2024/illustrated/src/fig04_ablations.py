"""04 · 消融：预测特征 vs 预测像素（表 1）、预训练数据（表 2）、掩码细节（附录 E.4，图 8、图 9）"""
from lib import *

P = []
P.append(header("消融：特征比像素好，数据越杂越稳，掩码要多块、高覆盖",
                "表 1、表 2：VideoMix2M 等数据上训练 90K 步、批大小 3072，冻结 + attentive probe，单视角 Top-1；附录 E.4：ViT-B/16 在 K400 上的 26 组掩码实验",
                4, "04 · 消融实验"))
TOP = 176

# ---------------- table 1 ----------------
P.append(hbars(60, TOP, 640, 420, "预测特征，还是预测像素？（表 1）",
               "两个 ViT-L/16，只换预测目标；像素版用 MAE 式归一化像素 MSE，两者都扫过 lr 和 wd",
               [("K400（冻结）", [("像素", 68.6, False), ("特征", 73.7, True)]),
                ("SSv2（冻结）", [("像素", 66.0, False), ("特征", 66.2, True)]),
                ("IN1K（冻结）", [("像素", 73.3, False), ("特征", 74.8, True)]),
                ("K400 全量微调", [("像素", 85.4, False), ("特征", 85.6, True)])],
               60, 88, lw=120, rowh=24))
P.append(text(80, TOP + 390, wrap("特征预测处处更好，但只有 K400 冻结差距明显（+5.1）；SSv2 和微调只差 0.2。I-JEPA 里同一消融是 66.9 对 40.7，视频上差距小得多。", 500, 13), 13, fill=INK))

# ---------------- table 2 ----------------
RX = 720
RW = W - 60 - RX
P.append(rect(RX, TOP, RW, 420, "#FFFFFF", LINE, 1.2, 12))
P.append(text(RX + 20, TOP + 32, "预训练数据（表 2）", 17, weight=800))
P.append(text(RX + 20, TOP + 54, "固定 90K 步，只换数据；加粗 = 同一架构内该列最高", 12.5, fill=MUTED))
cols = ["样本数", "K400", "SSv2", "IN1K", "平均"]
rows = [("ViT-L/16", "K710", ["700K", 75.8, 63.2, 73.7, 70.9]),
        ("", "K710+SSv2", ["900K", 72.9, 67.4, 72.8, 71.0]),
        ("", "K710+HT", ["1900K", 74.5, 64.2, 74.8, 71.1]),
        ("", "VideoMix2M", ["2000K", 73.7, 66.2, 74.8, 71.5]),
        ("ViT-H/16", "K710+SSv2", ["900K", 75.7, 66.8, 73.7, 72.0]),
        ("", "VideoMix2M", ["2000K", 74.0, 68.5, 75.9, 72.8])]
best = {0: [None, 75.8, 67.4, 74.8, 71.5], 1: [None, 75.7, 68.5, 75.9, 72.8]}
c0 = RX + 260
cw = (RW - 280) / 5
for j, c in enumerate(cols):
    P.append(ctext(c0 + j * cw + cw / 2, TOP + 88, c, 13.5, fill=MUTED, weight=700))
for i, (arch, data, vals) in enumerate(rows):
    yy = TOP + 104 + i * 34 + (14 if i >= 4 else 0)
    grp = 0 if i < 4 else 1
    if data == "VideoMix2M":
        P.append(rect(RX + 14, yy, RW - 28, 30, BLUE_LL, "none", 0, 4))
    if arch:
        P.append(text(RX + 24, yy + 20, arch, 14, weight=700))
    P.append(text(RX + 120, yy + 20, data, 14, fill=BLUE if data == "VideoMix2M" else INK))
    for j, v in enumerate(vals):
        b = best[grp][j] == v
        P.append(ctext(c0 + j * cw + cw / 2, yy + 15, str(v), 14.5, weight=800 if b else 400, fill=MUTED if j == 0 else INK))
P.append(line(RX + 14, TOP + 241, RX + RW - 14, TOP + 241, LINE, 1))
P.append(text(RX + 20, TOP + 356, wrap("平均分随数据量单调上升，VideoMix2M 平均最好；但每个单项的冠军都来自“和它最像”的数据：SSv2 最好的是带 SSv2 的组合，ViT-L 的 K400 最好的是只用 K710。", RW - 40, 13.5),
              13.5, fill=INK))

# ---------------- appendix E.4 ----------------
by = TOP + 436
P.append(text(60, by + 22, "掩码细节（附录 E.4，图 8、图 9；ViT-B/16 在 K400 上预训练，线性探测。论文只给了曲线，这里只写结论）", 15.5, weight=800))
cards = [
    ("每个片段 2 种掩码 > 1 种（图 8a）", "short-range + long-range 一起用最好；作者推测两者是互补的任务",
     [sample_spatial_mask(11, 8, 0.15), sample_spatial_mask(5, 2, 0.7)]),
    ("多个小块 > 一个大块（图 8b）", "有效掩码率固定 90% 时，块多一些、小一些更好（图 9：8×32²、4×80²、2×160²）",
     [sample_spatial_mask(3, 8, 0.05), sample_spatial_mask(4, 4, 0.25), sample_spatial_mask(8, 1, 0.9)]),
    ("覆盖率要高（图 8c）", "空间或时间覆盖低，预测任务太简单；默认遮掉一帧约 90%，并贯穿全部帧",
     [sample_spatial_mask(9, 2, 0.2), sample_spatial_mask(5, 2, 0.7)]),
]
cw2 = (W - 120 - 2 * 18) / 3
for i, (t, d, ms) in enumerate(cards):
    x = 60 + i * (cw2 + 18)
    y = by + 40
    P.append(rect(x, y, cw2, 182, "#FFFFFF", LINE, 1.2, 10))
    P.append(text(x + 16, y + 28, t, 15, weight=800))
    P.append(text(x + 16, y + 52, wrap(d, cw2 - 32, 12.5), 12.5, fill=MUTED))
    for k, m in enumerate(ms):
        gx = x + 16 + k * 110
        P.append(patch_grid(gx, y + 76, 14, 6, set(range(196)) - m, [m], gap=0.8))
        if i == 1:
            P.append(ctext(gx + 42, y + 174, ["8 个小块", "4 个中块", "1 个大块"][k], 12, fill=MUTED))
    if i == 0:
        P.append(text(x + 16 + 2 * 110, y + 124, "short + long", 13, fill=BLUE, weight=700))
    if i == 1:
        pass
    if i == 2:
        P.append(text(x + 16 + 2 * 110, y + 114, ["低覆盖 → 太容易", "高覆盖 → 默认"], 12.5, fill=MUTED))
P.append(footer(4))
render("04-ablations", "".join(P))
