"""06 · 主要结果：表 6（与最强图像 / 视频模型比）、表 5（与像素预测方法比，ViT-L）、表 16 与图 5（样本与时间）"""
import math
from lib import *

P = []
P.append(header("结果：运动理解大幅领先，外观任务追近图像模型，训练样本少一个数量级",
                "表 6：冻结 + attentive probe，K400 16×8×3、SSv2 16×2×3 多视角；蓝 = V-JEPA，深灰 = 视频模型，浅灰 = 图像模型",
                6, "06 · 主要结果"))
TOP = 176

IMG = [("I-JEPA H/16-512", (79.7, 50.0, 84.4)), ("OpenCLIP G/14", (81.8, 34.8, 85.3)), ("DINOv2 g/14", (83.4, 50.6, 86.2))]
VID = [("MVD L/16", (79.4, 66.5, 73.3)), ("OmniMAE H/16", (71.4, 65.4, 76.3)), ("VideoMAE H/16", (79.8, 66.2, 72.3)),
       ("VideoMAEv2 g/14", (71.2, 61.2, 71.4)), ("Hiera-H", (77.0, 64.7, 71.4))]
OURS = [("V-JEPA L/16", (80.8, 69.5, 74.8)), ("V-JEPA H/16", (82.0, 71.4, 75.9)), ("V-JEPA H/16-384", (81.9, 72.2, 77.4))]

panels = [("SSv2：要看懂运动", 1, 30, 75, "比 DINOv2 高 21.6 个点"),
          ("K400：外观就够", 0, 65, 85, "DINOv2 仍略好（83.4）"),
          ("ImageNet-1K：静态图像", 2, 65, 90, "图像模型领先 8.8 个点")]
pw = (W - 120 - 2 * 18) / 3
for pi, (title, idx, vmin, vmax, note) in enumerate(panels):
    x = 60 + pi * (pw + 18)
    h = 424
    P.append(rect(x, TOP, pw, h, "#FFFFFF", LINE, 1.2, 12))
    P.append(text(x + 18, TOP + 32, title, 17, weight=800))
    P.append(text(x + 18, TOP + 54, note, 13, fill=BLUE, weight=700))
    yy = TOP + 72
    lw = 150
    bw = pw - lw - 66
    for gname, rows, col, lc in [("图像预训练", IMG, "#D1D5DB", MUTED), ("视频预训练", VID, FAINT, INK), ("V-JEPA（VideoMix2M）", OURS, BLUE, BLUE)]:
        P.append(text(x + 18, yy + 12, gname, 12, fill=MUTED, weight=700))
        yy += 20
        for lab, vals in rows:
            v = vals[idx]
            ours = col == BLUE
            P.append(text(x + 18, yy + 14, lab, 12.5, fill=lc, weight=700 if ours else 400))
            P.append(rect(x + lw, yy + 2, bw, 16, PANEL2, "none", 0, 3))
            P.append(hbar(x + lw, yy + 2, bw, 16, max(0, (v - vmin) / (vmax - vmin)), col, f"{v}", 12.5, lc))
            yy += 24
        yy += 6
    P.append(text(x + pw - 14, TOP + h - 10, f"横轴从 {vmin} 起", 11, fill=FAINT, anchor="end"))

# ---------------- bottom left: table 5 ----------------
by = TOP + 440
BW = 900
P.append(rect(60, by, BW, 226, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, by + 30, "同尺寸比像素预测（表 5，ViT-L 级别）", 16, weight=800))
cols = ["样本", "K400", "SSv2", "AVA", "IN1K", "K400 微调", "SSv2 微调"]
rows = [("OmniMAE", ["2400M", 65.6, 60.6, 14.4, 75.1, 84.0, 74.2]),
        ("VideoMAE", ["410M", 77.8, 65.5, 21.6, 71.1, 85.4, 74.3]),
        ("Hiera-L", ["770M", 75.5, 64.2, 15.8, 68.9, 87.3, 75.1]),
        ("V-JEPA", ["270M", 80.8, 69.5, 25.6, 74.8, 85.6, 75.1])]
best = [None, 80.8, 69.5, 25.6, 75.1, 87.3, 75.1]
c0, cw = 190, (BW - 150) / 7
for j, c in enumerate(cols):
    P.append(ctext(c0 + j * cw + cw / 2, by + 60, c, 12.5, fill=MUTED, weight=700))
for i, (name, vals) in enumerate(rows):
    yy = by + 70 + i * 30
    ours = name == "V-JEPA"
    if ours:
        P.append(rect(74, yy, BW - 28, 30, BLUE_LL, "none", 0, 4))
    P.append(text(84, yy + 20, name, 14, fill=BLUE if ours else INK, weight=700 if ours else 400))
    for j, v in enumerate(vals):
        b = best[j] == v
        P.append(ctext(c0 + j * cw + cw / 2, yy + 15, str(v), 14, weight=800 if b else 400,
                       fill=(BLUE if ours else INK) if j else MUTED))
P.append(text(80, by + 212, "冻结评估除 IN1K 外全部最好（OmniMAE 直接在 ImageNet 上训过）；微调 K400 落后 Hiera-L 1.7 个点", 12.5, fill=MUTED))

# ---------------- bottom right: samples seen (log) ----------------
RX = 60 + BW + 18
RW = W - 60 - RX
P.append(rect(RX, by, RW, 226, BLUE_LL, BLUE, 1.4, 12))
P.append(text(RX + 18, by + 30, "预训练看过的样本（表 16，对数刻度）", 16, weight=800))
samp = [("OpenCLIP G/14", 39000, False), ("DINOv2 g/14", 1900, False), ("VideoMAEv2 g/14", 1600, False), ("V-JEPA H/16-384", 210, True)]
lo, hi = math.log10(100), math.log10(50000)
yy = by + 52
for lab, v, ours in samp:
    frac = (math.log10(v) - lo) / (hi - lo)
    P.append(text(RX + 18, yy + 14, lab, 12.5, fill=BLUE if ours else INK, weight=700 if ours else 400))
    P.append(hbar(RX + 160, yy + 2, RW - 250, 16, frac, BLUE if ours else FAINT, f"{v:,}M", 12.5, BLUE if ours else INK))
    yy += 28
P.append(text(RX + 18, by + 190, wrap("图 5：按单卡实测外推，挂钟时间约为大型像素预测模型的一半", RW - 36, 12.5), 12.5, fill=INK))
P.append(footer(6))
render("06-results", "".join(P))
