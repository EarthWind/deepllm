"""06 · 主要结果：线性探测（表 1）、1% 半监督（表 2）、迁移与局部任务（表 3、4）、算力（§7）"""
from lib import *

P = []
P.append(header("结果：不用视图增强，追平视图不变方法，算力更省",
                "ImageNet-1K 预训练，冻结编码器；蓝 = I-JEPA，灰 = 其他方法（细分“不用视图增强”与“用视图增强”两组）",
                6, "06 · 主要结果"))

TOP = 176


def hbars(x, y, w, h, title, sub, groups, vmin, vmax):
    out = [rect(x, y, w, h, "#FFFFFF", LINE, 1.2, 12)]
    out.append(text(x + 20, y + 32, title, 17, weight=800))
    out.append(text(x + 20, y + 54, sub, 12.5, fill=MUTED))
    yy = y + 80
    lw = 190
    bw = w - lw - 90
    for gname, rows in groups:
        out.append(text(x + 20, yy + 12, gname, 12.5, fill=MUTED, weight=700))
        yy += 22
        for lab, v, ours in rows:
            out.append(text(x + 20, yy + 15, lab, 13.5, fill=BLUE if ours else INK, weight=700 if ours else 400))
            out.append(rect(x + lw, yy + 2, bw, 18, PANEL2, "none", 0, 3))
            out.append(hbar(x + lw, yy + 2, bw, 18, (v - vmin) / (vmax - vmin), BLUE if ours else FAINT,
                            f"{v}", 13.5, BLUE if ours else INK))
            yy += 27
        yy += 6
    out.append(text(x + w - 16, y + h - 12, f"横轴从 {vmin}% 起", 11.5, fill=FAINT, anchor="end"))
    return "".join(out)


W1 = 560
P.append(hbars(60, TOP, W1, 380, "ImageNet 线性探测（表 1）", "冻结编码器训练线性头；I-JEPA 300 epoch，MAE / data2vec / CAE 1600 epoch",
               [("不用视图增强", [("data2vec ViT-L/16", 77.3, False), ("MAE ViT-H/14", 77.2, False),
                                ("CAE ViT-L/16", 78.1, False), ("I-JEPA ViT-H/14", 79.3, True),
                                ("I-JEPA ViT-H/16 448", 81.1, True)]),
                ("用额外视图增强", [("SimCLR v2 RN152(2×)", 79.1, False), ("DINO ViT-B/8", 80.1, False),
                                  ("iBOT ViT-L/16", 81.0, False)])], 75, 82))
P.append(hbars(640, TOP, W1 - 20, 380, "1% ImageNet 半监督（表 2）", "每类约 12–13 张有标签图",
               [("不用视图增强", [("MAE ViT-H/14", 71.5, False), ("data2vec ViT-L/16", 73.3, False),
                                ("I-JEPA ViT-H/14", 73.3, True), ("I-JEPA ViT-H/16 448", 77.3, True)]),
                ("用额外视图增强", [("iBOT ViT-B/16", 69.7, False), ("DINO ViT-B/8", 70.0, False),
                                  ("MSN ViT-B/4", 75.7, False)])], 65, 79))

# compute panel
cx = 1200
cw = W - 60 - cx
P.append(rect(cx, TOP, cw, 380, BLUE_LL, BLUE, 1.6, 12))
P.append(text(cx + 20, TOP + 32, "算力（§1、§7，图 1、图 5）", 17, weight=800))
facts = [("< 72 小时", "16 张 A100 训完 ViT-H/14"), ("< 1200", "ViT-H/14 预训练 GPU 小时"),
         ("> 2.5×", "比 iBOT 的 ViT-S/16 快"), ("> 10×", "比 MAE 的 ViT-H/14 省"),
         ("+7% / ÷5", "每步比 MAE 慢 7%，收敛所需迭代约 1/5")]
yy = TOP + 72
for a, b in facts:
    P.append(text(cx + 20, yy + 22, a, 24, weight=800, fill=BLUE))
    P.append(text(cx + 160, yy + 20, wrap(b, cw - 180, 13.5), 13.5, fill=INK))
    yy += 58

# transfer table
ty = TOP + 400
P.append(rect(60, ty, W - 120, 250, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, ty + 32, "迁移：语义分类（表 3）与局部任务（表 4），线性探测", 17, weight=800))
cols = ["CIFAR100", "Places205", "iNat18", "Clevr/Count", "Clevr/Dist"]
rows = [("MAE ViT-H/14", [77.3, 55.0, 32.9, 90.5, 72.4], False),
        ("data2vec ViT-L/16", [81.6, 54.6, 28.1, 85.3, 71.3], False),
        ("I-JEPA ViT-H/14", [87.5, 58.4, 47.6, 86.7, 72.4], True),
        ("DINO ViT-B/8（视图增强）", [84.9, 57.9, 55.9, 86.6, 53.4], False),
        ("iBOT ViT-L/16（视图增强）", [88.3, 60.4, 57.3, 85.7, 62.8], False)]
x0 = 340
cwid = 170
for j, c in enumerate(cols):
    P.append(ctext(x0 + j * cwid + cwid / 2, ty + 66, c, 13.5, fill=MUTED, weight=700))
P.append(line(x0 + 3 * cwid - 6, ty + 52, x0 + 3 * cwid - 6, ty + 236, LINE, 1.2, dash="4 4"))
for i, (lab, vals, ours) in enumerate(rows):
    yy = ty + 88 + i * 30
    if ours:
        P.append(rect(76, yy - 2, x0 + 5 * cwid - 66, 28, BLUE_LL, "none", 0, 4))
    P.append(text(84, yy + 18, lab, 14, fill=BLUE if ours else INK, weight=700 if ours else 400))
    for j, v in enumerate(vals):
        best = v == max(r[1][j] for r in rows)
        P.append(ctext(x0 + j * cwid + cwid / 2, yy + 12, f"{v}", 15, fill=BLUE if ours else INK,
                       weight=800 if best else 400))
nx = x0 + 5 * cwid + 30
s, _ = bullets(nx, ty + 70, ["加粗 = 该列最高",
                             "语义：远超 MAE（iNat18 +14.7），但细粒度 iNat18 仍落后 iBOT 约 10 个点",
                             "局部：深度估计 72.4，DINO 53.4、iBOT 62.8；视图不变方法把局部结构“不变”掉了"],
               W - 80 - nx, 13.5, 1.45, 8)
P.append(s)
P.append(footer(6))
render("06-results", "".join(P))
