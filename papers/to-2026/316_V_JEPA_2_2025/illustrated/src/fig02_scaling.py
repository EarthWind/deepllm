"""02 · 放大预训练：四个要素（图 3）、VM22M（表 1、附录 A.2）、学习率日程与渐进分辨率（§2.4、图 5、表 9）"""
from lib import *

P = []
P.append(header("放大预训练：数据、模型、训练时长、分辨率，四个要素合计 +4.0",
                 "§2：以 V-JEPA 的 ViT-L 配方为起点，6 项分类任务平均从 84.2 到 88.2；高分辨率只放在最后 12K 步冷却阶段",
                 2, "02 · 第一阶段：放大预训练"))
TOP = 176

# ---------------- ① waterfall ----------------
AW = 600
P.append(rect(60, TOP, AW, 360, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, TOP + 32, "① 四个要素各加多少（图 3，6 项分类平均）", 16, weight=800))
steps = [("V-JEPA 配方", 84.2, None), ("+ 数据 22M", 85.2, 1.0), ("+ 模型 1B", 86.7, 1.5),
         ("+ 训练 252K 步", 87.5, 0.8), ("+ 384² · 64 帧", 88.2, 0.7)]
bx0, by0, bh = 100, TOP + 300, 200
Y = lambda v: by0 - (v - 83.5) / (88.5 - 83.5) * bh
for v in (84, 86, 88):
    P.append(line(bx0 - 6, Y(v), bx0 + AW - 80, Y(v), LINE, 0.8, dash="2 3"))
    P.append(text(bx0 - 10, Y(v) + 4, f"{v}", 11.5, fill=FAINT, anchor="end"))
cw = (AW - 90) / len(steps)
prev = None
for i, (nm, v, d) in enumerate(steps):
    x = bx0 + i * cw + 8
    if d is None:
        P.append(rect(x, Y(v), cw - 22, by0 - Y(v), "#D1D5DB", "none", 0, 3))
        P.append(ctext(x + (cw - 22) / 2, Y(v) - 12, f"{v}", 13, weight=700, fill=MUTED))
    else:
        P.append(rect(x, Y(v), cw - 22, Y(prev) - Y(v), BLUE, "none", 0, 3))
        P.append(rect(x, Y(prev), cw - 22, by0 - Y(prev), BLUE_L, "none", 0, 3))
        P.append(ctext(x + (cw - 22) / 2, Y(v) - 12, f"+{d}", 13, weight=800, fill=BLUE))
    P.append(ctext(x + (cw - 22) / 2, by0 + 18, nm, 12, fill=INK))
    prev = v
P.append(ctext(bx0 + 4 * cw + 8 + (cw - 22) / 2, Y(88.2) + 18, "88.2", 13, weight=800, fill="#FFFFFF"))
P.append(text(80, TOP + 348, "纵轴从 83.5 起。模型一项正文写 +1.5，图 5 图注写 +1.7", 12, fill=MUTED))

# ---------------- ② VM22M ----------------
DX = 60 + AW + 18
DW = W - 60 - DX
P.append(rect(DX, TOP, DW, 360, "#FFFFFF", LINE, 1.2, 12))
P.append(text(DX + 20, TOP + 32, "② 数据：VideoMix22M（表 1）", 16, weight=800))
rows = [("SSv2", "16.8 万", "168 小时", 0.056, False), ("Kinetics 400/600/700", "73.3 万", "614 小时", 0.188, False),
        ("HowTo100M", "110 万", "13.4 万小时", 0.318, False), ("YT-Temporal-1B（筛选后）", "1900 万", "160 万小时", 0.188, True),
        ("ImageNet（复制成 16 帧）", "100 万张", "—", 0.250, False)]
hx = [DX + 20, DX + 260, DX + 360, DX + 480]
for j, h in enumerate(["来源", "样本", "时长", "采样权重"]):
    P.append(text(hx[j], TOP + 66, h, 12.5, fill=MUTED, weight=700))
for i, (a, b, c, w_, cur) in enumerate(rows):
    y = TOP + 96 + i * 34
    P.append(text(hx[0], y, a, 13.5, weight=700 if cur else 400, fill=ORANGE if cur else INK))
    P.append(text(hx[1], y, b, 13.5))
    P.append(text(hx[2], y, c, 13.5))
    P.append(rect(hx[3], y - 12, 220 * w_ / 0.32, 14, BLUE, "none", 0, 2))
    P.append(text(hx[3] + 220 * w_ / 0.32 + 8, y, f"{w_:.3f}", 12, fill=BLUE, weight=700))
P.append(rect(DX + 20, TOP + 268, DW - 40, 78, ORANGE_LL, ORANGE_L, 1, 8))
P.append(text(DX + 36, TOP + 292, wrap("筛选 YT1B（附录 A.2）：切成 3.16 亿个场景 → DINOv2 特征聚成 150 万簇 → 只留 K710、SSv2、COIN、EpicKitchen 训练视频落入的约 21 万簇（1.15 亿场景）→ 按目标数据集加权采样。ViT-L 上筛选后 +1.4（图 4）。", DW - 72, 12.5), 12.5, lh=1.45))

# ---------------- ③ schedule ----------------
y2 = TOP + 378
SW = 980
P.append(rect(60, y2, SW, 298, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, y2 + 32, "③ 学习率日程与渐进分辨率（§2.4、表 9；ViT-g，横轴不按比例）", 16, weight=800))
sx0, sy0, sh = 110, y2 + 210, 120
xs = [sx0, sx0 + 90, sx0 + 650, sx0 + 860]
lr = lambda v: sy0 - v / 5.25e-4 * sh
pts = [(xs[0], lr(1e-4)), (xs[1], lr(5.25e-4)), (xs[2], lr(5.25e-4)), (xs[3], lr(1e-6))]
P.append(rect(xs[0], sy0 - sh - 10, xs[2] - xs[0], sh + 10, BLUE_LL, "none", 0, 0))
P.append(rect(xs[2], sy0 - sh - 10, xs[3] - xs[2], sh + 10, ORANGE_LL, "none", 0, 0))
P.append(path("M" + " L".join(f"{x},{y:.1f}" for x, y in pts), INK, 2.4))
P.append(line(xs[0], sy0, xs[3], sy0, INK, 1.2))
for x, lab in zip(xs, ["0", "12K", "240K", "252K"]):
    P.append(line(x, sy0, x, sy0 + 6, INK, 1))
    P.append(ctext(x, sy0 + 20, lab, 12, fill=MUTED))
P.append(text(xs[1] + 12, lr(5.25e-4) + 24, "← 预热 12K 步：1e-4 → 5.25e-4", 12, fill=MUTED))
P.append(ctext((xs[1] + xs[2]) / 2, lr(5.25e-4) - 22, "恒定学习率 5.25e-4：直到下游性能不再上升（ViT-g 共 240K 步）", 13, fill=INK, weight=600))
P.append(ctext((xs[1] + xs[2]) / 2, sy0 - 40, "16 帧 × 256²（2048 个 token），每秒 4 帧", 15, fill=BLUE, weight=800))
P.append(text(xs[3] - 8, lr(5.25e-4) + 6, "冷却 12K 步 → 1e-6", 12, fill=MUTED, anchor="end"))
P.append(text(xs[2] + 12, sy0 - 14, "64 帧 × 384²", 14, fill=ORANGE, weight=800))
P.append(text(80, y2 + 258, "权重衰减固定 0.04、EMA 固定 0.99925（V-JEPA 是爬升日程）；批大小 3072；冷却时 token 数是主训练的 9 倍", 12.5, fill=INK))
P.append(text(80, y2 + 282, "图 5 图注写“252K 步 16 帧 + 12K 冷却”，和正文、官方配置（240K + 12K）对不上", 12, fill=MUTED))

# ---------------- ④ savings ----------------
NX = 60 + SW + 18
NW = W - 60 - NX
P.append(rect(NX, y2, NW, 298, PANEL, LINE, 1.2, 12))
P.append(text(NX + 20, y2 + 32, "④ 省下多少算力（图 5 中）", 16, weight=800))
P.append(text(NX + 20, y2 + 92, "8.4×", 44, weight=800, fill=BLUE))
P.append(text(NX + 150, y2 + 82, wrap("GPU 时间（正文）；图注写“最多 8×”", NW - 170, 12.5), 12.5, fill=MUTED, lh=1.4))
svg, _ = bullets(NX + 20, y2 + 130, [
    "全程 64 帧 × 384² 训练 ViT-g，论文估计约 60 个 GPU 年",
    "冷却用 64 帧，评估只用 16 帧也 +0.7；试过 128、256 帧没有再涨",
    "本文代码按 token 数粗估 6.5×–11×，取决于注意力的平方项占多少",
], NW - 40, 12.5, 1.45, 6)
P.append(svg)
P.append(footer(2))
render("02-scaling", "".join(P))
