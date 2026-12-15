"""07 · 预测器学到了什么（§8、附录 E，RCDM 可视化的示意）+ 前后脉络 + 局限"""
import random
from lib import *

P = []
P.append(header("预测器学到了什么，I-JEPA 在 JEPA 系列里的位置",
                "左：用 RCDM 扩散解码器把预测表示“画”回像素的思路（论文图 6，这里是示意，不是论文原图）；右：前后脉络与局限",
                7, "07 · 可视化、脉络与局限"))

TOP = 176
# ---------------- left: RCDM schematic ----------------
LW = 760
P.append(rect(60, TOP, LW, 652, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, TOP + 32, "怎么看表示里保留了什么（§8、附录 E）", 17, weight=800))
y = TOP + 64
P.append(vit_box(80, y, 170, 70, "冻结的上下文编码器", "+ 冻结的预测器", BLUE, 14))
P.append(arrow(252, y + 35, 300, y + 35, BLUE, 1.8))
P.append(chip(302, y + 18, 140, 34, "预测表示（平均池化）", BLUE_LL, BLUE, BLUE, 12.5, 700))
P.append(arrow(444, y + 35, 490, y + 35, INK, 1.8))
P.append(box(492, y, 300, 70, "RCDM 扩散解码器", 15, "#FFFFFF", INK, 1.6, 12, INK, 700,
             sub="以表示为条件；换随机噪声多采几次", sub_size=12.5))
# samples
sy = y + 110
P.append(text(80, sy, "同一个预测表示，4 个随机种子（示意）", 14, weight=700))
rng = random.Random(4)
for i in range(4):
    x = 80 + i * 180
    bg = mix("#E5E7EB", "#9CA3AF", rng.random())
    P.append(rect(x, sy + 14, 160, 150, bg, "none", 0, 8))
    # random background blobs (vary)
    for _ in range(5):
        P.append(circle(x + rng.uniform(15, 145), sy + 14 + rng.uniform(15, 135), rng.uniform(6, 22),
                        mix("#F3F4F6", "#6B7280", rng.random()), "none", 0))
    # the "object part": same pose every time (bird back)
    P.append(path(f"M{x+30},{sy+120} Q{x+70},{sy+52} {x+125},{sy+78} Q{x+140},{sy+92} {x+128},{sy+110} Z",
                  BLUE, 2.2, fill=BLUE_L))
    P.append(rect(x + 60, sy + 40, 70, 50, "none", "#16A34A", 2.4, 2))
P.append(text(80, sy + 194, "绿框 = 预测器被要求预测的目标位置（论文图 6 的画法）", 12.5, fill=MUTED))
s, yy = bullets(80, sy + 230, [
    "**几次采样都一样**的东西 = 表示里有：物体部件的形状和姿态（论文例子：鸟的背部、车顶），以及它在框里的位置",
    "**每次都不一样**的东西 = 表示里没有：精确的纹理、颜色等低层细节和背景",
    "附录 E.1 对比 MSN（视图不变）：MSN 的采样连物体姿态、尺度、个数都在变，丢掉了大量局部结构；I-JEPA 保留得多",
], LW - 50, 14, 1.5, 8)
P.append(s)

# ---------------- right top: timeline ----------------
RX = 850
RW = W - 60 - RX
P.append(rect(RX, TOP, RW, 380, PANEL, LINE, 1.2, 12))
P.append(text(RX + 20, TOP + 32, "前后脉络（括号内为本仓库论文精读系列编号）", 17, weight=800))
events = [
    ("2020-06", "BYOL", "EMA 目标网络 + 预测器，不用负样本", False),
    ("2021-11", "MAE", "编码器只处理可见块，在像素上重建", False),
    ("2022-02", "data2vec", "预测 EMA 教师的表示，最接近的前作", False),
    ("2022-06", "A Path Towards AMI（309）", "提出 JEPA，没有实验", False),
    ("2023-01", "I-JEPA（310）", "第一个大规模训练的 JEPA", True),
    ("2024-02", "V-JEPA（313）", "同一套方法搬到视频", False),
    ("2025-06", "V-JEPA 2（316）", "百万小时视频，加动作条件做机器人规划", False),
    ("2025-11", "LeJEPA（318）", "SIGReg 正则，去掉 EMA 和 stop-grad", False),
]
ty = TOP + 64
P.append(line(RX + 118, ty, RX + 118, ty + 37 * (len(events) - 1), LINE, 2))
for i, (d, n, s_, hl) in enumerate(events):
    yy = ty + i * 37
    P.append(text(RX + 20, yy + 5, d, 13, fill=MUTED, family=MONO))
    P.append(circle(RX + 118, yy, 6 if hl else 4.5, BLUE if hl else "#FFFFFF", BLUE if hl else FAINT, 1.8))
    P.append(text(RX + 136, yy + 5, n, 14.5, weight=800 if hl else 600, fill=BLUE if hl else INK))
    P.append(text(RX + 136 + estimate_width(n, 14.5) + 14, yy + 5, s_, 13, fill=MUTED))

# ---------------- right bottom: limitations ----------------
ly = TOP + 400
P.append(rect(RX, ly, RW, 252, "#FFFFFF", LINE, 1.2, 12))
P.append(text(RX + 20, ly + 32, "局限", 17, weight=800))
lims = [
    ("论文显示", "细粒度 iNat18 落后 iBOT 约 10 个点；全量微调 87.1 < MAE 87.8；掩码超参很敏感（表 8）"),
    ("我的判断", "防坍缩靠经验做法，没有保证，也没报告失败的训练"),
    ("我的判断", "multi-block 掩码本身也是手工设计，只在 ImageNet 上调过"),
    ("我的判断", "消融只用 1% ImageNet 线性探测；和 MAE 比较时 epoch 不对等（300 对 1600）"),
]
yy = ly + 62
for tg, s_ in lims:
    P.append(chip(RX + 20, yy - 16, 80, 24, tg, PANEL2, LINE, MUTED, 12, 700))
    ls = wrap(s_, RW - 140, 13.5)
    P.append(text(RX + 114, yy, ls, 13.5, fill=INK, lh=1.4))
    yy += 13.5 * 1.4 * len(ls) + 16
P.append(footer(7))
render("07-what-it-learns", "".join(P))
