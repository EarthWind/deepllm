"""05 · 评估协议：attentive probe 的结构（附录 D.1）、线性 vs attentive（表 3、12、13）、多片段（表 14）、跨模态评估"""
from lib import *

P = []
P.append(header("评估方式：冻结编码器，只训练一个交叉注意力探针",
                "损失没有归一化，没理由期待线性可分；作者给所有对比模型都换上同一个 attentive probe 重新测（§4.3、附录 D、E.1）",
                5, "05 · 评估协议"))
TOP = 176

# ---------------- left: probe structure ----------------
LW = 620
P.append(rect(60, TOP, LW, 450, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, TOP + 32, "attentive probe 的结构（附录 D.1）", 17, weight=800))
# frozen tokens
tx, ty = 90, TOP + 74
P.append(text(tx, ty - 6, "冻结编码器的输出 s_{1} … s_{L}", 13.5, fill=ORANGE, weight=700))
for i in range(12):
    P.append(rect(tx + i * 22, ty + 6, 18, 18, ORANGE_L, ORANGE, 1.2, 3))
P.append(text(tx + 12 * 22 + 8, ty + 21, "…（编码器不更新）", 12.5, fill=MUTED))
# query
P.append(rect(tx + 420, ty + 44, 26, 26, BLUE_L, BLUE, 1.6, 4))
P.append(text(tx + 452, ty + 62, "可学习查询 q", 13, fill=BLUE, weight=700))
# cross attention
cy = ty + 90
P.append(box(tx, cy, 470, 56, "交叉注意力（附录：12 头）", 15, BLUE_LL, BLUE, 1.6, 8, BLUE, 700,
             sub="Σ_{i} softmax_{i}(q^{T} W_{k} s_{i}) · W_{v} s_{i}", sub_size=13.5))
P.append(arrow(tx + 140, ty + 28, tx + 140, cy - 2, ORANGE, 1.5))
P.append(arrow(tx + 433, ty + 72, tx + 433, cy - 2, BLUE, 1.5))
steps = ["+ q（残差）", "两层 MLP（GELU）", "LayerNorm", "线性分类器"]
yy = cy + 72
for i, s in enumerate(steps):
    P.append(arrow(tx + 235, yy - 14, tx + 235, yy - 2, INK, 1.4))
    P.append(box(tx + 135, yy, 200, 28, s, 13.5, "#FFFFFF", BLUE if i < 3 else INK, 1.4, 6, BLUE if i < 3 else INK, 600))
    yy += 40
P.append(text(80, TOP + 414, wrap("训练 20 epoch，lr 1e-3 余弦到 0，wd 0.01（表 9）。附录写“12 头、每头 12 维”；官方代码直接取编码器的头数和宽度（ViT-L：16 头、1024 维）", LW - 40, 12), 12, fill=MUTED))

# ---------------- right: linear vs attentive (dumbbell) ----------------
RX = 60 + LW + 20
RW = W - 60 - RX
P.append(rect(RX, TOP, RW, 450, "#FFFFFF", LINE, 1.2, 12))
P.append(text(RX + 20, TOP + 32, "换成 attentive probe，几乎所有模型都涨分", 17, weight=800))
P.append(legend(RX + 20, TOP + 58, [(FAINT, FAINT, "平均池化 / 线性探测"), (BLUE, BLUE, "attentive probe")], 13))
rows = [("V-JEPA ViT-L/16（表 3，单视角）", (56.7, 73.7), (50.1, 66.2), True),
        ("V-JEPA ViT-L/16（表 12，多视角）", (56.7, 80.8), (50.1, 69.5), True),
        ("VideoMAE ViT-L/16（表 12）", (52.5, 77.8), (41.3, 61.2), False),
        ("DINOv2 ViT-g/14（表 13）", (78.4, 83.4), (38.3, 50.0), False),
        ("OpenCLIP ViT-G/14（表 13）", (78.3, 81.8), (35.8, 34.8), False)]
lab_w = 290
colw = (RW - lab_w - 40) / 2
vmin, vmax = 30, 90
for j, t in enumerate(["K400", "SSv2"]):
    cx0 = RX + lab_w + j * colw
    P.append(ctext(cx0 + colw / 2, TOP + 96, t, 14, fill=MUTED, weight=700))
    for v in (30, 50, 70, 90):
        xx = cx0 + 10 + (v - vmin) / (vmax - vmin) * (colw - 30)
        P.append(line(xx, TOP + 108, xx, TOP + 318, LINE, 0.8, dash="2 3"))
        P.append(ctext(xx, TOP + 334, str(v), 11, fill=FAINT))
for i, (lab, k, s, ours) in enumerate(rows):
    yy = TOP + 128 + i * 40
    P.append(text(RX + 20, yy + 5, lab, 13, fill=BLUE if ours else INK, weight=700 if ours else 400))
    for j, (a, b) in enumerate([k, s]):
        cx0 = RX + lab_w + j * colw
        xa = cx0 + 10 + (a - vmin) / (vmax - vmin) * (colw - 30)
        xb = cx0 + 10 + (b - vmin) / (vmax - vmin) * (colw - 30)
        P.append(line(xa, yy, xb, yy, BLUE if b > a else FAINT, 2.2))
        P.append(circle(xa, yy, 5, FAINT, FAINT, 1))
        P.append(circle(xb, yy, 5.5, BLUE, BLUE, 1))
        P.append(text(xb + (9 if b >= a else -9), yy + 18, f"{b}", 11.5, fill=BLUE, weight=700, anchor="start" if b >= a else "end"))
P.append(text(RX + 20, TOP + 380, wrap("V-JEPA 自己 +17.0 / +16.1（表 3 图注写 +17.3）。对比模型也一律重测，所以比较公平；但这些数字和各模型原论文的线性探测口径不同。", RW - 40, 13), 13, fill=INK))

# ---------------- bottom cards ----------------
by = TOP + 470
cards = [
    ("多片段：看更长的视频（表 14）",
     ["K400 取 8 个片段（约 16 秒），SSv2 取 2 个；每段单独过编码器，特征拼接后送进 probe",
      "1 → 8 个片段：V-JEPA 73.7 → 80.9，VideoMAE 69.4 → 77.8"]),
    ("视频模型测图像，图像模型测视频",
     ["视频模型：把图像复制成 16 帧的静止视频（作者说复制成 2 帧就够，3D 卷积时间步长是 2）",
      "图像模型：每帧单独编码，逐帧特征拼接后送进 probe"]),
    ("其他评估（附录 D.2、D.3）",
     ["AVA 动作检测：冻结特征（最后一层 + 3 个中间层）+ 线性分类器，报 mAP",
      "全量微调：沿用 VideoMAE 的协议（layer decay、mixup 等）"]),
]
cw = (W - 120 - 2 * 18) / 3
for i, (t, items) in enumerate(cards):
    x = 60 + i * (cw + 18)
    P.append(rect(x, by, cw, 196, PANEL, LINE, 1.2, 10))
    P.append(text(x + 16, by + 30, t, 15, weight=800))
    svg, _ = bullets(x + 16, by + 62, items, cw - 32, 13.5, 1.5, 10)
    P.append(svg)
P.append(footer(5))
render("05-attentive-probe", "".join(P))
