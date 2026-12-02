"""03 · Scalar Mix：每个任务学 3 个层权重和 1 个缩放 γ（Eq. 1、Table 2、附录 A.2）"""
from lib import *

P = []
P.append(header("Scalar Mix：不替任务决定用哪层，让任务自己学",
                "ELMo 的“深”：输出是 biLM 全部层的加权和，权重随任务训练（Section 3.2、5.1，Eq. 1）",
                3, "核心机制"))

y0, ph = 176, 520
# ================= left: the mechanism =================
lx, lw = 60, 600
P.append(rect(lx, y0, lw, ph, "#FFFFFF", LINE, 1.4, 14))
P.append(text(lx + 22, y0 + 36, "位置 k 的计算过程", 19, weight=700))
layers = [("h_{k,2} · biLSTM 第二层", "1024 维", BLUE_L),
          ("h_{k,1} · biLSTM 第一层", "1024 维", mix(BLUE_L, "#FFFFFF", 0.35)),
          ("h_{k,0} · 字符层 [x_{k};x_{k}]", "512 × 2", mix(BLUE_L, "#FFFFFF", 0.7))]
wv = [("s₂", 2), ("s₁", 1), ("s₀", 0)]
for i, (a, b_, fill) in enumerate(layers):
    y = y0 + 66 + i * 76
    P.append(box(lx + 24, y, 250, 58, a, 15, fill=fill, stroke=BLUE, color=BLUE, sub=b_, sub_size=12))
    P.append(arrow(lx + 276, y + 29, lx + 316, y + 29, INK, 1.6))
    P.append(circle(lx + 340, y + 29, 22, ORANGE_L, ORANGE, 1.8))
    P.append(ctext(lx + 340, y + 29, "× " + wv[i][0], 15, fill=ORANGE, weight=700))
    P.append(poly_arrow([(lx + 362, y + 29), (lx + 396, y + 29), (lx + 396, y0 + 161), (lx + 414, y0 + 161)], INK, 1.4))
P.append(plus_node(lx + 430, y0 + 161, 16, INK))
P.append(arrow(lx + 446, y0 + 161, lx + 474, y0 + 161, INK, 1.8))
P.append(circle(lx + 500, y0 + 161, 24, ORANGE_L, ORANGE, 1.8))
P.append(ctext(lx + 500, y0 + 161, "× γ", 16, fill=ORANGE, weight=700))
P.append(arrow(lx + 500, y0 + 186, lx + 500, y0 + 226, INK, 1.8))
P.append(box(lx + 430, y0 + 230, 140, 44, "ELMo_{k}^{task}", 16, fill=ORANGE_L, stroke=ORANGE, color=ORANGE, weight=700))
# softmax box
P.append(rect(lx + 24, y0 + 306, lw - 48, 70, ORANGE_LL, ORANGE, 1.4, 10))
P.append(text(lx + 40, y0 + 332, "s_{j} = softmax(w)_{j}：3 个数非负且和为 1；w 初始化为 0，即从平均开始", 14))
P.append(text(lx + 40, y0 + 360, "γ：一个标量，把整个 ELMo 向量缩放到任务模型习惯的数值范围", 14))
P.append(rect(lx + 24, y0 + 392, lw - 48, 104, PANEL, LINE, 1.2, 10))
P.append(ctext(lx + lw / 2, y0 + 424, "ELMo_{k}^{task} = γ^{task} · Σ_{j=0}^{L} s_{j}^{task} · h_{k,j}^{LM}", 21,
               family=MATH, weight=600))
P.append(ctext(lx + lw / 2, y0 + 462, "每处插入只学 4 个数（s₀, s₁, s₂, γ）；biLM 近亿个参数保持冻结", 14, fill=INK))
P.append(ctext(lx + lw / 2, y0 + 484, "可选：混合前对每层做 LayerNorm，抵消各层激活分布不同", 12, fill=MUTED))

# ================= middle: lambda & gamma =================
mx, mw = 690, 400
P.append(rect(mx, y0, mw, ph, ORANGE_LL, ORANGE, 1.6, 14))
P.append(text(mx + 22, y0 + 36, "两个旋钮：λ 和 γ", 19, weight=700, fill=ORANGE))
P.append(text(mx + 22, y0 + 64, "损失里加 λ‖w‖²：把 w 往 0 拉，即往“平均”拉", 13, fill=INK))
for i, (lab, vals, note) in enumerate([("λ = 1：近似简单平均", [1 / 3, 1 / 3, 1 / 3], "三层一样重"),
                                       ("λ = 0.001：权重自由变化", [0.55, 0.15, 0.30], "示意值，随任务不同")]):
    y = y0 + 92 + i * 126
    P.append(text(mx + 22, y + 18, lab, 15, weight=700))
    P.append(text(mx + mw - 22, y + 18, note, 12, fill=MUTED, anchor="end"))
    for j, v in enumerate(vals):
        bx = mx + 60 + j * 110
        h = 55 * v / 0.55
        P.append(rect(bx, y + 108 - h, 60, h, ORANGE if i else mix(ORANGE, "#FFFFFF", 0.35), "none", 0, 4))
        P.append(ctext(bx + 30, y + 120, f"s{'₀₁₂'[j]}", 13, fill=MUTED))
        P.append(ctext(bx + 30, y + 98 - h, f"{v:.2f}", 12, fill=ORANGE, weight=700))
P.append(rect(mx + 22, y0 + 356, mw - 44, 144, "#FFFFFF", ORANGE, 1.2, 10))
P.append(text(mx + 38, y0 + 384, "γ 不是可有可无（附录 A.2）", 15, weight=700, fill=ORANGE))
P.append(text(mx + 38, y0 + 414, ["去掉 γ、只用顶层时：", "· SNLI 远低于基线", "· SRL 训练完全失败",
                                   "原因：biLM 内部表示与任务表示的分布差得远"], 13, lh=1.55))

# ================= right: Table 2 =================
rx, rw = 1120, 420
P.append(rect(rx, y0, rw, ph, "#FFFFFF", LINE, 1.4, 14))
P.append(text(rx + 22, y0 + 36, "消融：顶层 → 平均 → 学权重", 19, weight=700))
P.append(text(rx + 22, y0 + 62, "开发集，Table 2（SQuAD/SRL 为 F1，SNLI 为准确率）", 12, fill=MUTED))
rows = [("SQuAD", 80.8, 84.7, 85.0, 85.2), ("SNLI", 88.1, 89.1, 89.3, 89.5), ("SRL", 81.6, 84.1, 84.6, 84.8)]
heads = ["基线", "只用顶层", "λ=1", "λ=0.001"]
tx, tcw = rx + 22, [86, 72, 80, 62, 76]
x = tx
for k, hd in enumerate(["任务"] + heads):
    P.append(text(x + 6, y0 + 100, hd, 13, weight=700, fill=ORANGE if k == 4 else INK))
    x += tcw[k]
for i, r in enumerate(rows):
    y = y0 + 116 + i * 44
    P.append(rect(tx, y, rw - 44, 38, PANEL if i % 2 == 0 else "#FFFFFF", "none", 0, 6))
    x = tx
    for k, v in enumerate(r):
        col = ORANGE if k == 4 else (MUTED if k == 1 else INK)
        P.append(text(x + 6, y + 25, f"{v}", 15, weight=700 if k in (0, 4) else 400, fill=col))
        x += tcw[k]
P.append(text(rx + 22, y0 + 278, "SQuAD 上拆开看（F1）", 15, weight=700))
steps = [("基线 → 只用顶层", "+3.9", BLUE), ("顶层 → 各层平均", "+0.3", ORANGE), ("平均 → 学习权重", "+0.2", ORANGE)]
for i, (a, b_, col) in enumerate(steps):
    y = y0 + 296 + i * 46
    P.append(rect(rx + 22, y, rw - 44, 38, "#FFFFFF", LINE, 1.2, 8))
    P.append(text(rx + 38, y + 25, a, 14))
    P.append(text(rx + rw - 38, y + 26, b_, 17, weight=800, fill=col, anchor="end"))
P.append(text(rx + 22, y0 + 460, ["大头来自“用上下文表示”，深层混合再稳定加分；", "CoVe 也有同样趋势，只是幅度更小。"], 13,
              fill=MUTED, lh=1.55))

# ================= bottom: per-task settings =================
cy = 722
P.append(rect(60, cy, W - 120, 124, PANEL, LINE, 1.2, 12))
P.append(text(84, cy + 34, "实际各任务怎么设（附录 A.3–A.8）：小数据压住权重，大数据放开", 17, weight=700))
cfg = [("SNLI", "λ=0.001 + LayerNorm"), ("SQuAD", "λ=0，不做 LayerNorm"), ("Coref", "λ=0，ELMo 加 50% dropout"),
       ("NER（数据小）", "λ=0.1，权重几乎固定"), ("SST-5", "λ=0.001")]
cw = (W - 168 - 4 * 14) / 5
for i, (a, b_) in enumerate(cfg):
    x = 84 + i * (cw + 14)
    P.append(rect(x, cy + 52, cw, 54, "#FFFFFF", LINE, 1.2, 8))
    P.append(text(x + 14, cy + 74, a, 14, weight=700))
    P.append(text(x + 14, cy + 96, b_, 12, fill=MUTED))

P.append(footer(3))
render("03-scalar-mix", "".join(P))
