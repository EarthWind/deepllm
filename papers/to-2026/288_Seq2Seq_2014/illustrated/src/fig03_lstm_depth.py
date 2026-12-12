"""03 · LSTM 与深度：LSTM 单元（通用写法）+ 4 层堆叠与 8000 维 v + 384M 参数账本（拆分为自己算）"""
from lib import *

P = []
P.append(header("LSTM 与深度：4 层 × 1000 单元，一句话 = 8000 个数",
                "蓝 = 编码器；黑 = 解码器；橙 = 句向量 v。总数 384M / 64M / 8000 取自 §3.4；各项拆分是按配置自己算的",
                3, "模型 · §2 / §3.4"))

ty, th = 172, 660
c1w, c2w = 470, 560
c3w = W - 120 - c1w - c2w - 40

# ---------- col 1: LSTM cell ----------
x = 60
P.append(rect(x, ty, c1w, th, BLUE_LL, BLUE, 1.4, 12))
P.append(text(x + 22, ty + 36, "① LSTM 单元", 18, weight=800, fill=BLUE))
P.append(text(x + 22, ty + 60, ["论文只写 “We use the LSTM formulation from Graves [10]”，",
                                "没有列公式。下面是常见写法，仅作示意"], 13, fill=MUTED, lh=1.45))
# cell drawing
cx, cy = x + 40, ty + 120
P.append(rect(cx, cy, c1w - 80, 200, "#FFFFFF", INK, 1.5, 12))
P.append(line(cx - 20, cy + 40, cx + c1w - 60, cy + 40, ORANGE, 3))
P.append(text(cx - 18, cy + 30, "c_{t−1}", 14, fill=ORANGE, weight=700, family=MATH))
P.append(text(cx + c1w - 100, cy + 30, "c_{t}", 14, fill=ORANGE, weight=700, family=MATH))
for k, (g, gx, lab) in enumerate([("f", cx + 70, "×"), ("i·g", cx + 190, "+")]):
    P.append(circle(gx, cy + 40, 15, "#FFFFFF", ORANGE))
    P.append(ctext(gx, cy + 40, lab, 17, fill=ORANGE, weight=800))
gates = [("f", "忘记门", cx + 70), ("i", "输入门", cx + 160), ("g", "候选值", cx + 220), ("o", "输出门", cx + 310)]
for g, name, gx in gates:
    P.append(rect(gx - 22, cy + 120, 44, 34, BLUE_L if g != "g" else PANEL2, BLUE if g != "g" else INK, 1.3, 7))
    P.append(ctext(gx, cy + 137, g, 16, fill=BLUE if g != "g" else INK, weight=800, family=MATH))
    P.append(ctext(gx, cy + 170, name, 12, fill=MUTED))
P.append(arrow(cx + 70, cy + 118, cx + 70, cy + 57, BLUE, 1.4))
P.append(path(f"M{cx + 160},{cy + 118} L{cx + 180},{cy + 58}", BLUE, 1.4, arrow=True))
P.append(path(f"M{cx + 220},{cy + 118} L{cx + 200},{cy + 58}", INK, 1.4, arrow=True))
P.append(path(f"M{cx + 280},{cy + 40} L{cx + 280},{cy + 90} L{cx + 330},{cy + 90}", ORANGE, 1.4, arrow=True))
P.append(text(cx + 236, cy + 84, "tanh", 12, fill=ORANGE))
P.append(circle(cx + 345, cy + 90, 13, "#FFFFFF", INK))
P.append(ctext(cx + 345, cy + 90, "×", 15, weight=800))
P.append(arrow(cx + 310, cy + 118, cx + 340, cy + 104, BLUE, 1.4))
P.append(arrow(cx + 358, cy + 90, cx + c1w - 60, cy + 90, INK, 1.6))
P.append(text(cx + c1w - 98, cy + 82, "h_{t}", 14, weight=700, family=MATH))
P.append(text(cx + 4, cy + 224, "门的输入都是 [x_{t}; h_{t−1}]", 13, fill=MUTED, family=MATH))

eq = ["i, f, o = σ(W [x_{t}; h_{t−1}] + b)",
      "g = tanh(W_{g} [x_{t}; h_{t−1}] + b_{g})",
      "c_{t} = f ⊙ c_{t−1} + i ⊙ g",
      "h_{t} = o ⊙ tanh(c_{t})"]
P.append(text(x + 30, ty + 386, eq, 16, family=MATH, lh=1.7))
P.append(rect(x + 20, ty + 500, c1w - 40, 136, "#FFFFFF", LINE, 1.2, 10))
P.append(text(x + 38, ty + 528, "为什么选它（§2、§3.4）", 14.5, weight=800))
P.append(text(x + 38, ty + 554, ["· 已知能学长时间跨度的依赖 [16]",
                                 "· c 沿时间是加法更新（橙线），梯度不易消失",
                                 "· 但仍会梯度爆炸 → 训练时裁剪梯度范数（第 7 张）"], 13.5, lh=1.6))

# ---------- col 2: depth + v ----------
x = 60 + c1w + 20
P.append(rect(x, ty, c2w, th, "#FFFFFF", LINE, 1.2, 12))
P.append(text(x + 22, ty + 36, "② 4 层深 LSTM，v 由每层的最终状态组成", 18, weight=800))
P.append(text(x + 22, ty + 60, "示意：编码器读 3 个词，解码器写 3 步；每个方块 = 1000 个单元", 13, fill=MUTED))
gx0, gy0 = x + 60, ty + 96
cell_w, cell_h, gapx, gapy = 44, 40, 14, 16
for layer in range(4):
    yy = gy0 + (3 - layer) * (cell_h + gapy)
    P.append(text(x + 22, yy + 26, f"L{layer + 1}", 14, fill=MUTED, weight=700))
    for t_ in range(3):
        xx = gx0 + t_ * (cell_w + gapx)
        P.append(rect(xx, yy, cell_w, cell_h, BLUE_LL, BLUE, 1.2, 7))
        if t_:
            P.append(arrow(xx - gapx + 2, yy + cell_h / 2, xx - 2, yy + cell_h / 2, BLUE, 1.2))
    # v slot
    vx = gx0 + 3 * (cell_w + gapx) + 8
    P.append(rect(vx, yy + 4, 30, cell_h - 8, ORANGE, ORANGE, 1, 5))
    P.append(rect(vx + 34, yy + 4, 30, cell_h - 8, ORANGE_L, ORANGE, 1.2, 5))
    P.append(ctext(vx + 15, yy + cell_h / 2, "h", 13, fill="#FFFFFF", weight=800, family=MATH))
    P.append(ctext(vx + 49, yy + cell_h / 2, "c", 13, fill=ORANGE, weight=800, family=MATH))
    P.append(arrow(gx0 + 3 * (cell_w + gapx) - gapx + 2, yy + cell_h / 2, vx - 2, yy + cell_h / 2, ORANGE, 1.3))
    dx = vx + 90
    P.append(arrow(vx + 66, yy + cell_h / 2, dx - 2, yy + cell_h / 2, ORANGE, 1.3))
    for t_ in range(3):
        xx = dx + t_ * (cell_w + gapx)
        P.append(rect(xx, yy, cell_w, cell_h, PANEL2, INK, 1.2, 7))
        if t_:
            P.append(arrow(xx - gapx + 2, yy + cell_h / 2, xx - 2, yy + cell_h / 2, INK, 1.2))
    if layer:
        for t_ in range(3):
            P.append(arrow(gx0 + t_ * (cell_w + gapx) + cell_w / 2, yy + cell_h + gapy - 1, gx0 + t_ * (cell_w + gapx) + cell_w / 2, yy + cell_h + 1, BLUE, 1))
            P.append(arrow(dx + t_ * (cell_w + gapx) + cell_w / 2, yy + cell_h + gapy - 1, dx + t_ * (cell_w + gapx) + cell_w / 2, yy + cell_h + 1, INK, 1))
by_ = gy0 + 4 * (cell_h + gapy)
P.append(ctext(gx0 + 1.5 * cell_w + gapx, by_ + 10, "编码器（读）", 13.5, fill=BLUE, weight=700))
P.append(ctext(vx + 32, by_ + 10, "v", 15, fill=ORANGE, weight=800, family=MATH))
P.append(ctext(dx + 1.5 * cell_w + gapx, by_ + 10, "解码器（写）", 13.5, fill=INK, weight=700))

P.append(rect(x + 22, ty + 352, c2w - 44, 104, ORANGE_LL, ORANGE, 1.3, 10))
P.append(text(x + 42, ty + 386, "4 层 × (h, c) × 1000 = 8000", 22, weight=800, fill=ORANGE))
P.append(text(x + 42, ty + 416, ["论文：“the deep LSTM uses 8000 real numbers to represent a sentence”。",
                                 "拆成 4 层 × (h, c) × 1000 是自己算的"], 13, fill=INK, lh=1.5))
P.append(text(x + 22, ty + 494, "深度有用（§2、§3.4）", 15.5, weight=800))
P.append(text(x + 22, ty + 522, ["· 深 LSTM 明显好于浅 LSTM，所以选 4 层",
                                 "· 每多一层，困惑度降低近 10%",
                                 "· 论文的猜测：可能因为隐藏状态大得多",
                                 "· 编码器、解码器是两个不同的 LSTM：参数翻倍，",
                                 "　计算量几乎不变"], 14, lh=1.6))

# ---------- col 3: ledger ----------
x = 60 + c1w + c2w + 40
P.append(rect(x, ty, c3w, th, "#FFFFFF", LINE, 1.2, 12))
P.append(text(x + 22, ty + 36, "③ 384M 参数从哪来", 18, weight=800))
P.append(text(x + 22, ty + 60, "条长 ∝ 参数量；拆分为自己算", 13, fill=MUTED))
items = [("源语言词向量", "160k × 1000", 160, BLUE), ("目标语言词向量", "80k × 1000", 80, INK),
         ("softmax 输出层", "1000 × 80k", 80, INK), ("编码器 LSTM", "4 × 8M", 32, BLUE), ("解码器 LSTM", "4 × 8M", 32, INK)]
sc = (c3w - 110) / 160
for k, (n, d, m, col) in enumerate(items):
    yy = ty + 96 + k * 72
    P.append(text(x + 22, yy, n, 14, weight=700))
    P.append(text(x + c3w - 22, yy, d, 12.5, fill=MUTED, anchor="end", family=MONO))
    P.append(rect(x + 22, yy + 10, m * sc, 26, col if col == BLUE else FAINT, "none", 0, 4))
    P.append(text(x + 30 + m * sc, yy + 29, f"{m}M", 13.5, weight=800, fill=col))
P.append(line(x + 22, ty + 456, x + c3w - 22, ty + 456, LINE, 1.2))
P.append(text(x + 22, ty + 488, "160 + 80 + 80 + 32 + 32 = 384M", 15.5, weight=800, family=MATH))
P.append(text(x + 22, ty + 518, ["· 一层 LSTM：4 个门 × 1000 ×", "　(1000 输入 + 1000 循环) = 8M",
                                 "· 论文：64M 是纯循环连接", "　（编码器 32M + 解码器 32M）",
                                 "· 偏置等约 0.1M，低于论文精度"], 13.5, lh=1.5))
P.append(text(x + 22, ty + th - 18, "大头在词表：两个 LSTM 只占 1/6", 13.5, weight=700, fill=ORANGE))

P.append(footer(3))
render("03-lstm-and-depth", "".join(P))
