"""04 · 分类器微调：Concat Pooling + 两个线性块 + BPT3C + 渐进解冻"""
from lib import *

P = []
P.append(header("分类器微调：池化整篇文档，再从顶层往下逐层解冻",
                "太激进会灾难性遗忘，太保守会收敛慢、过拟合；ULMFiT 用渐进解冻 + Discr + STLR 取中间（§3.3，Eq. 4，Table 7）",
                4, "阶段 ③ 目标分类器微调"))

ly, lh_ = 178, 480
# ---------------- left: classifier head ----------------
lx, lw = 60, 520
P.append(rect(lx, ly, lw, lh_, "#FFFFFF", LINE, 1.2, 14))
P.append(text(lx + 24, ly + 38, "Concat Pooling 与分类头", 19, weight=700, fill=ORANGE))
P.append(text(lx + 24, ly + 64, "关键信号可能出现在长文档的任何位置，只看最后时刻会丢信息", 14, fill=MUTED))
# hidden states row
hs_y = ly + 380
n = 8
hx0, hw, hg = lx + 50, 44, 10
for i in range(n):
    lab = f"h_{{{i+1}}}" if i < n - 1 else "h_{T}"
    if i == n - 2:
        lab = "…"
    hl = i == n - 1
    P.append(chip(hx0 + i * (hw + hg), hs_y, hw, 36, lab, fill=ORANGE_L if hl else BLUE_LL,
                  stroke=ORANGE if hl else BLUE, size=14, color=INK))
P.append(text(hx0, hs_y + 64, "LSTM 顶层隐藏状态 H = {h_{1}, …, h_{T}}", 14, fill=MUTED))
P.append(text(hx0, hs_y + 88, "（取 GPU 内存放得下的所有时间步）", 13, fill=MUTED))
# three poolings
pools = [("h_{T}", ORANGE_L, ORANGE), ("maxpool(H)", BLUE_L, BLUE), ("meanpool(H)", BLUE_L, BLUE)]
pw_ = 136
px0 = lx + 40
for i, (lab, f, s) in enumerate(pools):
    x = px0 + i * (pw_ + 16)
    P.append(box(x, ly + 280, pw_, 40, lab, 15, fill=f, stroke=s, color=INK))
    P.append(arrow(x + pw_ / 2, hs_y - 4, x + pw_ / 2, ly + 324, s, 1.5))
P.append(rect(px0 - 8, ly + 272, 3 * pw_ + 32 + 16, 56, "none", INK, 1.2, 10, dash="5 4"))
P.append(text(px0 + 3 * pw_ + 48, ly + 306, "拼接", 14, weight=700))
P.append(arrow(lx + 260, ly + 270, lx + 260, ly + 248, INK, 1.6))
P.append(text(lx + 272, ly + 264, "h_{c} = [h_{T}, maxpool(H), meanpool(H)]", 13, family=MATH, weight=600))
P.append(box(lx + 100, ly + 196, 320, 48, "块 1：BN → Dropout → Linear(50) → ReLU", 14, fill=ORANGE_LL, stroke=ORANGE))
P.append(arrow(lx + 260, ly + 196, lx + 260, ly + 172, INK, 1.6))
P.append(box(lx + 100, ly + 122, 320, 48, "块 2：BN → Dropout → Linear → Softmax", 14, fill=ORANGE_L, stroke=ORANGE))
P.append(text(lx + 430, ly + 172, ["唯一从零", "学的参数"], 13, fill=ORANGE, weight=700, lh=1.4))
P.append(text(lx + 260, ly + 104, "类别概率", 14, anchor="middle", weight=600))

# ---------------- middle: gradual unfreezing schedule ----------------
mx, mw = 610, 470
P.append(rect(mx, ly, mw, lh_, ORANGE_LL, ORANGE, 1.5, 14))
P.append(text(mx + 24, ly + 38, "渐进解冻（Gradual Unfreezing）", 19, weight=700, fill=ORANGE))
P.append(text(mx + 24, ly + 64, "每个 epoch 多解冻一层；已解冻的层继续一起训练", 14, fill=MUTED))
layers = ["分类头", "Layer 3", "Layer 2", "Layer 1", "Embedding"]
epochs = ["ep 1", "ep 2", "ep 3", "ep 4", "ep 5+"]
gx0, gy0, cw_, ch_ = mx + 140, ly + 110, 58, 46
for j, e in enumerate(epochs):
    P.append(text(gx0 + j * cw_ + cw_ / 2, gy0 - 12, e, 13, fill=MUTED, anchor="middle", weight=600))
for i, nm in enumerate(layers):
    y = gy0 + i * ch_
    P.append(text(gx0 - 14, y + 29, nm, 14, anchor="end", weight=600))
    for j in range(5):
        on = j >= i
        f = mix(ORANGE, "#FFFFFF", 0.13 * i) if on else "#FFFFFF"
        P.append(rect(gx0 + j * cw_ + 3, y + 3, cw_ - 6, ch_ - 6, f, ORANGE if on else INK, 1.2, 6))
        if not on:
            P.append(ctext(gx0 + j * cw_ + cw_ / 2, y + ch_ / 2, "冻", 13, fill=INK, weight=600))
P.append(text(mx + 24, ly + 380, ["橙色 = 参与训练，白格 = 冻结。第 1 个 epoch 只训", "最后一层（新加的分类头）；全部解冻后训到收敛。",
                                  "与 chain-thaw 不同：不是每次只训一层，", "而是不断把新层加入“已解冻”集合。"], 14, lh=1.55))

# ---------------- right: BPT3C ----------------
rx, rw = 1110, 430
P.append(rect(rx, ly, rw, lh_, "#FFFFFF", LINE, 1.2, 14))
P.append(text(rx + 24, ly + 38, "BPT3C：长文档怎么反传", 19, weight=700, fill=BLUE))
P.append(text(rx + 24, ly + 64, "BPTT for Text Classification", 14, fill=MUTED))
seg_y = ly + 110
for i in range(4):
    x = rx + 30 + i * 95
    P.append(box(x, seg_y, 80, 44, f"块 {i+1}", 14, fill=BLUE_LL, stroke=BLUE))
    if i:
        P.append(arrow(x - 15, seg_y + 22, x - 2, seg_y + 22, BLUE, 1.6))
P.append(text(rx + 30, seg_y + 76, "文档切成长度 b 的若干批，依次喂入", 14))
steps = ["每批用上一批的最终隐藏状态初始化", "记录所有隐藏状态，供 max / mean 池化",
         "梯度只回传到对最终预测有贡献的批", "实践中使用变长 BPTT 序列"]
for i, s in enumerate(steps):
    y = seg_y + 112 + i * 44
    P.append(step_badge(rx + 44, y, i + 1, BLUE, 12))
    P.append(text(rx + 66, y + 5, s, 14))
P.append(rect(rx + 24, ly + 392, rw - 48, 66, BLUE_LL, BLUE, 1.2, 10))
P.append(text(rx + 42, ly + 418, ["让 IMDb 这类几百词的文档也能", "端到端微调分类器"], 14, lh=1.5))

# ---------------- bottom: Table 7 ----------------
cy = 682
P.append(rect(60, cy, W - 120, 168, PANEL, LINE, 1.2, 12))
P.append(text(84, cy + 34, "消融：怎样微调分类器（验证集错误率 %，Table 7）", 17, weight=700))
cols = [("从零训练", "9.93", "13.36", "6.81"), ("Full", "6.87", "6.86", "5.81"), ("Last", "6.49", "16.09", "8.38"),
        ("Chain-thaw", "5.39", "6.71", "5.90"), ("Freez", "6.37", "6.86", "5.81"),
        ("Freez+cos", "5.70", "6.38", "5.29"), ("ULMFiT", "5.00", "5.69", "5.38")]
x0, cwid = 250, 182
for k, lab in enumerate(["", "IMDb", "TREC-6", "AG"]):
    if k:
        P.append(text(150, cy + 70 + k * 28, lab, 14, anchor="end", fill=MUTED, weight=600))
for c, (nm, *v) in enumerate(cols):
    x = x0 + c * cwid
    hl = nm == "ULMFiT"
    if hl:
        P.append(rect(x - 74, cy + 50, 150, 110, ORANGE_LL, ORANGE, 1.2, 8))
    P.append(text(x, cy + 70, nm, 14, anchor="middle", weight=700, fill=ORANGE if hl else INK))
    for k, val in enumerate(v):
        P.append(text(x, cy + 98 + k * 28, val, 14, anchor="middle", weight=700 if hl else 400,
                      fill=ORANGE if hl else INK))

P.append(footer(4))
render("04-classifier-finetuning", "".join(P))
