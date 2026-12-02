"""04 · 接入任务模型：输入层拼接、输出层可选拼接（Section 3.3、5.2，Table 3，Figure 2）"""
from lib import *

P = []
P.append(header("接入任务模型：冻结 biLM，把 ELMo 拼到已有模型上",
                "任务模型结构不变；输入层必加，RNN 输出处可选再加一份（独立的 s 与 γ）（Section 3.3、5.2）",
                4, "如何使用"))

y0, ph = 176, 520
# ================= left: architecture =================
lx, lw = 60, 620
P.append(rect(lx, y0, lw, ph, "#FFFFFF", LINE, 1.4, 14))
P.append(text(lx + 22, y0 + 36, "一个典型任务模型，加上 ELMo 之后", 19, weight=700))
# frozen biLM column on left
P.append(rect(lx + 24, y0 + 70, 150, 360, BLUE_LL, BLUE, 1.5, 12))
P.append(ctext(lx + 99, y0 + 96, "预训练 biLM", 15, fill=BLUE, weight=700))
P.append(ctext(lx + 99, y0 + 118, "参数冻结 ❄", 13, fill=BLUE))
for i, nm in enumerate(["h₂", "h₁", "h₀"]):
    P.append(box(lx + 44, y0 + 146 + i * 66, 110, 50, nm, 18, fill=mix(BLUE_L, "#FFFFFF", i * 0.3), stroke=BLUE,
                 color=BLUE, weight=700, rx=8))
P.append(chip(lx + 44, y0 + 360, 110, 32, "字符输入", fill="#FFFFFF", stroke=BLUE, color=BLUE, size=13))
P.append(arrow(lx + 99, y0 + 358, lx + 99, y0 + 344, BLUE, 1.4))

# task stack
tx, tw = lx + 300, 280
tcx = tx + tw / 2
P.append(chip(tx + 40, y0 + 440, tw - 80, 32, "输入 token t₁ … t_{N}", fill=PANEL2, size=14))
P.append(arrow(tcx, y0 + 438, tcx, y0 + 412, INK, 1.6))
P.append(rect(tx, y0 + 352, tw, 58, "#FFFFFF", ORANGE, 1.6, 10))
P.append(box(tx + 150, y0 + 362, 118, 38, "x_{k}：GloVe 等", 13, fill=PANEL2, stroke=FAINT, weight=600, rx=6))
P.append(box(tx + 12, y0 + 362, 118, 38, "ELMo_{k}（输入）", 13, fill=ORANGE_L, stroke=ORANGE, color=ORANGE, rx=6))
P.append(text(tx + tw + 10, y0 + 386, "拼接", 13, fill=ORANGE, weight=700))
P.append(arrow(tcx, y0 + 350, tcx, y0 + 318, INK, 1.8))
P.append(box(tx, y0 + 256, tw, 60, "任务 biRNN（原有）", 16, fill="#FFFFFF", stroke=INK, sub="输出 h_{k}", sub_size=12))
P.append(arrow(tcx, y0 + 254, tcx, y0 + 226, INK, 1.8))
P.append(rect(tx, y0 + 166, tw, 58, "#FFFFFF", ORANGE, 1.6, 10, dash="6 4"))
P.append(box(tx + 150, y0 + 176, 118, 38, "h_{k}", 14, fill=PANEL2, stroke=FAINT, weight=600, rx=6))
P.append(box(tx + 12, y0 + 176, 118, 38, "ELMo'_{k}（输出）", 13, fill=ORANGE_L, stroke=ORANGE, color=ORANGE, rx=6))
P.append(text(tx + tw + 10, y0 + 200, "可选", 13, fill=ORANGE, weight=700))
P.append(arrow(tcx, y0 + 164, tcx, y0 + 136, INK, 1.8))
P.append(box(tx, y0 + 76, tw, 58, "注意力 / CRF / 聚类 …（原有）", 15, fill="#FFFFFF", stroke=INK, sub="→ 任务输出", sub_size=12))
# mix nodes from biLM
for yy, lab in [(y0 + 381, "s, γ"), (y0 + 195, "s', γ'")]:
    mxc = lx + 236
    P.append(circle(mxc, yy, 24, ORANGE_L, ORANGE, 1.6))
    P.append(ctext(mxc, yy, lab, 12, fill=ORANGE, weight=700))
    for i in range(3):
        P.append(path(f"M{lx + 154},{y0 + 171 + i * 66} C{lx + 190},{y0 + 171 + i * 66} {mxc - 40},{yy} {mxc - 24},{yy}",
                      BLUE, 1.1, opacity=0.7, dash="4 3" if yy < y0 + 300 else None))
    P.append(arrow(mxc + 24, yy, tx + 10, yy, ORANGE, 1.6))
P.append(text(lx + 24, y0 + 470, ["两处插入各学一组 s、γ，所以可以偏好不同的层；", "梯度只流到 s、γ 和任务模型，不进入 biLM。"], 13, lh=1.55))

# ================= middle: Table 3 =================
mx, mw = 710, 420
P.append(rect(mx, y0, mw, ph, ORANGE_LL, ORANGE, 1.6, 14))
P.append(text(mx + 22, y0 + 36, "插在哪里更好？（Table 3）", 19, weight=700, fill=ORANGE))
P.append(text(mx + 22, y0 + 62, "开发集：SQuAD/SRL 为 F1，SNLI 为准确率", 12, fill=MUTED))
rows = [("SQuAD", [85.1, 85.6, 84.8]), ("SNLI", [88.9, 89.5, 88.7]), ("SRL", [84.7, 84.3, 80.9])]
heads = ["只在输入", "输入 + 输出", "只在输出"]
for k, hd in enumerate(heads):
    P.append(ctext(mx + 170 + k * 92, y0 + 96, hd, 13, weight=700))
for i, (nm, vals) in enumerate(rows):
    y = y0 + 116 + i * 54
    P.append(rect(mx + 22, y, mw - 44, 46, "#FFFFFF", LINE, 1.2, 8))
    P.append(text(mx + 38, y + 29, nm, 15, weight=700))
    best = max(vals)
    for k, v in enumerate(vals):
        cx = mx + 170 + k * 92
        if v == best:
            P.append(rect(cx - 34, y + 8, 68, 30, ORANGE_L, ORANGE, 1.4, 6))
        P.append(ctext(cx, y + 23, f"{v}", 15, weight=800 if v == best else 400, fill=ORANGE if v == best else INK))
P.append(text(mx + 22, y0 + 308, "为什么不同？论文的解释", 15, weight=700))
P.append(text(mx + 22, y0 + 336, ["· SNLI、SQuAD 在 biRNN 之后有注意力层，", "  输出处的 ELMo 让注意力能直接看到 biLM 表示。",
                                   "· SRL（以及指代消解）任务自己学到的上下文", "  更重要；只在输出处加时 SRL 跌到 80.9。"], 13, lh=1.6))
P.append(rect(mx + 22, y0 + 448, mw - 44, 52, "#FFFFFF", ORANGE, 1.2, 8))
P.append(ctext(mx + mw / 2, y0 + 474, "默认：输入层一定加；有后接注意力时再试输出层", 13, fill=ORANGE, weight=700))

# ================= right: Figure 2 =================
rx, rw = 1160, 380
P.append(rect(rx, y0, rw, ph, "#FFFFFF", LINE, 1.4, 14))
P.append(text(rx + 22, y0 + 36, "任务学到了什么权重（Figure 2）", 19, weight=700))
P.append(text(rx + 22, y0 + 62, "softmax 后的层权重，论文文字描述的趋势", 12, fill=MUTED))
cards = [("输入层的 ELMo", ["偏好 biLSTM 第一层", "指代消解、SQuAD 偏得最明显", "其他任务分布更平"]),
         ("输出层的 ELMo", ["三层相对均衡", "略偏低层"])]
for i, (a, lines) in enumerate(cards):
    y = y0 + 84 + i * 168
    P.append(rect(rx + 22, y, rw - 44, 150 if i == 0 else 120, ORANGE_LL, ORANGE, 1.2, 10))
    P.append(text(rx + 40, y + 30, a, 15, weight=700, fill=ORANGE))
    for j, ln in enumerate(lines):
        P.append(text(rx + 40, y + 62 + j * 28, "· " + ln, 14))
P.append(text(rx + 22, y0 + 410, ["和下一页的探测结果对得上：", "第一层更偏句法，很多任务的输入端", "正需要这类信息。"], 13, lh=1.6,
              fill=MUTED))

# ================= bottom: six baselines =================
cy = 722
P.append(rect(60, cy, W - 120, 124, PANEL, LINE, 1.2, 12))
P.append(text(84, cy + 34, "六个任务的基线结构各不相同，ELMo 都只是拼进去（附录 A.3–A.8 中的最佳插入位置）", 17, weight=700))
base = [("SQuAD", "BiDAF + 自注意力（GRU）", "输入 + 输出"), ("SNLI", "ESIM", "输入 + 输出"),
        ("SRL", "8 层交错 biLSTM", "只在输入"), ("Coref", "端到端 span 模型", "只在输入"),
        ("NER", "biLSTM-CRF", "只在输入"), ("SST-5", "BCN 双注意力分类", "输入 + 输出")]
cw = (W - 168 - 5 * 12) / 6
for i, (a, b_, c) in enumerate(base):
    x = 84 + i * (cw + 12)
    P.append(rect(x, cy + 50, cw, 60, "#FFFFFF", LINE, 1.2, 8))
    P.append(text(x + 12, cy + 72, a, 14, weight=700))
    P.append(text(x + cw - 12, cy + 72, c, 12, fill=ORANGE, weight=700, anchor="end"))
    P.append(text(x + 12, cy + 96, b_, 12, fill=MUTED))

P.append(footer(4))
render("04-task-integration", "".join(P))
