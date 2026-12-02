"""02 · biLM 预训练：字符 CNN 细节、两层双向 LSTM、训练与领域微调"""
from lib import *

P = []
P.append(header("biLM 预训练：字符进，两个方向各预测一个词",
                "架构沿用 Józefowicz et al. (2016) 的 CNN-BIG-LSTM，所有维度减半，并改为两个方向联合训练（Section 3.1、3.4，附录 A.1）",
                2, "预训练"))

y0, ph = 176, 516
# ================= left: char CNN =================
lx, lw = 60, 440
P.append(rect(lx, y0, lw, ph, BLUE_LL, BLUE, 1.6, 14))
P.append(text(lx + 22, y0 + 36, "字符 CNN：上下文无关的词表示", 19, weight=700, fill=BLUE))
P.append(text(lx + 22, y0 + 62, "官方配置（bilm-tf bin/train_elmo.py）", 13, fill=MUTED))
P.append(text(lx + 22, y0 + 96, "每个字符 → 16 维向量；每词最多 50 个字符", 14))
P.append(text(lx + 22, y0 + 128, "不同宽度的卷积核个数（共 2048）", 14, weight=600))
filt = [(1, 32), (2, 32), (3, 64), (4, 128), (5, 256), (6, 512), (7, 1024)]
bx0, bmax = lx + 92, 290
for i, (wd, n) in enumerate(filt):
    y = y0 + 146 + i * 30
    P.append(text(lx + 80, y + 17, f"宽 {wd}", 13, anchor="end", fill=MUTED))
    w = max(4, bmax * n / 1024)
    P.append(rect(bx0, y + 2, w, 20, mix(BLUE_L, BLUE, 0.25 + 0.1 * i), "none", 0, 4))
    P.append(text(bx0 + w + 8, y + 17, str(n), 13, weight=600))
P.append(text(lx + 22, y0 + 382, "宽核看词根、词缀，窄核看单个字母", 13, fill=MUTED))
steps = ["max-pool", "2 × Highway", "投影 → 512"]
for i, s_ in enumerate(steps):
    x = lx + 22 + i * 136
    P.append(chip(x, y0 + 402, 124, 34, s_, fill="#FFFFFF", stroke=BLUE, color=BLUE, size=14, weight=600))
    if i:
        P.append(arrow(x - 11, y0 + 419, x - 1, y0 + 419, INK, 1.6))
P.append(text(lx + 22, y0 + 470, ["词表外的词也有表示；但输出 Softmax 仍要", "一个固定词表来预测下一个词。"], 13, lh=1.5))

# ================= middle: biLM =================
mx, mw = 530, 560
P.append(rect(mx, y0, mw, ph, "#FFFFFF", BLUE, 1.6, 14))
P.append(text(mx + 22, y0 + 36, "两层双向 LSTM 语言模型", 19, weight=700, fill=BLUE))
P.append(text(mx + 22, y0 + 62, "每层 4096 个 LSTM 单元，输出投影到 512 维；第一层到第二层有残差连接", 13, fill=MUTED))

cols = [("正向：看 t₁…t_{k-1}", "预测 t_{k+1}", None, mx + 40),
        ("反向：看 t_{k+1}…t_{N}", "预测 t_{k-1}", "5 3", mx + 300)]
for lab, pred, dash, x in cols:
    cw_ = 220
    cx = x + cw_ / 2
    P.append(ctext(cx, y0 + 86, lab, 14, fill=BLUE, weight=700))
    P.append(box(x, y0 + 100, cw_, 40, "Softmax（共享 Θ_{s}）→ " + pred, 13, fill=PANEL2, stroke=INK, weight=600))
    P.append(arrow(cx, y0 + 157, cx, y0 + 142, INK, 1.6))
    P.append(plus_node(cx, y0 + 170, 11, BLUE))
    P.append(arrow(cx, y0 + 192, cx, y0 + 183, INK, 1.6))
    P.append(box(x, y0 + 192, cw_, 52, "LSTM 第 2 层", 15, fill=BLUE_L, stroke=BLUE, color=BLUE, dash=dash,
                 sub="4096 → 投影 512", sub_size=12))
    P.append(arrow(cx, y0 + 292, cx, y0 + 246, INK, 1.6))
    P.append(poly_arrow([(cx, y0 + 268), (x + cw_ + 14, y0 + 268), (x + cw_ + 14, y0 + 170), (cx + 13, y0 + 170)],
                        BLUE, 1.4))
    P.append(text(x + cw_ + 6, y0 + 160, "残差", 12, fill=BLUE, anchor="end"))
    P.append(box(x, y0 + 292, cw_, 52, "LSTM 第 1 层", 15, fill=BLUE_L, stroke=BLUE, color=BLUE, dash=dash,
                 sub="4096 → 投影 512", sub_size=12))
    P.append(arrow(cx, y0 + 380, cx, y0 + 346, INK, 1.6))
    P.append(box(x, y0 + 382, cw_, 40, "字符 CNN（共享 Θ_{x}）", 13, fill=BLUE_LL, stroke=BLUE, color=BLUE, weight=600))
P.append(rect(mx + 22, y0 + 440, mw - 44, 60, PANEL, LINE, 1.2, 10))
P.append(ctext(mx + mw / 2, y0 + 461, "max Σ_{k} [ log p(t_{k} | 左文) + log p(t_{k} | 右文) ]", 16, family=MATH, weight=600))
P.append(ctext(mx + mw / 2, y0 + 486, "两个方向的对数似然相加；底部 Θ_{x} 与顶部 Θ_{s} 共享，LSTM 各自独立", 12, fill=MUTED))

# ================= right: training =================
rx, rw = 1120, 420
P.append(rect(rx, y0, rw, ph, BLUE_LL, BLUE, 1.6, 14))
P.append(text(rx + 22, y0 + 36, "训练一次，可选领域微调", 19, weight=700, fill=BLUE))
facts = [("1B Word Benchmark", "约 3000 万句单语文本，训练 10 个 epoch"),
         ("平均困惑度 39.7", "正反向平均；满尺寸单向 CNN-BIG-LSTM 为 30.0")]
for i, (a, b_) in enumerate(facts):
    y = y0 + 60 + i * 64
    P.append(rect(rx + 22, y, rw - 44, 54, "#FFFFFF", LINE, 1.2, 8))
    P.append(text(rx + 36, y + 22, a, 15, weight=700))
    P.append(text(rx + 36, y + 44, b_, 12, fill=MUTED))
P.append(text(rx + 22, y0 + 216, "领域微调：忽略标签，在任务训练集上再训 1 epoch", 14, weight=600))
P.append(text(rx + 22, y0 + 238, "开发集困惑度（Table 7，越低越好）", 12, fill=MUTED))
tbl = [("SNLI", 72.1, 16.8), ("NER", 103.2, 46.3), ("SQuAD 段落", 99.1, 43.5), ("SQuAD 问题", 158.2, 52.0),
       ("SST", 131.5, 78.6)]
b0, bm = rx + 120, 230
for i, (nm, a, b_) in enumerate(tbl):
    y = y0 + 256 + i * 40
    P.append(text(b0 - 10, y + 20, nm, 13, anchor="end"))
    P.append(rect(b0, y + 4, bm * a / 160, 14, "#D1D5DB", "none", 0, 3))
    P.append(rect(b0, y + 20, bm * b_ / 160, 14, BLUE, "none", 0, 3))
    P.append(text(b0 + bm * a / 160 + 6, y + 16, f"{a:.1f}", 11, fill=MUTED))
    P.append(text(b0 + bm * b_ / 160 + 6, y + 32, f"{b_:.1f}", 11, fill=BLUE, weight=700))
P.append(rect(rx + 22, y0 + 460, 14, 10, "#D1D5DB", "none", 0, 2))
P.append(text(rx + 42, y0 + 470, "微调前", 12, fill=MUTED))
P.append(rect(rx + 102, y0 + 460, 14, 10, BLUE, "none", 0, 2))
P.append(text(rx + 122, y0 + 470, "微调后；对下游的帮助因任务而异", 12, fill=MUTED))
P.append(text(rx + 22, y0 + 496, "SNLI 准确率 88.9 → 89.5；情感分类几乎不变", 12, fill=INK))

# ================= bottom =================
cy = 716
P.append(rect(60, cy, W - 120, 128, PANEL, LINE, 1.2, 12))
P.append(text(84, cy + 36, "和前作 TagLM（Peters et al., 2017）相比改了什么", 17, weight=700))
diffs = [("方向间共享部分参数", "字符层与 Softmax 共享，不再两套完全独立"),
         ("更大规模、纯字符输入", "维度减半换取下游可用的速度"),
         ("不只用顶层", "下一页：把所有层交给任务混合（§3.2）")]
cw = (W - 168 - 2 * 20) / 3
for i, (a, b_) in enumerate(diffs):
    x = 84 + i * (cw + 20)
    P.append(step_badge(x + 14, cy + 74, i + 1, INK, 13))
    P.append(text(x + 36, cy + 80, a, 15, weight=700))
    P.append(text(x + 36, cy + 106, b_, 13, fill=MUTED))

P.append(footer(2))
render("02-bilm-pretraining", "".join(P))
