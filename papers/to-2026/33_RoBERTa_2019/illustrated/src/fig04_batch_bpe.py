"""04 · 大批量训练（§4.3，Table 3）与 byte-level BPE（§4.4）"""
from lib import *

P = []
P.append(header("大批量与 byte-level BPE：同样的算力，批量开大更好；词表换成字节级",
                "左：BERT_{BASE}、书 + 维基、遍历数据次数与计算量相同，只换批量并重调学习率（Table 3）；右：文本编码（§4.4）",
                4, "§4.3 批量 · §4.4 文本编码"))

y0 = 176
lw = 900
P.append(rect(60, y0, lw, 560, "#FFFFFF", LINE, 1.4, 14))
P.append(text(84, y0 + 36, "① 算力相同的三种切法：批量 × 步数 = 2.56 亿条序列", 18, weight=700))
P.append(text(84, y0 + 60, "面积 = 看过的序列总数；宽 = 批量（对数示意），高 = 步数", 13, fill=MUTED))

cfgs = [("256", "1M", "1e-4", 3.99, 84.7, 92.7, 140, 300, MUTED, "#F3F4F6"),
        ("2K", "125K", "7e-4", 3.68, 85.2, 92.9, 230, 182, ORANGE, ORANGE_L),
        ("8K", "31K", "1e-3", 3.77, 84.6, 92.8, 340, 124, ORANGE, ORANGE_LL)]
base_y = y0 + 400
x = 100
for i, (b_, s_, lr, ppl, mnli, sst, w, h, col, fill) in enumerate(cfgs):
    P.append(rect(x, base_y - h, w * 0.62, h, fill, col, 1.5, 6))
    P.append(ctext(x + w * 0.31, base_y - h / 2 - 12, f"{b_} × {s_}", 16, fill=col if i else INK, weight=700))
    P.append(ctext(x + w * 0.31, base_y - h / 2 + 14, f"lr {lr}", 13, fill=INK))
    P.append(text(x, base_y + 26, f"批量 {b_}", 13, weight=700))
    P.append(text(x, base_y + 48, f"{s_} 步", 12.5, fill=MUTED))
    x += w * 0.62 + 44
P.append(line(84, base_y, 84 + 560, base_y, INK, 1.4))

# table
tx = 690
P.append(text(tx, y0 + 108, "结果", 15, weight=700))
cols = [tx, tx + 70, tx + 140]
for c, h in zip(cols, ["ppl ↓", "MNLI-m", "SST-2"]):
    P.append(text(c, y0 + 140, h, 12.5, weight=700, fill=MUTED))
for i, (b_, s_, lr, ppl, mnli, sst, *_r) in enumerate(cfgs):
    y = y0 + 158 + i * 70
    best = i == 1
    P.append(rect(tx - 12, y, 240, 56, ORANGE_LL if best else "#FFFFFF", ORANGE if best else LINE, 1.2, 8))
    P.append(text(tx - 2, y + 20, f"批量 {b_}", 11.5, fill=MUTED))
    for c, v in zip(cols, [ppl, mnli, sst]):
        P.append(text(c, y + 44, f"{v}", 16, weight=700, fill=ORANGE if best else INK))
P.append(text(tx - 12, y0 + 384, ["ppl：留出训练数据上的", "MLM 困惑度"], 12, fill=MUTED, lh=1.4))

P.append(text(84, y0 + 500, ["2K 批量：困惑度 3.99 → 3.68，MNLI +0.5；8K 仍优于 256 的困惑度。",
                             "大批量还更容易数据并行；单机也能用梯度累积实现。后续实验统一用 8K。"], 14, lh=1.6))

# ---------------- right: BPE ----------------
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(rect(rx, y0, rw, 560, ORANGE_LL, ORANGE, 1.5, 14))
P.append(text(rx + 22, y0 + 36, "② 文本编码：字符级 → 字节级 BPE", 18, weight=700, fill=ORANGE))

bw = (rw - 64) / 2
for j, (title, sz, lines_, col, fill) in enumerate([
        ("BERT", "30K 词表", ["基本单元：Unicode 字符", "先用启发式规则预分词", "生僻字符可能落到 [UNK]"], MUTED, "#FFFFFF"),
        ("RoBERTa", "50K 词表", ["基本单元：字节（256 个）", "不做任何预处理与预分词", "任何文本都能编码，无 [UNK]"], ORANGE, "#FFFFFF")]):
    bx = rx + 22 + j * (bw + 20)
    P.append(rect(bx, y0 + 64, bw, 210, fill, col, 1.4, 10))
    P.append(text(bx + 16, y0 + 96, title, 17, weight=700, fill=col))
    P.append(text(bx + 16, y0 + 120, sz, 14, weight=700))
    P.append(text(bx + 16, y0 + 158, lines_, 13.5, lh=1.75))

P.append(text(rx + 22, y0 + 312, "代价与取舍", 15, weight=700))
P.append(text(rx + 22, y0 + 342, ["· 更大的词表多出参数：BASE 约 +1500 万，LARGE 约 +2000 万",
                                  "· 早期实验：两种编码差别很小，字节级在部分任务上略差",
                                  "· 作者仍选字节级：一套通用编码的好处大于这点损失",
                                  "· 编码做法沿用 GPT-2（Radford et al., 2019）"], 13.5, lh=1.7))
P.append(rect(rx + 22, y0 + 488, rw - 44, 52, "#FFFFFF", ORANGE, 1.2, 8, dash="5 4"))
P.append(ctext(rx + rw / 2, y0 + 514, "这一项不是为了涨分，而是为了“什么文本都能吃”", 14, fill=ORANGE, weight=700))

# ---------------- bottom ----------------
cy = 754
P.append(rect(60, cy, W - 120, 100, PANEL, LINE, 1.2, 12))
P.append(text(84, cy + 32, "大批量要配套调优化器（§3.1）", 16, weight=700))
P.append(text(84, cy + 62, ["每种设置单独调峰值学习率与 warmup 步数；训练对 Adam ε 很敏感，调 ε 有时更好更稳；",
                            "大批量训练时把 Adam β_{2} 从 0.999 改成 0.98 更稳定。最终 RoBERTa：8K 批量、LARGE 峰值 lr 4e-4、warmup 3 万步。"],
              13.5, lh=1.6))

P.append(footer(4))
render("04-large-batch-bpe", "".join(P))
