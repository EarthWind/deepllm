"""02 · 基线模型与训练配置（§2.1、§3.1，Table 1）"""
from lib import *

P = []
P.append(header("受控基线：一个 BERT_{BASE} 大小的 Encoder–Decoder，之后每次只改一处",
                "后面所有消融都与这个基线比较；结构与原版 Transformer 只差三处（§2.1、§3.1）",
                2, "§3.1 基线"))

y0 = 176
# ---------------- left: architecture ----------------
lw = 600
P.append(rect(60, y0, lw, 420, "#FFFFFF", LINE, 1.4, 14))
P.append(text(84, y0 + 36, "模型：Encoder 12 块 + Decoder 12 块，约 2.2 亿参数", 17, weight=700))

ex, dx, bw = 96, 360, 250
# encoder stack
P.append(rect(ex, y0 + 62, bw, 236, BLUE_LL, BLUE, 1.6, 12))
P.append(text(ex + 16, y0 + 86, "Encoder × 12", 15, weight=700, fill=BLUE))
P.append(box(ex + 18, y0 + 100, bw - 36, 52, "Self-Attention", 14, sub="全可见（双向）", sub_size=12))
P.append(box(ex + 18, y0 + 166, bw - 36, 52, "Feed-Forward", 14, sub="768 → 3072 → 768，ReLU", sub_size=12))
P.append(text(ex + 18, y0 + 246, "每个子层：简化 LayerNorm（只缩放、", 12, fill=MUTED))
P.append(text(ex + 18, y0 + 264, "无偏置）放在输入端，再加残差", 12, fill=MUTED))
P.append(text(ex + 18, y0 + 286, "输入 x：任务前缀 + 原文", 12.5, weight=600))
# decoder stack
P.append(rect(dx, y0 + 62, bw, 300, BLUE_LL, BLUE, 1.6, 12))
P.append(text(dx + 16, y0 + 86, "Decoder × 12", 15, weight=700, fill=BLUE))
P.append(box(dx + 18, y0 + 100, bw - 36, 52, "Self-Attention", 14, sub="因果掩码（只看左边）", sub_size=12))
P.append(box(dx + 18, y0 + 166, bw - 36, 52, "Cross-Attention", 14, sub="查询 Encoder 输出", sub_size=12))
P.append(box(dx + 18, y0 + 232, bw - 36, 52, "Feed-Forward", 14, sub="同 Encoder", sub_size=12))
P.append(text(dx + 18, y0 + 314, "输出层与输入 embedding", 12, fill=MUTED))
P.append(text(dx + 18, y0 + 332, "共享权重 → softmax", 12, fill=MUTED))
P.append(arrow(ex + bw, y0 + 192, dx + 16, y0 + 192, BLUE, 2))
P.append(text(84, y0 + 386, "d_{model} = 768 · d_{ff} = 3072 · 12 头 · d_{kv} = 64 · dropout 0.1", 14, weight=700))
P.append(text(84, y0 + 408, "两个栈各相当于一个 BERT_{BASE}，所以参数约是 BERT_{BASE} 的两倍", 12.5, fill=MUTED))

# ---------------- left bottom: 3 differences ----------------
dy = y0 + 440
P.append(rect(60, dy, lw, 234, ORANGE_LL, ORANGE, 1.5, 14))
P.append(text(84, dy + 34, "与原版 Transformer 的三处不同", 16, weight=700, fill=ORANGE))
diffs = [("LayerNorm 去掉偏置", "只做缩放，不加偏置项"),
         ("LayerNorm 移出残差路径", "放在每个子层的输入端（pre-norm）"),
         ("相对位置偏置", "每个“embedding”只是加到注意力 logit 上的一个标量；")]
for i, (k, v) in enumerate(diffs):
    y = dy + 58 + i * 40
    P.append(step_badge(98, y + 2, i + 1, ORANGE, 11))
    P.append(text(118, y + 8, k, 14, weight=700))
    P.append(text(310, y + 8, v, 12.5))
P.append(text(310, dy + 168, "32 个桶，按对数加宽到偏移 128，再远共用一个桶；", 12.5))
P.append(text(310, dy + 188, "各层共享，同一层内每个头各有一套。", 12.5))
P.append(text(84, dy + 220, "论文说这些改动与本文研究的因素正交，没有单独消融。", 12, fill=MUTED))

# ---------------- middle: training config ----------------
mx = 60 + lw + 20
mw = 440
P.append(rect(mx, y0, mw, 674, "#FFFFFF", LINE, 1.4, 14))
P.append(text(mx + 22, y0 + 36, "训练配置", 17, weight=700))
rows = [("预训练步数", "2^{19} = 524,288"),
        ("序列 × 批量", "512 × 128 条，打包后 ≈ 2^{16} token"),
        ("预训练总量", "2^{35} ≈ 34B token，不重复数据"),
        ("优化器", "AdaFactor"),
        ("学习率", "1/√max(n, k)，k = 10^{4}"),
        ("", "前 1 万步恒为 0.01，之后衰减"),
        ("微调", "2^{18} = 262,144 步，恒定 0.001"),
        ("选点", "每 5,000 步存一次，取验证集最好"),
        ("解码", "贪心"),
        ("词表", "SentencePiece 32,000"),
        ("", "C4 英 : 德 : 法 : 罗 = 10 : 1 : 1 : 1"),
        ("报告", "全部用验证集（§3.7 除外）")]
for i, (k, v) in enumerate(rows):
    y = y0 + 64 + i * 36
    if k:
        P.append(line(mx + 18, y - 6, mx + mw - 18, y - 6, PANEL2, 1))
    P.append(text(mx + 22, y + 16, k, 13.5, weight=700, fill=BLUE))
    P.append(text(mx + 130, y + 16, v, 13))

ty = y0 + 510
P.append(rect(mx + 16, ty, mw - 32, 160, BLUE_LL, "none", 0, 10))
P.append(text(mx + 32, ty + 28, "预训练量对比（§3.1.2）", 14, weight=700))
amt = [("T5 基线", 34, BLUE), ("BERT", 137, MUTED), ("RoBERTa", 2200, MUTED)]
import math
for i, (nm, v, col) in enumerate(amt):
    y = ty + 44 + i * 32
    wbar = 250 * math.log10(v) / math.log10(2200)
    P.append(text(mx + 32, y + 17, nm, 12.5, weight=700, fill=col))
    P.append(rect(mx + 110, y + 4, wbar, 18, col if col == BLUE else LINE, "none", 0, 4))
    P.append(text(mx + 116 + wbar, y + 18, f"≈{v:,}B" if v < 1000 else "≈2.2T", 12.5, weight=700, fill=col))
P.append(text(mx + 32, ty + 152, "对数刻度。基线刻意训得少，只为让上百组实验算得起", 11.5, fill=MUTED))

# ---------------- right: Table 1 ----------------
rx = mx + mw + 20
rw = W - 60 - rx
P.append(rect(rx, y0, rw, 674, BLUE_LL, BLUE, 1.5, 14))
P.append(text(rx + 22, y0 + 36, "基线表现（Table 1）", 17, weight=700, fill=BLUE))
P.append(text(rx + 22, y0 + 58, "10 次独立训练的均值 ± 标准差，验证集", 12.5, fill=MUTED))
P.append(text(rx + 22, y0 + 78, "灰 = 不预训练，直接在任务上训 2^{18} 步", 12.5, fill=MUTED))
t1 = [("GLUE", 83.28, 0.235, 66.22), ("CNNDM", 19.24, 0.065, 17.60), ("SQuAD", 80.88, 0.343, 50.31),
      ("SGLUE", 71.36, 0.416, 53.04), ("EnDe", 26.98, 0.112, 25.86), ("EnFr", 39.82, 0.090, 39.77),
      ("EnRo", 27.65, 0.108, 24.04)]
for i, (nm, b_, sd, nop) in enumerate(t1):
    y = y0 + 100 + i * 64
    P.append(text(rx + 22, y + 18, nm, 14, weight=700))
    P.append(text(rx + rw - 22, y + 18, f"{b_} ± {sd}", 13, weight=700, fill=BLUE, anchor="end"))
    full = rw - 44
    top = max(b_, nop) * 1.0
    scale = full / (100 if nm in ("GLUE", "SQuAD", "SGLUE") else 45)
    P.append(rect(rx + 22, y + 28, b_ * scale, 12, BLUE, "none", 0, 3))
    P.append(rect(rx + 22, y + 44, nop * scale, 8, FAINT, "none", 0, 3))
    P.append(text(rx + 26 + nop * scale, y + 52, f"{nop}", 11, fill=MUTED))
P.append(text(rx + 22, y0 + 566, ["CNNDM = ROUGE-2，SQuAD = EM，翻译 = BLEU。",
                                   "预训练在 SQuAD 上多出 30 分；只有大数据的",
                                   "EnFr 几乎不受益（39.82 vs 39.77）。",
                                   "多数任务标准差 < 基线分数的 1%。"], 12.5, lh=1.55))

P.append(footer(2))
render("02-baseline", "".join(P))
