"""01 · 方法总览：先固定结构逐项消融（§4），再把有效选择累加并放大数据与步数（§5）"""
from lib import *

P = []
P.append(header("方法总览：一次只动一个变量，再把有用的全部叠起来",
                "RoBERTa 不是新模型，而是一套实验流程：§4 在 BERT_{BASE} 上做受控对比，§5 在 BERT_{LARGE} 上累加并放大",
                1, "方法总览"))

# ---------------- why: three obstacles ----------------
y0 = 176
P.append(rect(60, y0, W - 120, 92, PANEL, LINE, 1.2, 12))
P.append(text(84, y0 + 32, "为什么要做复现（摘要与引言）：BERT 之后的新方法很难公平比较", 16.5, weight=700))
obst = [("训练很贵", "能调的超参数有限"), ("数据私有、大小不一", "收益可能只是数据更多"),
        ("超参数影响很大", "旧方法可能只是没调好")]
for i, (a, b_) in enumerate(obst):
    x = 84 + i * 480
    P.append(step_badge(x + 12, y0 + 64, i + 1, MUTED, 12))
    P.append(segs(x + 34, y0 + 70, [(a, INK, 700), ("  →  " + b_, MUTED, 400)], 15))

# ---------------- stage A: controlled ablations ----------------
ay = 292
P.append(rect(60, ay, 560, 430, "#FFFFFF", LINE, 1.4, 14))
P.append(tag(84, ay + 18, "§4 受控消融", INK, size=14))
P.append(text(84, ay + 68, "固定 BERT_{BASE}（12 层 · 768 维 · 1.1 亿参数）", 15, weight=700, fill=BLUE))
P.append(text(84, ay + 92, "数据固定为 BookCorpus + 维基（16GB），每次只换一个选择", 13, fill=MUTED))
abl = [("4.1", "掩码时机", "静态 → 动态", "02"),
       ("4.2", "输入格式 + NSP", "段对 + NSP → 整句、无 NSP", "03"),
       ("4.3", "批量大小", "256 → 2K → 8K（同等算力）", "04"),
       ("4.4", "文本编码", "30K 字符 BPE → 50K 字节 BPE", "04")]
for i, (sec, nm, ch, pg) in enumerate(abl):
    y = ay + 112 + i * 74
    P.append(rect(84, y, 512, 62, ORANGE_LL, ORANGE, 1.3, 10))
    P.append(text(102, y + 26, "§" + sec, 13, fill=ORANGE, weight=700))
    P.append(text(154, y + 26, nm, 16, weight=700))
    P.append(text(154, y + 49, ch, 13.5, fill=INK))
    P.append(text(580, y + 38, "见第 " + pg + " 页", 12, fill=MUTED, anchor="end"))

# arrow A -> B
P.append(arrow(626, ay + 215, 668, ay + 215, INK, 2.4))

# ---------------- stage B: recipe ----------------
bx = 676
P.append(rect(bx, ay, 330, 430, ORANGE_LL, ORANGE, 1.6, 14))
P.append(tag(bx + 22, ay + 18, "§5 RoBERTa 配方", ORANGE, size=14))
P.append(text(bx + 22, ay + 68, "四项改进一起用", 16, weight=700, fill=ORANGE))
recipe = ["动态掩码", "FULL-SENTENCES，去掉 NSP", "8K 大批量（lr、β_{2} 重调）", "50K byte-level BPE"]
for i, r in enumerate(recipe):
    y = ay + 92 + i * 46
    P.append(circle(bx + 34, y + 15, 6, ORANGE, ORANGE))
    P.append(text(bx + 50, y + 21, r, 15))
P.append(line(bx + 22, ay + 290, bx + 308, ay + 290, ORANGE_L, 2))
P.append(text(bx + 22, ay + 320, "另外两个此前被低估的因素", 14, weight=700))
P.append(text(bx + 22, ay + 348, ["① 预训练数据有多少", "② 在数据上训练多少遍"], 14.5, lh=1.6))
P.append(text(bx + 22, ay + 408, "结构与 MLM 目标仍与 BERT 相同", 13, fill=BLUE, weight=700))

P.append(arrow(bx + 336, ay + 215, bx + 378, ay + 215, INK, 2.4))

# ---------------- stage C: scale up ----------------
cx = 1062
P.append(rect(cx, ay, W - 60 - cx, 430, "#FFFFFF", LINE, 1.4, 14))
P.append(tag(cx + 22, ay + 18, "§5 放大到 BERT_{LARGE}", BLUE, size=14))
P.append(text(cx + 22, ay + 68, "24 层 · 1024 维 · 3.55 亿参数，批量 8K", 14.5, weight=700, fill=BLUE))
steps_ = [("16GB", "100K 步", "书 + 维基，与 BERT 可比"),
          ("160GB", "100K 步", "+ CC-News、OpenWebText、Stories"),
          ("160GB", "300K 步", "训得更久"),
          ("160GB", "500K 步", "最终模型，仍未过拟合")]
for i, (d, s_, note) in enumerate(steps_):
    y = ay + 92 + i * 78
    t = i / 3
    P.append(rect(cx + 22, y, 120, 56, mix(ORANGE_LL, ORANGE_L, t), ORANGE, 1.2, 8))
    P.append(ctext(cx + 82, y + 18, d, 15, fill=ORANGE, weight=700))
    P.append(ctext(cx + 82, y + 40, s_, 13, fill=INK))
    P.append(text(cx + 158, y + 34, note, 13.5))
    if i:
        P.append(arrow(cx + 82, y - 20, cx + 82, y - 2, MUTED, 1.6))
P.append(text(cx + 22, ay + 412, "每一行都叠加上一行的改动（Table 4）", 12.5, fill=MUTED))

# ---------------- bottom: protocol ----------------
cy = 744
P.append(rect(60, cy, W - 120, 108, PANEL, LINE, 1.2, 12))
P.append(text(84, cy + 32, "实验怎么做才算公平", 16, weight=700))
P.append(text(84, cy + 62, ["在 FAIRSEQ 中重新实现 BERT，混合精度，DGX-1（每台 8 × 32GB V100）；只用满长 512 的序列，不像 BERT 那样前 90% 步用短序列。",
                            "§4 报告开发集结果，取 5 个随机种子的中位数；每种设置单独调峰值学习率和 warmup。评测：GLUE、SQuAD 1.1/2.0、RACE。"],
              13.5, lh=1.6))

P.append(footer(1))
render("01-method-overview", "".join(P))
