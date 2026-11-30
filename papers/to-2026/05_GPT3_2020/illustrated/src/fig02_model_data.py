"""02 · 模型与数据：8 种规模（Table 2.1）、5 份语料的混合比例（Table 2.2）、Common Crawl 过滤（Appendix A）"""
import math
from lib import *

P = []
P.append(header("模型与数据：架构几乎不变，规模放大 100 倍以上",
                "8 个模型都训练 3000 亿 token；架构沿用 GPT-2，只把部分层换成稀疏注意力（Section 2.1–2.3, Table 2.1–2.2, Appendix A–D）",
                2, "模型与数据"))
P.append(legend(W - 60, 62))

# ======================= left: model sizes (Table 2.1) =======================
x1, y1, w1, h1 = 60, 172, 740, 670
P.append(rect(x1, y1, w1, h1, "#FFFFFF", LINE, 1.2, 12))
P.append(step_badge(x1 + 24, y1 + 30, 1))
P.append(text(x1 + 46, y1 + 36, "8 种规模，参数跨 3 个数量级（Table 2.1）", 17, weight=700))
models = [("Small", 0.125, 12, 768, "0.5M"), ("Medium", 0.35, 24, 1024, "0.5M"), ("Large", 0.76, 24, 1536, "0.5M"),
          ("XL", 1.3, 24, 2048, "1M"), ("2.7B", 2.7, 32, 2560, "1M"), ("6.7B", 6.7, 32, 4096, "2M"),
          ("13B", 13.0, 40, 5140, "2M"), ("175B", 175.0, 96, 12288, "3.2M")]
hy = y1 + 66
P.append(text(x1 + 24, hy + 16, "模型", 13, weight=700, fill=MUTED))
P.append(text(x1 + 130, hy + 16, "参数量（对数刻度）", 13, weight=700, fill=MUTED))
P.append(text(x1 + 520, hy + 16, "层数", 13, weight=700, fill=MUTED, anchor="end"))
P.append(text(x1 + 610, hy + 16, "d_{model}", 13, weight=700, fill=MUTED, anchor="end"))
P.append(text(x1 + 710, hy + 16, "batch", 13, weight=700, fill=MUTED, anchor="end"))
bx0, bw = x1 + 130, 300
lo, hi = math.log10(0.1), math.log10(200)
for i, (name, p, nl, dm, bs) in enumerate(models):
    y = hy + 36 + i * 52
    big = name == "175B"
    col, fill = (LM, LM_L) if big else (MUTED, PANEL2)
    w = bw * (math.log10(p) - lo) / (hi - lo)
    P.append(text(x1 + 24, y + 22, name, 15, weight=700, fill=LM if big else INK))
    P.append(rect(bx0, y + 4, w, 26, fill, col, 1.2, 4))
    lab = f"{p:g}B" if p >= 1 else f"{int(p * 1000)}M"
    P.append(text(bx0 + w + 8, y + 23, lab, 13, weight=700, fill=LM if big else INK))
    P.append(text(x1 + 520, y + 22, str(nl), 14, anchor="end", fill=LM if big else INK, weight=700 if big else 400))
    P.append(text(x1 + 610, y + 22, f"{dm:,}", 14, anchor="end", fill=LM if big else INK, weight=700 if big else 400))
    P.append(text(x1 + 710, y + 22, bs, 14, anchor="end", fill=LM if big else INK, weight=700 if big else 400))
P.append(line(x1 + 24, hy + 462, x1 + w1 - 24, hy + 462, LINE, 1))
P.append(text(x1 + 24, hy + 490, ["**架构**：与 GPT-2 相同（Pre-LN、修改过的初始化、字节级 BPE），",
                                  "层间交替使用稠密注意力和局部带状稀疏注意力（类似 Sparse Transformer）",
                                  "**上下文**：所有模型都是 2048 token（GPT-2 为 1024）；d_{ff} = 4 d_{model}",
                                  "**训练**：Adam（β_{2} = 0.95），余弦衰减，梯度裁剪 1.0，在 V100 集群上训练",
                                  "越大的模型用越大的 batch、越小的学习率（175B：0.6 × 10^{−4}）"], 13, lh=1.65))

# ======================= right-top: data mix (Table 2.2) =======================
x2, w2 = 820, 720
y2, h2 = 172, 330
P.append(rect(x2, y2, w2, h2, "#FFFFFF", LINE, 1.2, 12))
P.append(step_badge(x2 + 24, y2 + 30, 2))
P.append(text(x2 + 46, y2 + 36, "5 份语料：按质量而不是按大小采样（Table 2.2）", 17, weight=700))
data = [("Common Crawl（过滤后）", 410, 60, 0.44), ("WebText2", 19, 22, 2.9), ("Books1", 12, 8, 1.9),
        ("Books2", 55, 8, 0.43), ("Wikipedia", 3, 3, 3.4)]
P.append(text(x2 + 24, y2 + 74, "语料", 13, weight=700, fill=MUTED))
P.append(text(x2 + 290, y2 + 74, "token 数", 13, weight=700, fill=MUTED, anchor="end"))
P.append(text(x2 + 316, y2 + 74, "训练时的采样占比", 13, weight=700, fill=MUTED))
P.append(text(x2 + w2 - 24, y2 + 74, "过了几遍", 13, weight=700, fill=MUTED, anchor="end"))
for i, (name, tok, wt, ep) in enumerate(data):
    y = y2 + 88 + i * 40
    P.append(text(x2 + 24, y + 20, name, 14, weight=600))
    P.append(text(x2 + 290, y + 20, f"{tok} B", 14, anchor="end"))
    P.append(rect(x2 + 316, y + 6, 250 * wt / 60, 20, PANEL2, MUTED, 1.2, 3))
    P.append(text(x2 + 316 + 250 * wt / 60 + 8, y + 21, f"{wt}%", 13, weight=700))
    P.append(text(x2 + w2 - 24, y + 20, f"{ep}", 14, anchor="end", weight=700 if ep > 1 else 400,
                  fill=INK if ep > 1 else MUTED))
P.append(text(x2 + 24, y2 + 306, "WebText2、Books1、Wikipedia 被读了约 2–3 遍；Common Crawl 和 Books2 一遍都没读完。用一点过拟合换更高的数据质量。",
              12, fill=MUTED))

# ======================= right-bottom: Common Crawl filtering (Appendix A) =======================
y3, h3 = 520, 322
P.append(rect(x2, y3, w2, h3, "#FFFFFF", LINE, 1.2, 12))
P.append(step_badge(x2 + 24, y3 + 30, 3))
P.append(text(x2 + 46, y3 + 36, "Common Crawl 怎么洗干净（Section 2.2, Appendix A）", 17, weight=700))
steps = [("41 个月度分片", "2016–2019", "45TB 压缩文本"),
         ("质量分类器", "逻辑回归", "正例 WebText 等"),
         ("按分数重采样", "pareto(α=9)", "> 1 − score 则保留"),
         ("模糊去重", "MinHashLSH", "平均再减 10%"),
         ("570GB", "约 4000 亿", "BPE token")]
sw_, gap = 120, 17
for i, (a, b_, c) in enumerate(steps):
    sx = x2 + 24 + i * (sw_ + gap)
    last = i == len(steps) - 1
    P.append(box(sx, y3 + 66, sw_, 92, a, 14, fill=PANEL2, stroke=MUTED, sub=[b_, c], sub_size=12, weight=700))
    if i:
        P.append(arrow(sx - gap + 2, y3 + 112, sx - 3, y3 + 112, INK, 1.4))
P.append(text(x2 + 24, y3 + 196, ["分类器的作用：让留下来的网页“更像” WebText、维基百科和书籍；α = 9 让高分文档几乎全留，",
                                  "也随机放进少量低分文档，保留多样性。另外还把 WebText 从 Common Crawl 里去重。",
                                  "**算力**：175B 训练约 3,640 PF-days（3.14 × 10^{23} FLOPs，Table D.1），",
                                  "按 6 × 参数量 × token 数估算；GPT-2 1.5B 只有几十 PF-days。"], 13, lh=1.65))

P.append(footer(2))
render("02-model-and-data", "".join(P))
