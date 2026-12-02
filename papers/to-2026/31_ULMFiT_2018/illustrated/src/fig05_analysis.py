"""05 · 样本效率与稳定性：100 条标注 ≈ 从零训练用 10–100 倍数据；ULMFiT 不会越训越差"""
from lib import *

P = []
P.append(header("样本效率与稳定性：少量标注就够用，训久了也不忘",
                "低样本实验、分类器微调曲线与双向集成（§5，Figure 3–4）；中栏曲线按 Figure 4 趋势重绘，为示意",
                5, "分析"))

ly, lh_ = 178, 480
# ---------------- left: low-shot multipliers ----------------
lx, lw = 60, 600
P.append(rect(lx, ly, lw, lh_, "#FFFFFF", LINE, 1.2, 14))
P.append(text(lx + 24, ly + 38, "只用 100 条标注样本，相当于从零训练用多少数据", 19, weight=700))
P.append(text(lx + 24, ly + 64, "同一验证集错误率下的等效训练数据倍数（对数刻度）", 14, fill=MUTED))
import math
items = [("IMDb", "监督", 10, BLUE), ("IMDb", "半监督（+50k 无标注）", 100, ORANGE),
         ("AG", "监督", 20, BLUE), ("AG", "半监督（+100k 无标注）", 50, ORANGE)]
bx0, bmax = lx + 210, 300
for i, (ds, mode, v, col) in enumerate(items):
    y = ly + 100 + i * 62 + (14 if i >= 2 else 0)
    if i % 2 == 0:
        P.append(text(lx + 24, y + 40, ds, 17, weight=700))
    P.append(text(bx0 - 10, y + 22, mode, 13, anchor="end", fill=MUTED))
    w = bmax * math.log10(v) / 2
    P.append(rect(bx0, y + 4, w, 28, col, "none", 0, 6))
    P.append(text(bx0 + w + 10, y + 25, f"{v}×", 17, weight=800, fill=col))
P.append(rect(lx + 24, ly + 372, lw - 48, 86, PANEL, LINE, 1.2, 10))
P.append(text(lx + 42, ly + 400, ["监督 = LM 微调也只用这些有标签样本的文本；半监督 = 全部任务文本", "都可用于 LM 微调。TREC-6 文本短且少，两种设置结果相近，",
                                  "但都显著优于从零训练。"], 14, lh=1.5))

# ---------------- middle: fine-tuning curves (schematic) ----------------
mx, mw = 690, 460
P.append(rect(mx, ly, mw, lh_, "#FFFFFF", LINE, 1.2, 14))
P.append(text(mx + 24, ly + 38, "分类器微调过程中的验证误差", 19, weight=700))
P.append(text(mx + 24, ly + 64, "示意：Full 早早到底再回升；ULMFiT 一直稳", 14, fill=MUTED))
ax0, ay0, aw, ah = mx + 60, ly + 320, 370, 220
P.append(line(ax0, ay0, ax0 + aw, ay0, INK, 1.4))
P.append(line(ax0, ay0, ax0, ay0 - ah, INK, 1.4))
P.append(text(ax0 + aw, ay0 + 22, "epoch", 13, fill=MUTED, anchor="end"))
P.append(text(ax0 - 10, ay0 - ah + 10, "误差", 13, fill=MUTED, anchor="end"))
full, ulm = [], []
for k in range(0, 51):
    t = k / 50
    full.append((ax0 + aw * t, ay0 - ah * (0.30 + 0.55 * math.exp(-t * 25) + 0.35 * t)))
    ulm.append((ax0 + aw * t, ay0 - ah * (0.22 + 0.6 * math.exp(-t * 8))))
P.append(path("M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in full), MUTED, 2.6, dash="7 5"))
P.append(path("M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in ulm), ORANGE, 3))
P.append(text(ax0 + aw - 4, ay0 - ah * 0.68, "Full：过拟合 + 遗忘", 14, fill=MUTED, anchor="end", weight=700))
P.append(text(ax0 + aw - 4, ay0 - ah * 0.16, "ULMFiT", 14, fill=ORANGE, anchor="end", weight=700))
P.append(circle(full[3][0], full[3][1] + 0, 5, MUTED, MUTED))
P.append(line(full[3][0], full[3][1] + 6, full[3][0], ay0 - 28, MUTED, 1, dash="3 3"))
P.append(text(full[3][0] + 6, ay0 - 12, "IMDb 上第 1 个 epoch 后即达最低", 12, fill=MUTED))
P.append(rect(mx + 24, ly + 372, mw - 48, 86, ORANGE_LL, ORANGE, 1.2, 10))
P.append(text(mx + 42, ly + 400, ["Full 之后误差上升：开始过拟合，预训练知识丢失。", "ULMFiT 到很晚的 epoch 仍持平或继续下降，",
                                  "作者归功于学习率调度。"], 14, lh=1.5))

# ---------------- right: bidirectional ----------------
rx, rw = 1180, 360
P.append(rect(rx, ly, rw, lh_, BLUE_LL, BLUE, 1.5, 14))
P.append(text(rx + 24, ly + 38, "双向集成", 19, weight=700, fill=BLUE))
P.append(text(rx + 24, ly + 64, "前向 + 反向两个 LM 分类器取平均", 14, fill=MUTED))
P.append(box(rx + 30, ly + 92, 140, 56, "前向 LM", 15, fill="#FFFFFF", stroke=BLUE, sub="→ 分类器", sub_size=12))
P.append(box(rx + 190, ly + 92, 140, 56, "反向 LM", 15, fill="#FFFFFF", stroke=BLUE, sub="← 分类器", sub_size=12))
P.append(poly_arrow([(rx + 100, ly + 150), (rx + 100, ly + 172), (rx + 180, ly + 172), (rx + 180, ly + 190)], BLUE, 1.6))
P.append(poly_arrow([(rx + 260, ly + 150), (rx + 260, ly + 172), (rx + 180, ly + 172), (rx + 180, ly + 190)], BLUE, 1.6))
P.append(box(rx + 100, ly + 192, 160, 40, "平均预测", 15, fill=BLUE_L, stroke=BLUE, color=BLUE))
P.append(text(rx + 24, ly + 280, "IMDb 测试误差", 15, weight=700))
for i, (lab, v, col) in enumerate([("单向", 5.30, MUTED), ("双向", 4.58, ORANGE)]):
    y = ly + 300 + i * 48
    P.append(text(rx + 24, y + 24, lab, 14))
    w = 230 * v / 5.30
    P.append(rect(rx + 70, y + 4, w, 30, col if i else LINE, "none", 0, 6))
    P.append(text(rx + 78 + w, y + 25, f"{v:.2f}", 15, weight=700, fill=col))
P.append(text(rx + 24, ly + 430, ["代价是多训一个模型；", "各数据集普遍提升约 0.5–0.7。"], 14, lh=1.5))

# ---------------- bottom ----------------
cy = 682
cards = [("对比 Dai & Le (2015)", ["同样做 LM 微调，IMDb 误差 7.64；ULMFiT 为 4.6。", "差别在通用语料预训练 + 新的微调技巧"], BLUE),
         ("论文认为最受益的场景", ["非英语语言、尚无成熟架构的新任务、", "标注少但有一些无标注文本的任务"], ORANGE),
         ("留下的问题", ["蕴含、问答等交互更复杂的任务需要新的预训练", "与微调方式；LM 到底学到了什么仍待研究"], INK)]
cw = (W - 120 - 2 * 20) / 3
for i, (t, lines, col) in enumerate(cards):
    x = 60 + i * (cw + 20)
    P.append(rect(x, cy, cw, 150, PANEL, LINE, 1.2, 12))
    P.append(text(x + 22, cy + 36, t, 17, weight=700, fill=col))
    P.append(text(x + 22, cy + 72, lines, 15, lh=1.6))

P.append(footer(5))
render("05-sample-efficiency", "".join(P))
