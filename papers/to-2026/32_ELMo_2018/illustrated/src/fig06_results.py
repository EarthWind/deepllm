"""06 · 关键结果：6 个任务的测试集结果（Table 1）与相对误差下降"""
from lib import *

P = []
P.append(header("关键结果：六个任务，加上 ELMo 全部刷新最好成绩",
                "测试集，越高越好；空心 = 论文自己的基线，实心 = 基线 + ELMo，竖线 = 此前最佳单模型（Table 1）",
                6, "实验结果"))

data = [  # name, task/metric, prev, base, elmo, rel
    ("SQuAD", "阅读理解 · F1", 84.4, 81.1, 85.8, 24.9),
    ("SNLI", "文本蕴含 · 准确率", 88.6, 88.0, 88.7, 5.8),
    ("SRL", "语义角色标注 · F1", 81.7, 81.4, 84.6, 17.2),
    ("Coref", "指代消解 · 平均 F1", 67.2, 67.2, 70.4, 9.8),
    ("NER", "命名实体 · F1", 91.93, 90.15, 92.22, 21.0),
    ("SST-5", "细粒度情感 · 准确率", 53.7, 51.4, 54.7, 6.8),
]

ly, lh_ = 178, 520
lx, lw = 60, 900
P.append(rect(lx, ly, lw, lh_, "#FFFFFF", LINE, 1.4, 14))
P.append(text(lx + 24, ly + 38, "基线 → 基线 + ELMo（各行独立刻度：基线 −1 到 ELMo +1）", 17, weight=700))
bx0, bw = lx + 250, 470
fmt = lambda v: f"{v:.2f}" if round(v, 1) != v else f"{v:.1f}"
for i, (nm, task, prev, base, el, rel) in enumerate(data):
    y = ly + 92 + i * 68
    lo, hi = base - 1, el + 1
    X = lambda v: bx0 + bw * (v - lo) / (hi - lo)
    P.append(text(lx + 24, y + 6, nm, 17, weight=700))
    P.append(text(lx + 24, y + 30, task, 13, fill=MUTED))
    P.append(line(bx0, y + 4, bx0 + bw, y + 4, LINE, 6))
    P.append(line(X(base), y + 4, X(el), y + 4, BLUE, 6))
    xp = X(prev)
    P.append(line(xp, y - 12, xp, y + 20, INK, 2, dash="3 2"))
    P.append(text(xp, y + 36, f"此前 {fmt(prev)}", 11, fill=INK, anchor="middle"))
    P.append(circle(X(base), y + 4, 9, "#FFFFFF", MUTED, 2.4))
    P.append(circle(X(el), y + 4, 9, BLUE, BLUE, 2))
    P.append(text(X(base), y - 14, fmt(base), 13, anchor="middle", fill=MUTED, weight=600))
    P.append(text(X(el), y - 14, fmt(el), 14, anchor="middle", fill=BLUE, weight=700))
    P.append(text(bx0 + bw + 26, y + 9, f"+{el - base:.2f}".rstrip("0").rstrip("."), 15, fill=BLUE, weight=700))
P.append(text(lx + 24, ly + 506, "NER、SNLI、SST-5 为 5 个随机种子的平均（标准差 ±0.10 / ±0.17 / ±0.5）。", 13, fill=MUTED))

# right: relative error reduction
rx, rw = 990, 550
P.append(rect(rx, ly, rw, lh_, BLUE_LL, BLUE, 1.5, 14))
P.append(text(rx + 24, ly + 38, "相对误差下降 =（ELMo − 基线）/（100 − 基线）", 16, weight=700, fill=BLUE))
cx0, cmax = rx + 110, 330
for i, (nm, task, prev, base, el, rel) in enumerate(data):
    y = ly + 92 + i * 68
    P.append(text(cx0 - 14, y + 10, nm, 16, anchor="end", weight=600))
    w = cmax * rel / 26
    P.append(rect(cx0, y - 12, w, 30, BLUE if rel >= 15 else mix(BLUE, "#FFFFFF", 0.5), "none", 0, 6))
    P.append(text(cx0 + w + 10, y + 10, f"{rel:g}%", 16, weight=800, fill=BLUE if rel >= 15 else INK))
P.append(text(rx + 24, ly + 490, "正文概括为“相对误差下降 6–20%”；按 Table 1，SQuAD 实为 24.9%。", 13, fill=INK))

# bottom takeaway
cy = 726
P.append(rect(60, cy, W - 120, 124, PANEL, LINE, 1.2, 12))
P.append(text(84, cy + 36, "怎么读这页", 17, weight=700))
P.append(text(84, cy + 70, ["六个基线结构完全不同（注意力、8 层 biLSTM、span 聚类、CRF、双注意力分类），ELMo 都只是拼进去。SQuAD 上它带来 +4.7，",
                             "同类模型加 CoVe 只有 +1.8；集成后 SQuAD F1 87.4、SNLI 89.3，均为当时最好。提升最小的是 SNLI（ESIM 基线已接近天花板）。"],
              15, lh=1.6))

P.append(footer(6))
render("06-key-results", "".join(P))
