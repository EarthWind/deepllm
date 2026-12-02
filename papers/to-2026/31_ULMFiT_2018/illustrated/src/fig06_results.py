"""06 · 关键结果：6 个数据集测试错误率（Table 2–3）与相对误差下降"""
from lib import *

P = []
P.append(header("关键结果：6 个文本分类数据集全部低于此前最佳",
                "测试错误率（%），越低越好；空心 = 此前最佳，实心 = ULMFiT（Table 2–3）。右图为相对误差下降",
                6, "实验结果"))

data = [  # name, task, prev_best, prev_name, ulmfit
    ("IMDb", "情感 · 2 类 · 25k", 5.9, "oh-LSTM / Virtual", 4.6),
    ("TREC-6", "问题 · 6 类 · 5.5k", 3.9, "LSTM-CNN", 3.6),
    ("AG", "主题 · 4 类 · 120k", 6.57, "CNN (J&Z 2016)", 5.01),
    ("DBpedia", "主题 · 14 类 · 560k", 0.84, "CNN (J&Z 2016)", 0.80),
    ("Yelp-bi", "情感 · 2 类 · 560k", 2.64, "DPCNN", 2.16),
    ("Yelp-full", "情感 · 5 类 · 650k", 30.58, "DPCNN", 29.98),
]

ly, lh_ = 178, 520
lx, lw = 60, 900
P.append(rect(lx, ly, lw, lh_, "#FFFFFF", LINE, 1.2, 14))
P.append(text(lx + 24, ly + 38, "此前最佳 → ULMFiT（各行独立刻度：从 0 到该数据集此前最佳）", 17, weight=700))
bx0, bw = lx + 250, 470
for i, (nm, task, prev, pn, u) in enumerate(data):
    y = ly + 90 + i * 70
    P.append(text(lx + 24, y + 6, nm, 17, weight=700))
    P.append(text(lx + 24, y + 30, task, 13, fill=MUTED))
    P.append(line(bx0, y + 4, bx0 + bw, y + 4, LINE, 6))
    xu = bx0 + bw * u / prev
    xp = bx0 + bw
    P.append(line(xu, y + 4, xp, y + 4, ORANGE, 6))
    P.append(circle(xp, y + 4, 9, "#FFFFFF", MUTED, 2.4))
    P.append(circle(xu, y + 4, 9, ORANGE, ORANGE, 2))
    P.append(text(xu, y - 14, f"{u:.2f}" if u < 1 else f"{u:g}", 14, anchor="middle", fill=ORANGE, weight=700))
    P.append(text(xp + 18, y + 9, f"{prev:g}", 14, fill=MUTED, weight=600))
    P.append(text(xp + 18, y + 30, pn, 12, fill=FAINT))
P.append(text(lx + 24, ly + 506, "IMDb 另见：CoVe 8.2、Dai & Le LM 微调 7.64；TREC-6 测试集仅 500 条，提升不显著。", 13, fill=MUTED))

# right: relative error reduction
rx, rw = 990, 550
P.append(rect(rx, ly, rw, lh_, ORANGE_LL, ORANGE, 1.5, 14))
P.append(text(rx + 24, ly + 38, "相对误差下降 =（此前最佳 − ULMFiT）/ 此前最佳", 16, weight=700, fill=ORANGE))
cx0, cmax = rx + 140, 300
for i, (nm, task, prev, pn, u) in enumerate(data):
    y = ly + 90 + i * 70
    r = (prev - u) / prev * 100
    P.append(text(cx0 - 14, y + 10, nm, 16, anchor="end", weight=600))
    w = cmax * r / 25
    P.append(rect(cx0, y - 12, w, 30, ORANGE if r >= 18 else mix(ORANGE, "#FFFFFF", 0.45), "none", 0, 6))
    P.append(text(cx0 + w + 10, y + 10, f"{r:.1f}%", 16, weight=800, fill=ORANGE if r >= 18 else INK))
P.append(text(rx + 24, ly + 490, ["IMDb、AG、Yelp-bi 下降 18–24%；对比 CoVe，IMDb 误差降 43.9%。"], 13, fill=INK))

# bottom takeaway
cy = 726
P.append(rect(60, cy, W - 120, 124, PANEL, LINE, 1.2, 12))
P.append(text(84, cy + 36, "怎么读这页", 17, weight=700))
P.append(text(84, cy + 70, ["对手是各自数据集上精心设计的模型（多种注意力、复杂嵌入、深层 CNN）；ULMFiT 只用一个带 dropout 的普通 3 层 LSTM，",
                             "所有任务共享同一套超参（在 IMDb 验证集上调）。论文指出，其预训练数据比 CoVe 所用的 700 万句对翻译数据少两个数量级以上，仍在两个数据集上都胜出。"],
              15, lh=1.6))

P.append(footer(6))
render("06-key-results", "".join(P))
