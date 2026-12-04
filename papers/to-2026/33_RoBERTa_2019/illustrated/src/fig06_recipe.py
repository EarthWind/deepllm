"""06 · 最终配方与微调设置（附录表 9、表 10，§5.1–5.3）"""
from lib import *

P = []
P.append(header("最终配方与微调：预训练超参数一张表，下游任务各有小改动",
                "左：预训练超参数（附录 Table 9）；中：微调超参数（Table 10）；右：各基准的任务专用处理（§5.1–5.3）",
                6, "配方与微调"))

y0 = 176
ph = 576
# ---------------- left: Table 9 ----------------
lw = 500
P.append(rect(60, y0, lw, ph, "#FFFFFF", LINE, 1.4, 14))
P.append(text(84, y0 + 36, "① 预训练（Table 9）", 18, weight=700))
cols = [84, 330, 450]
P.append(text(cols[1], y0 + 72, "LARGE", 14, weight=700, fill=BLUE))
P.append(text(cols[2], y0 + 72, "BASE", 14, weight=700, fill=BLUE))
rows = [("层数 / 隐藏维度", "24 / 1024", "12 / 768", 0), ("FFN / 头数 × 头维", "4096 / 16×64", "3072 / 12×64", 0),
        ("Dropout / 注意力 Dropout", "0.1 / 0.1", "0.1 / 0.1", 0),
        ("批量（序列）", "8K", "8K", 1), ("最多步数", "500K", "500K", 1),
        ("峰值学习率", "4e-4", "6e-4", 1), ("Warmup 步数", "30K", "24K", 1), ("学习率衰减", "线性", "线性", 0),
        ("Adam β_{1} / β_{2}", "0.9 / 0.98", "0.9 / 0.98", 1), ("Adam ε", "1e-6", "1e-6", 0),
        ("Weight decay", "0.01", "0.01", 0), ("梯度裁剪", "不裁剪", "不裁剪", 0)]
for i, (k, a, b_, hi) in enumerate(rows):
    y = y0 + 86 + i * 38
    if i % 2 == 0:
        P.append(rect(72, y, lw - 24, 36, PANEL, "none", 0, 6))
    P.append(text(cols[0], y + 24, k, 13.5, weight=600))
    P.append(text(cols[1], y + 24, a, 14, weight=700 if hi else 400, fill=ORANGE if hi else INK))
    P.append(text(cols[2], y + 24, b_, 14, weight=700 if hi else 400, fill=ORANGE if hi else INK))
P.append(text(84, y0 + 556, "橙 = 与 BERT 原配方（256 × 1M、lr 1e-4、warmup 10K、β_{2} 0.999）不同", 12, fill=MUTED))

# ---------------- middle: Table 10 ----------------
mx = 60 + lw + 20
mw = 420
P.append(rect(mx, y0, mw, ph, BLUE_LL, BLUE, 1.5, 14))
P.append(text(mx + 22, y0 + 36, "② 微调（Table 10，LARGE）", 18, weight=700, fill=BLUE))
mc = [mx + 22, mx + 160, mx + 240, mx + 320]
for c, h in zip(mc[1:], ["RACE", "SQuAD", "GLUE"]):
    P.append(text(c, y0 + 72, h, 14, weight=700, fill=BLUE))
ft = [("学习率", "1e-5", "1.5e-5", "{1,2,3}e-5"), ("批量", "16", "48", "{16, 32}"),
      ("Weight decay", "0.1", "0.01", "0.1"), ("最多轮数", "4", "2", "10"),
      ("Warmup 比例", "0.06", "0.06", "0.06"), ("学习率衰减", "线性", "线性", "线性")]
for i, r in enumerate(ft):
    y = y0 + 86 + i * 40
    P.append(rect(mx + 12, y, mw - 24, 36, "#FFFFFF", "none", 0, 6))
    for c, v in zip(mc, r):
        P.append(text(c, y + 24, v, 13.5, weight=600 if c == mc[0] else 400))
P.append(text(mx + 22, y0 + 354, "GLUE 的做法（§5.1）", 15, weight=700))
P.append(text(mx + 22, y0 + 384, ["· 单任务微调，小网格搜索；10 轮 + 按开发集早停",
                                  "· 开发集报告 5 个种子的中位数，不集成",
                                  "· 测试集：每任务集成 5–7 个模型",
                                  "· RTE、STS、MRPC 从 MNLI 微调模型起步",
                                  "· 所有超参数选择都按 5 个种子的中位数"], 13, lh=1.68))

# ---------------- right: task-specific ----------------
rx = mx + mw + 20
rw = W - 60 - rx
P.append(rect(rx, y0, rw, ph, ORANGE_LL, ORANGE, 1.5, 14))
P.append(text(rx + 22, y0 + 36, "③ 各基准的专门处理", 18, weight=700, fill=ORANGE))
items = [("QNLI（仅测试集）", ["沿用榜上做法：改成成对排序，", "开发集仍用纯分类，便于与 BERT 比"]),
         ("WNLI", ["改用 SuperGLUE 格式 + margin ranking；", "spaCy 抽候选名词短语，只能用正例"]),
         ("SQuAD 2.0", ["另加“能否回答”二分类头，与片段损失", "相加联合训练；只用 SQuAD 自己的数据"]),
         ("RACE（四选一）", ["每个选项与问题、文章拼成一条序列，", "[CLS] 接全连接层打分；问答对截到 128"])]
for i, (nm, lines_) in enumerate(items):
    y = y0 + 64 + i * 124
    P.append(rect(rx + 16, y, rw - 32, 110, "#FFFFFF", LINE, 1.2, 10))
    P.append(text(rx + 34, y + 30, nm, 15.5, weight=700, fill=ORANGE))
    P.append(text(rx + 34, y + 60, lines_, 13, lh=1.6))

# ---------------- bottom ----------------
cy = 772
P.append(rect(60, cy, W - 120, 82, PANEL, LINE, 1.2, 12))
P.append(text(84, cy + 32, "和同期方法比，RoBERTa 的微调反而更简单", 16, weight=700))
P.append(text(84, cy + 60, "GLUE 不用多任务微调；SQuAD 不加外部问答数据、所有层同一学习率（XLNet 用了分层学习率）。分数主要来自预训练配方本身。",
              13.5))

P.append(footer(6))
render("06-recipe-and-finetuning", "".join(P))
