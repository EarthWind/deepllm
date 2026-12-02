"""01 · 方法总览：三阶段迁移，每一步解决一种分布变化"""
from lib import *

P = []
P.append(header("方法总览：先学语言，再学领域，最后学标签",
                "同一个 3 层 AWD-LSTM 依次在三种数据上训练；只有分类头从零初始化（Section 3，Figure 1）",
                1, "方法总览"))

stages = [
    ("① 通用 LM 预训练", "§3.1 · 只做一次，可反复复用", BLUE, BLUE_LL,
     "WikiText-103", ["28,595 篇 Wikipedia 文章", "约 1.03 亿词，无标签"],
     "预测下一个词", "p_{wiki}(x)",
     ["学通用的词法、句法、语义", "与长程依赖；最耗时，但只训一次"]),
    ("② 目标任务 LM 微调", "§3.2 · 适应领域的“口音”", BLUE, BLUE_LL,
     "目标任务文本", ["例如 IMDb 影评；", "不需要标签"],
     "仍预测下一个词", "p_{target}(x)",
     ["新技巧：判别式微调（Discr）", "+ 倾斜三角学习率（STLR）"]),
    ("③ 目标分类器微调", "§3.3 · 最关键也最易翻车", ORANGE, ORANGE_LL,
     "目标文本 + 类别标签", ["5.5k（TREC-6）", "～ 650k（Yelp-full）"],
     "分类交叉熵", "p_{target}(y | x)",
     ["Concat Pooling + 2 个线性块；", "渐进解冻 + Discr + STLR"]),
]
pw, ph, gap = 450, 470, 45
for i, (title, sub, col, fill, data, dsub, obj, dist, tricks) in enumerate(stages):
    x, y = 60 + i * (pw + gap), 178
    cx = x + pw / 2
    P.append(rect(x, y, pw, ph, fill, col, 1.6, 14))
    P.append(text(x + 24, y + 38, title, 20, weight=700, fill=col))
    P.append(text(x + 24, y + 64, sub, 14, fill=MUTED))
    P.append(box(x + 30, y + 86, pw - 60, 74, data, 17, fill="#FFFFFF", stroke=col, sub=dsub, sub_size=13))
    # mini stack
    sx, sw_ = x + 110, pw - 220
    head = "分类头" if i == 2 else "Softmax（词表）"
    P.append(box(sx, y + 186, sw_, 36, head, 14, fill=ORANGE_L if i == 2 else BLUE_L,
                 stroke=ORANGE if i == 2 else BLUE, color=ORANGE if i == 2 else BLUE))
    P.append(box(sx, y + 228, sw_, 68, "AWD-LSTM × 3 层", 16, fill="#FFFFFF", stroke=INK,
                 sub="嵌入 400 · 隐层 1150", sub_size=13))
    if i == 2:
        P.append(text(sx + sw_ + 12, y + 210, "新参数", 13, fill=ORANGE, weight=700))
    P.append(text(sx + sw_ + 12, y + 266, "继承" if i else "随机初始化", 13, fill=BLUE if i else MUTED, weight=700))
    P.append(rect(x + 30, y + 314, pw - 60, 56, "#FFFFFF", LINE, 1.2, 10))
    P.append(text(x + 48, y + 338, "目标：" + obj, 15, weight=600))
    P.append(text(x + pw - 48, y + 340, dist, 18, family=MATH, fill=col, weight=600, anchor="end"))
    P.append(text(x + 30, y + 400, tricks, 15, lh=1.6))
    if i:
        P.append(arrow(x - gap + 6, y + 262, x - 6, y + 262, INK, 2.6))

# bottom: universality criteria
cy = 690
P.append(text(60, cy, "为什么叫“Universal”：论文给出的 4 条实用标准", 17, weight=700))
crit = [("跨任务通用", "文档长短、数量、标签类型都不同"),
        ("一套结构一套流程", "同一个 3 层 LSTM，只调 dropout"),
        ("无需特征工程", "不做定制特征或复杂预处理"),
        ("无需额外数据", "不要额外的领域文档或标签")]
cw = (W - 120 - 3 * 20) / 4
for i, (a, b_) in enumerate(crit):
    x = 60 + i * (cw + 20)
    P.append(rect(x, cy + 18, cw, 104, PANEL, LINE, 1.2, 12))
    P.append(step_badge(x + 30, cy + 52, i + 1, BLUE))
    P.append(text(x + 54, cy + 58, a, 17, weight=700))
    P.append(text(x + 24, cy + 96, b_, 14, fill=MUTED))

P.append(footer(1))
render("01-method-overview", "".join(P))
