"""01 · Text-to-text：所有任务都写成“文本进、文本出”（§2.4，Figure 1）"""
from lib import *

P = []
P.append(header("Text-to-text：翻译、分类、回归、摘要，全部写成“文本进、文本出”",
                "加一个任务前缀，把输入和答案都变成字符串；同一个模型、同一个损失、同一种解码（§2.4，Figure 1）",
                1, "§2.4 输入输出格式"))

y0 = 176
# ---------------- left: examples ----------------
lw = 960
P.append(rect(60, y0, lw, 470, "#FFFFFF", LINE, 1.4, 14))
P.append(text(84, y0 + 36, "论文里的五个例子（输入 → 训练目标）", 18, weight=700))
P.append(text(84, y0 + 60, "橙色 = 任务前缀；前缀措辞本身算超参数，论文发现换个说法影响不大", 13, fill=MUTED))

ex = [("翻译", [("translate English to German: ", True), ("That is good.", False)], "Das ist gut."),
      ("CoLA 语法可接受性", [("cola sentence: ", True), ("The course is jumping well.", False)], "not acceptable"),
      ("MNLI 推理", [("mnli premise: ", True), ("I hate pigeons. ", False), ("hypothesis: ", True),
                   ("My feelings …", False)], "entailment"),
      ("STS-B 相似度（回归）", [("stsb sentence1: ", True), ("The rhino grazed … ", False),
                          ("sentence2: ", True), ("A rhino is …", False)], "3.8"),
      ("CNN/DM 摘要", [("summarize: ", True), ("state authorities dispatched emergency crews …", False)],
       "six people hospitalized after a storm in attala county.")]
mx = 560  # model column
for i, (task, segs_, tgt) in enumerate(ex):
    y = y0 + 86 + i * 74
    P.append(text(84, y + 14, task, 13, fill=MUTED, weight=700))
    P.append(rect(84, y + 22, 450, 40, PANEL, LINE, 1.2, 8))
    parts = [(s, ORANGE if pre else INK, 700 if pre else 400) for s, pre in segs_]
    P.append(segs(96, y + 47, parts, 12.5, family=MONO))
    P.append(arrow(538, y + 42, mx - 6, y + 42, MUTED, 1.6))
    P.append(arrow(mx + 92, y + 42, mx + 116, y + 42, MUTED, 1.6))
    P.append(rect(mx + 120, y + 22, 60 + lw - 24 - mx - 120, 40, ORANGE_LL, ORANGE, 1.3, 8))
    if len(tgt) > 40:
        P.append(text(mx + 132, y + 38, ['"six people hospitalized after', ' a storm in attala county."'], 11.5,
                      family=MONO, fill=ORANGE, weight=700, lh=1.25))
    else:
        P.append(text(mx + 132, y + 47, f'"{tgt}"', 12.5, family=MONO, fill=ORANGE, weight=700))
# model box spanning all rows
P.append(rect(mx, y0 + 100, 88, 5 * 74 - 22, BLUE_LL, BLUE, 2, 12))
P.append(ctext(mx + 44, y0 + 100 + (5 * 74 - 22) / 2, ["T5", "", "同一个", "Encoder–", "Decoder"], 15,
               fill=BLUE, weight=700, lh=1.25))

# ---------------- left bottom: what is shared ----------------
by = y0 + 490
P.append(rect(60, by, lw, 184, BLUE_LL, BLUE, 1.5, 14))
P.append(text(84, by + 34, "统一之后，五样东西对所有任务都一样", 17, weight=700, fill=BLUE))
same = [("模型", "同一套 Transformer 参数结构"), ("损失", "最大似然 + teacher forcing，交叉熵"),
        ("超参数", "同一套训练配置"), ("解码", "贪心解码（最终模型摘要/翻译用 beam）"), ("评测", "输出字符串与参考比对")]
for i, (k, v) in enumerate(same):
    x = 84 + (i % 3) * 306
    y = by + 60 + (i // 3) * 56
    P.append(rect(x, y, 294, 44, "#FFFFFF", BLUE_L, 1.2, 8))
    P.append(text(x + 14, y + 28, k, 14, weight=700, fill=BLUE))
    P.append(text(x + 74, y + 28, v, 12.5))
P.append(text(84 + 2 * 306 + 6, by + 144, "→ 才能在同一坐标系里", 13, fill=BLUE, weight=700))
P.append(text(84 + 2 * 306 + 6, by + 164, "    比较各种迁移学习方法", 13, fill=BLUE, weight=700))

# ---------------- right: special cases ----------------
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(rect(rx, y0, rw, 674, "#FFFFFF", LINE, 1.4, 14))
P.append(text(rx + 22, y0 + 36, "不太“像文本”的任务怎么改写", 18, weight=700))
cases = [
    ("分类：输出标签词", ["目标就是 “entailment” 这样的词。",
                    "若模型输出不在标签集里（如 “hamburger”），",
                    "一律算错；论文称训练好的模型从未出现过。"]),
    ("STS-B 回归 → 21 类", ["1–5 分大多按 0.2 递增标注，",
                          "于是把分数四舍五入到 0.2，再写成字符串：",
                          "2.57 → “2.6”。等于 21 类分类。"]),
    ("Winograd：预测指代对象", ["把有歧义的代词用星号标出来：",
                            "… a permit because *they* feared violence.",
                            "目标是名词短语 “The city councilmen”。"]),
    ("WSC 只用正例训练", ["只训练 True 样本（False 样本不知道正确名词），",
                       "约少一半训练数据，另加 DPR 约 1000 条补上。",
                       "WNLI 与 WSC 重叠，从不训练、不报开发集。"]),
    ("基准当成一个任务", ["微调时把 GLUE 各子集拼成一个数据集，",
                       "SuperGLUE 同理（仅 §3.7 最终模型才逐任务微调）。"]),
]
yy = y0 + 64
for i, (k, lines) in enumerate(cases):
    P.append(step_badge(rx + 34, yy + 14, i + 1, ORANGE, 12))
    P.append(text(rx + 56, yy + 20, k, 15, weight=700, fill=ORANGE))
    P.append(text(rx + 56, yy + 46, lines, 12.5, lh=1.5, family=FONT))
    yy += 46 + 19 * len(lines) + 22

P.append(footer(1))
render("01-text-to-text", "".join(P))
