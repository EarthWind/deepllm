"""05 · 以假乱真的新闻（Table 3.11–3.12）与数据污染分析（Section 4, Figure 4.2）"""
from lib import *

P = []
P.append(header("两个新问题：人分不出它写的新闻；考题可能早就在训练数据里",
                "左：约 80 位美国受试者 / 模型，判断约 200 词的新闻是人写还是机器写；右：用 13-gram 重叠找出可能泄露的测试题（Section 3.9.4, 4）",
                5, "生成质量与数据污染"))
P.append(legend(W - 60, 62, ("lm", "base")))

# ======================= left: human detection =======================
x1, y1, w1, h1 = 60, 172, 740, 670
P.append(rect(x1, y1, w1, h1, "#FFFFFF", LINE, 1.2, 12))
P.append(step_badge(x1 + 24, y1 + 30, 1))
P.append(text(x1 + 46, y1 + 36, "人能认出机器写的新闻吗？（Table 3.11）", 17, weight=700))
P.append(text(x1 + 24, y1 + 62, "给出真实新闻的标题和副标题，让模型写正文；横轴 = 判断正确的比例（不计“不知道”）", 13, fill=MUTED))
rows = [("对照：故意做差的模型", 86, True), ("Small 125M", 76, False), ("Medium 350M", 61, False),
        ("Large 760M", 68, False), ("XL 1.3B", 62, False), ("2.7B", 62, False), ("6.7B", 60, False),
        ("13B", 55, False), ("175B（GPT-3）", 52, False)]
px, pw = x1 + 230, 420
top = y1 + 100
for t in (40, 50, 60, 70, 80, 90):
    xx = px + pw * (t - 40) / 50
    P.append(line(xx, top - 6, xx, top + len(rows) * 44, "#EEF2F7", 1))
    P.append(text(xx, top + len(rows) * 44 + 18, f"{t}%", 11, fill=MUTED, anchor="middle"))
chance = px + pw * 10 / 50
P.append(line(chance, top - 10, chance, top + len(rows) * 44, INK, 1.6, dash="5 4"))
P.append(text(chance + 6, top - 14, "随机猜 = 50%", 12, fill=INK, weight=700))
for i, (n, v, ctrl) in enumerate(rows):
    y = top + i * 44
    big = n.startswith("175B")
    col, fill = (BLUE, BLUE_L) if big else (MUTED, PANEL2)
    if ctrl:
        fill = "#FFFFFF"
    P.append(text(x1 + 24, y + 22, n, 14, weight=700 if big or ctrl else 500, fill=BLUE if big else INK))
    w = pw * (v - 40) / 50
    P.append(rect(px, y + 6, w, 24, fill, col, 1.2, 4, dash="4 3" if ctrl else None))
    P.append(text(px + w + 8, y + 24, f"{v}%", 13, weight=700, fill=BLUE if big else INK))
P.append(text(x1 + 24, y1 + 560, ["模型越大，人越认不出来：175B 只有 52%，几乎等于抛硬币；",
                                  "换成约 500 词的长文（Table 3.12），结果还是 52%（对照组 88%）。",
                                  "最难认的一篇（Figure 3.14）只有 12% 的人判断对。"], 14, lh=1.6))

# ======================= right: contamination =======================
x2, w2 = 820, 720
P.append(rect(x2, y1, w2, h1, "#FFFFFF", LINE, 1.2, 12))
P.append(step_badge(x2 + 24, y1 + 30, 2))
P.append(text(x2 + 46, y1 + 36, "考题泄露了多少？（Section 4, Appendix C）", 17, weight=700))
flow = [("训练前想删掉", "所有测试集的", "13-gram 重叠"), ("代码有 bug", "只删掉一部分", "重训太贵"),
        ("事后补救", "为每个测试集做", "“干净子集”"), ("对比分数", "全集 vs 干净子集", "差多少")]
for i, (a, b_, c) in enumerate(flow):
    sx = x2 + 24 + i * 172
    bug = i == 1
    P.append(box(sx, y1 + 66, 152, 88, a, 14, fill="#FFFFFF" if bug else PANEL2, stroke=INK if bug else MUTED,
                 sub=[b_, c], sub_size=12, weight=700, dash="5 4" if bug else None))
    if i:
        P.append(arrow(sx - 18, y1 + 110, sx - 3, y1 + 110, INK, 1.4))
P.append(text(x2 + 24, y1 + 186, "被重点检查的几组，以及处理方式：", 14, weight=700))
cases = [("阅读理解", "QuAC / SQuAD2 / DROP 超 90% 被标记", "只有原文在训练集里，问答对不在", "照常报告"),
         ("PIQA", "29% 被标记，干净子集低 3 个点", "小 25 倍的模型也降，更像统计偏差", "标 *"),
         ("Winograd", "45% 被标记，低 2.6%；132 题确实在", "格式和评测时不同", "标 *"),
         ("LAMBADA", "有真实泄露", "干净子集差距在 0.5% 以内", "照常报告"),
         ("德译英", "25% 被标记，影响 1–2 BLEU", "都是单语新闻片段，不是句对", "照常报告"),
         ("维基语言建模、CBT", "几乎整个在训练集里", "无法得到干净子集", "不报告")]
for i, (name, a, b_, act) in enumerate(cases):
    y = y1 + 206 + i * 62
    P.append(line(x2 + 24, y - 6, x2 + w2 - 24, y - 6, "#EEF2F7", 1))
    P.append(text(x2 + 24, y + 18, name, 14, weight=700))
    P.append(text(x2 + 190, y + 16, a, 13, fill=INK))
    P.append(text(x2 + 190, y + 38, b_, 12, fill=MUTED))
    strong = act in ("标 *", "不报告")
    P.append(chip(x2 + w2 - 112, y + 6, 88, 30, act, "#FFFFFF" if not strong else PANEL2, INK if strong else LINE,
                  INK, 13, 700 if strong else 500))
P.append(text(x2 + 24, y1 + 590, ["结论：多数测试集即使重叠率很高，干净子集的分数也几乎不变；",
                                  "也正因为数据够多，175B 在训练集上几乎没有过拟合（Figure 4.1）。"], 13, fill=MUTED, lh=1.6))

P.append(footer(5))
render("05-news-and-contamination", "".join(P))
