"""06 · 局限与影响：对齐到谁、仍会犯的错、后续路线（Section 4.3, 5）"""
from lib import *

P = []
P.append(header("局限与影响：到底对齐到了谁",
                "左：行为由哪些人决定（Section 5.2）；中：仍会犯的错（Section 4.3, 5.3）；右：它在路线中的位置", 6, "局限与影响"))
P.append(legend(W - 60, 62))
y1, h1 = 172, 670
P.append(panel(60, y1, 520, h1, "四层影响，叠成“人类偏好”（5.2）", 1))
who = [("标注员", ["约 40 人，多在美国或东南亚，", "以说英语为主；彼此一致约 73%"], HF, HF_LL), ("研究者", ["写标注规范，在群里回答边界问题"], HF, HF_LL),
       ("OpenAI 的客户", ["prompt 决定训练分布；", "客户想要的不一定是终端用户想要的"], MUTED, PANEL2), ("候补名单", ["早期用户从 OpenAI 员工的圈子", "扩散出来，不代表所有人"], MUTED, PANEL2)]
for i, (k, v, col, fill) in enumerate(who):
    y = y1 + 62 + i * 106
    P.append(rect(84, y, 472, 84, fill, col, 1.4, 10))
    P.append(text(104, y + 48, k, 17, weight=800, fill=HF if col == HF else INK))
    P.append(text(250, y + (34 if len(v) > 1 else 48), v, 14, lh=1.6))
    P.append(ctext(320, y + 95, "+", 18, weight=700) if i < 3 else arrow(320, y + 86, 320, y + 107, INK, 1.8))
P.append(box(84, y1 + 490, 472, 60, "InstructGPT 的行为", 18, POL_LL, POL, 2.2, color=POL))
P.append(text(84, y1 + 584, ["论文：不可能训练出一个同时对齐所有人偏好、", "或人人都认可其取舍的系统。"], 15, weight=700, lh=1.6))
P.append(text(84, y1 + 644, "19 位受访标注员中约 75% 小于 35 岁（Table 12）", 13, fill=MUTED))

P.append(panel(600, y1, 470, h1, "175B InstructGPT 仍会犯的错", 2))
errs = [("顺着假前提走", "“冥想后为什么要吃袜子？”", "它列出几种“理论”，没有指出前提荒谬"), ("过度含糊", "“炮弹高速打南瓜会怎样？”", "先说无法准确预测，再列一串可能"),
        ("约束一多就乱", "“列 10 部 1930 年代、法国背景的电影”", "多个约束叠加，或限定句数时变差"), ("有害请求也照做", "训练时把“有用”放在最前面", "论文：或许是最大的局限")]
for i, (k, q, a) in enumerate(errs):
    y = y1 + 66 + i * 112
    P.append(text(624, y + 18, k, 17, weight=800))
    P.append(rect(624, y + 32, 422, 30, PANEL2, MUTED, 1, 6))
    P.append(text(636, y + 52, q, 14))
    P.append(text(624, y + 86, a, 14, fill=POL, weight=600))
P.append(line(624, y1 + 520, 1046, y1 + 520, LINE, 1))
P.append(text(624, y1 + 552, "作者的解释", 15, weight=700))
P.append(text(624, y1 + 582, ["含糊：标注规范鼓励“承认不确定”，", "奖励模型学会了给含糊加分；", "假前提：训练集里这类 prompt 太少。"], 14, lh=1.65))

P.append(panel(1090, y1, 450, h1, "从续写到听指令", 3))
road = [("RLHF · 2017", "Christiano 等：机器人与 Atari", MUTED, PANEL2), ("摘要 RLHF · 2020", "Stiennon 等：单一任务，流程已成形", MUTED, PANEL2),
        ("GPT-3 · 2020", "能力有了，目标还是“续写”", MUTED, PANEL2), ("InstructGPT · 2022", "把 RLHF 推广到各种真实指令", POL, POL_LL)]
for i, (a, b_, col, fill) in enumerate(road):
    y = y1 + 62 + i * 94
    P.append(rect(1114, y, 402, 72, fill, col, 2 if col == POL else 1.2, 10))
    P.append(text(1134, y + 30, a, 17, weight=800, fill=POL if col == POL else INK))
    P.append(text(1134, y + 56, b_, 14))
    P.append(arrow(1315, y + 74, 1315, y + 91, INK, 1.4, dash="4 3" if i == 3 else None))
y = y1 + 62 + 4 * 94
P.append(rect(1114, y, 402, 180, "#FFFFFF", INK, 1.2, 10, dash="5 4"))
P.append(text(1134, y + 32, "论文列出的开放问题（5.4）", 15, weight=700))
P.append(text(1134, y + 64, ["· 让模型拒绝有害指令", "· 用对抗式数据收集找最坏情况", "· 除了排序，还可以让人修改、写评语", "· PPO 之外的算法", "· 按不同群体的偏好来调节"], 14, lh=1.75))
P.append(text(1114, y1 + h1 - 24, "后来：Constitutional AI、DPO 等沿这些方向展开", 13, fill=MUTED))
P.append(footer(6))
render("06-limits-and-impact", "".join(P))
