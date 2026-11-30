"""01 · 方法总览：三步流水线（Figure 2 的内容重新组织）+ 每一步监督什么"""
from lib import *

P = []
P.append(header("方法总览：示范教会格式，排序教会好坏，强化学习去追高分",
                "从 GPT-3 出发，三步都不改网络结构；第 2、3 步可以迭代（Section 3.1, 3.5；Figure 2；Appendix C）", 1, "方法总览"))
P.append(legend(W - 60, 62))
y0, h0 = 172, 452
cw, gap = 480, 20
titles = ["监督微调 SFT", "奖励模型 RM", "强化学习 PPO"]


def flow(x, n, rows, out, outcol):
    p = [panel(x, y0, cw, h0, titles[n - 1], n)]
    y = y0 + 60
    for i, (lab, sub, col, fill) in enumerate(rows):
        p.append(box(x + 30, y, cw - 60, 72, lab, 16, fill, col, 1.5, color=INK if col == MUTED else col, sub=sub, sub_size=13))
        p.append(arrow(x + cw / 2, y + 74, x + cw / 2, y + 94, INK, 1.6))
        y += 98
    p.append(box(x + 30, y, cw - 60, 76, out[0], 18, "#FFFFFF", outcol, 2.4, color=outcol, sub=out[1], sub_size=13))
    return "".join(p)


X = [60, 60 + cw + gap, 60 + 2 * (cw + gap)]
P.append(flow(X[0], 1, [("从 prompt 数据集里取一条", "标注员写的 + Playground 用户提交的，约 13k 条", MUTED, PANEL2),
                        ("标注员写出理想回答", "一条示范同时给出内容、格式、语气", HF, HF_LL),
                        ("微调 GPT-3 去模仿示范", "16 epochs · cosine 衰减 · dropout 0.2", POL, POL_LL)],
              ("SFT 模型", "主要 baseline；按奖励模型分数选 checkpoint"), POL))
P.append(flow(X[1], 2, [("取一条 prompt，采样 4–9 个回答", "约 33k 条 prompt；回答主要来自 SFT 模型", MUTED, PANEL2),
                        ("标注员从好到坏排序", "例：D > C > A = B；并列的对丢弃", HF, HF_LL),
                        ("学习“哪个更好”", "成对比较损失，只训 1 epoch，防过拟合", HF, HF_LL)],
              ("6B 奖励模型", "输入 prompt + 回答，输出一个标量分数"), HF))
P.append(flow(X[2], 3, [("取一条新 prompt", "约 31k 条，全部来自用户，没有人工标签", MUTED, PANEL2),
                        ("策略模型写出回答", "从 SFT 模型初始化；温度 1 采样，256k episodes", POL, POL_LL),
                        ("奖励模型打分", "分数 − 偏离 SFT 的 KL 惩罚", HF, HF_LL)],
              ("用 PPO 更新 → InstructGPT", "再混入预训练梯度：PPO-ptx"), POL))
for i in (0, 1):
    P.append(arrow(X[i] + cw + 1, y0 + h0 / 2, X[i] + cw + gap - 1, y0 + h0 / 2, INK, 2))

y1, h1 = 644, 198
P.append(panel(60, y1, 900, h1, "三步分别在教什么"))
cols = [("", 84), ("人类给出什么", 190), ("模型学到什么", 430), ("单独用它会怎样", 660)]
for lab, dx in cols:
    P.append(text(dx, y1 + 66, lab, 13, weight=700, fill=MUTED))
rows = [("示范", "完整的回答", "好回答长什么样", "覆盖有限，只会模仿见过的写法"),
        ("排序", "谁比谁好", "什么叫更好", "只会打分，不会写"),
        ("强化学习", "无需再标注", "怎样写出高分回答", "会钻奖励模型的空子，所以要 KL")]
for i, r in enumerate(rows):
    y = y1 + 98 + i * 34
    P.append(line(84, y - 23, 940, y - 23, "#EEF2F7", 1))
    for (lab, dx), v in zip(cols, r):
        P.append(text(dx, y, v, 14, weight=700 if dx == 84 else 400))
P.append(panel(980, y1, 560, h1, "几个容易记混的点"))
P.append(text(1004, y1 + 70, ["· 三种规模 1.3B / 6B / 175B，全部用同一个 6B 奖励模型",
                             "· 175B 奖励模型训练不稳定，还会大幅增加 PPO 算力",
                             "· 第 3 步的起点和 KL 参照是另一份 SFT：2 epochs + 10% 预训练数据",
                             "· 论文里的 InstructGPT 默认指 PPO-ptx"], 14, lh=2.0))
P.append(footer(1))
render("01-method-overview", "".join(P))
