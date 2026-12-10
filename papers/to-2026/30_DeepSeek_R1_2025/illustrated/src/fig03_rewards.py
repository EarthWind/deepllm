"""03 · 奖励与模板（§2.2.2–2.2.3，表 1）：准确性奖励 + 格式奖励；模板只规定结构；为什么不用神经奖励模型"""
from lib import *

P = []
P.append(header("奖励与模板：只检查“答案对不对、格式对不对”，别的什么都不教",
                "橙 = R1-Zero 实际用的规则奖励；灰 = 刻意没用的东西。模板文字为论文表 1 原文",
                3, "核心机制 B · §2.2.2–2.2.3"))

# ---------------- left: template ----------------
lx, ly, lw = 60, 180, 700
P.append(rect(lx, ly, lw, 470, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 24, ly + 34, "① 训练模板（表 1 原文）", 17, weight=700))
P.append(rect(lx + 24, ly + 54, lw - 48, 268, PANEL, LINE, 1.2, 8))
tpl = ["A conversation between User and Assistant. The user asks",
       "a question, and the Assistant solves it. The assistant first",
       "thinks about the reasoning process in the mind and then",
       "provides the user with the answer. The reasoning process and",
       "answer are enclosed within <think> </think> and",
       "<answer> </answer> tags, respectively, i.e., <think>",
       "reasoning process here </think> <answer> answer here",
       "</answer>. User: **prompt**. Assistant:"]
P.append(text(lx + 42, ly + 88, tpl, 15, family=MONO, lh=1.62))
P.append(text(lx + 24, ly + 352, "**prompt** 在训练时替换成具体的推理题", 14, fill=MUTED))
P.append(rect(lx + 24, ly + 372, lw - 48, 80, ORANGE_LL, ORANGE, 1.2, 8))
P.append(text(lx + 42, ly + 402, ["只约束结构：先思考，再给答案", "刻意**不**要求反思、不推荐解题策略，以便观察模型自己会长出什么"], 14.5, lh=1.6))

# ---------------- right: two rewards ----------------
rx, rw = 790, 750
P.append(rect(rx, ly, rw, 470, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ly + 34, "② 两种规则奖励（R1-Zero）", 17, weight=700))

def card(y, title, lines_, demo):
    out = [rect(rx + 24, y, rw - 48, 190, ORANGE_LL, ORANGE, 1.6, 10),
           text(rx + 44, y + 34, title, 18, weight=800, fill=ORANGE),
           text(rx + 44, y + 68, lines_, 14.5, lh=1.6)]
    out.append(rect(rx + 410, y + 52, rw - 48 - 410, 120, "#FFFFFF", ORANGE, 1.2, 8))
    out.append(text(rx + 426, y + 80, demo, 13.5, family=MONO, lh=1.6))
    return "".join(out)

P.append(card(ly + 54, "准确性奖励 Accuracy",
              ["回答是否正确，由规则判定：", "· 数学：答案写在指定格式里", "  （如方框内），直接比对", "· LeetCode：编译运行，", "  看预定义测试用例是否通过"],
              ["… 所以答案是 \\boxed{42}", "  ↓ 提取、比对标准答案", "  42 == 42  → 奖励 1", "（示意）"]))
P.append(card(ly + 260, "格式奖励 Format",
              ["要求把思考过程放进", "<think> 与 </think> 之间", "", "保证思考和答案可分离、", "可被规则提取"],
              ["<think> … </think>", "<answer> … </answer>", "  ↓ 标签齐全 → 满足格式", "（示意）"]))

# ---------------- bottom: why no neural RM ----------------
by = 676
P.append(text(60, by, "③ 为什么 R1-Zero 不用神经奖励模型（outcome 或 process 都不用）", 17, weight=700))
cw = (W - 120 - 2 * 20) / 3
items = [("会被钻空子", "神经奖励模型在大规模 RL 中可能出现", "reward hacking：分数涨了，能力没涨", MUTED),
         ("要重训，费资源", "奖励模型跟不上策略时要重新训练，", "需要额外的训练资源", MUTED),
         ("流水线更复杂", "多一个要维护、要对齐的模型，", "整条训练流程变复杂", MUTED)]
for i, (t, a, b, col) in enumerate(items):
    x = 60 + i * (cw + 20)
    P.append(rect(x, by + 16, cw, 128, PANEL2, LINE, 1.2, 12))
    P.append(text(x + 22, by + 52, t, 17, weight=800, fill=INK))
    P.append(text(x + 22, by + 86, [a, b], 14.5, lh=1.6, fill=INK))

P.append(footer(3))
render("03-rewards-template", "".join(P))
