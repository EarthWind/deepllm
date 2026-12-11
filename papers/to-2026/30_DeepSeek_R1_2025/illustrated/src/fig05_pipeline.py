"""05 · R1 四阶段（§2.3）：冷启动 SFT → 推理 RL（+语言一致性奖励）→ 拒绝采样 800k SFT → 全场景 RL"""
from lib import *

P = []
P.append(header("DeepSeek-R1：两轮 SFT + 两轮 RL，把 R1-Zero 的能力变成能用的模型",
                "蓝 = SFT / 数据；橙 = RL。每列：输入 → 做了什么 → 解决什么问题。所有数字取自 §2.3",
                5, "训练流程 · §2.3"))

top = 176
cw, gap = 355, 20
stages = [
    ("阶段 1 · §2.3.1", "冷启动 SFT", BLUE, BLUE_LL,
     "起点：DeepSeek-V3-Base",
     ["收集**数千条**长 CoT 数据：", "· few-shot 长 CoT 提示", "· 直接提示模型写带反思", "　和验证的详细答案", "· R1-Zero 输出整理成", "　可读格式", "· 人工后处理"],
     ["输出格式：", "|special_token|<推理过程>", "|special_token|<summary>"],
     ["解决：RL 冷启动阶段不稳定、", "可读性差；人为设计的先验", "让效果比 R1-Zero 更好"]),
    ("阶段 2 · §2.3.2", "推理导向 RL", ORANGE, ORANGE_LL,
     "起点：阶段 1 的模型",
     ["与 R1-Zero **相同**的大规模 RL", "（数学、代码、科学、逻辑）", "", "新增**语言一致性奖励**：", "CoT 中目标语言词所占比例", "", "与准确性奖励**直接相加**"],
     ["训练到推理任务收敛"],
     ["代价：消融显示性能略降；", "换来更符合人类偏好、", "更可读的输出"]),
    ("阶段 3 · §2.3.3", "拒绝采样 + SFT", BLUE, BLUE_LL,
     "用阶段 2 的 checkpoint 采样",
     ["**推理 ~600k**：", "· 每题采多个回答，只留对的", "· 部分用 V3 作生成式奖励模型判", "· 滤掉语言混杂、长段落、代码块", "**非推理 ~200k**：", "· 复用 V3 的 SFT 数据（写作、", "　问答、翻译、自我认知等）"],
     ["合计 **约 800k**", "在 **V3-Base** 上训 **2 个 epoch**"],
     ["注意：回到 V3-Base 重训，", "不是接着阶段 2 的模型训"]),
    ("阶段 4 · §2.3.4", "全场景 RL", ORANGE, ORANGE_LL,
     "起点：阶段 3 的模型",
     ["**推理数据**：规则奖励", "（同 R1-Zero）", "**通用数据**：奖励模型", "（人类偏好）", "", "**有用性**：只看 summary", "**无害性**：看完整回答"],
     ["多样化的 prompt 分布"],
     ["解决：推理之外的有用性", "与无害性，同时保持", "推理能力"]),
]
for i, (k, name, col, fl, start, items, out, why) in enumerate(stages):
    x = 60 + i * (cw + gap)
    P.append(rect(x, top, cw, 536, fl, col, 1.6, 12))
    P.append(text(x + 20, top + 32, k, 14, weight=700, fill=col))
    P.append(text(x + 20, top + 68, name, 24, weight=800, fill=col))
    P.append(rect(x + 20, top + 86, cw - 40, 34, "#FFFFFF", LINE, 1, 6))
    P.append(text(x + 32, top + 109, start, 14, fill=MUTED))
    P.append(text(x + 20, top + 152, items, 14.5, lh=1.62))
    P.append(rect(x + 20, top + 344, cw - 40, 88, "#FFFFFF", col, 1.2, 8))
    P.append(text(x + 34, top + 372, out, 14, lh=1.6, family=FONT))
    P.append(text(x + 20, top + 462, why, 14, fill=INK, lh=1.55))
    if i < 3:
        P.append(arrow(x + cw + 2, top + 280, x + cw + gap - 2, top + 280, INK, 2))

by = top + 556
P.append(rect(60, by, W - 120, 104, PANEL2, LINE, 1.2, 12))
P.append(text(84, by + 34, "为什么这样排", 17, weight=800))
P.append(text(84, by + 68, ["SFT 给格式和可读性打底（阶段 1、3），RL 负责把能力推上去（阶段 2、4）；阶段 3 的 800k 数据同时也是第 06 张蒸馏用的那一份",
                             "R1 最终成绩：AIME 2024 79.8%、MATH-500 97.3%、Codeforces 2029 分（表 4）"], 14.5, lh=1.6))

P.append(footer(5))
render("05-four-stage-pipeline", "".join(P))
