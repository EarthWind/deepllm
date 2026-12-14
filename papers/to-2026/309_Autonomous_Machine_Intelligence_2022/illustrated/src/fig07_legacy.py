"""07 · 立场（§8.3）、作者自述的缺口（§8.1）与后续 JEPA 工作"""
from lib import *

P = [header("一份研究纲领：主张、缺口，以及后来补上的部分", "§8：作者不相信“只靠规模”或“只靠奖励”；他也列出了大量没解决的问题", 7, "07 · 立场、开放问题与后续工作")]

cols = [("规模不够（§8.3.1）", ["LLM 处理 token、是生成式的；对词表打分表示不确定性，放到视频这类高维连续信号上行不通",
                                 "没有抽象潜变量：难以探索多种解释、搜索行动方案、动态指定目标"]),
        ("奖励不够（§8.3.2）", ["标量奖励信息太少，无模型 RL 样本效率极低",
                                 "大部分参数应通过**预测世界**来学，奖励只起相对次要的作用（点名回应《Reward is enough》）"]),
        ("推理要不要符号（§8.3.3）", ["推理 = 对动作和潜变量做能量最小化",
                                       "离散时可穷举、MCTS、动态规划；但更希望学到的分层表示让离散问题变成**连续松弛**"])]
cw = (W - 120 - 40) / 3
for i, (t, items) in enumerate(cols):
    x = 60 + i * (cw + 20)
    P.append(rect(x, 175, cw, 205, "#FFFFFF", LINE, 1.2, 12))
    P.append(text(x + 20, 210, t, 17, weight=800))
    bl, _ = bullets(x + 20, 248, items, cw - 40, 15.5)
    P.append(bl)

P.append(rect(60, 400, W - 120, 160, PANEL, LINE, 1.2, 12))
P.append(text(84, 436, "作者自述：提议的模型还缺什么（§8.1）", 17, weight=800))
gaps = ["H-JEPA 能否从视频训练出来", "潜变量用哪种正则最好", "行动者怎样推断动作和潜变量", "怎样系统探索潜变量（如内克尔立方体）",
        "各模块的具体结构（路由、门控）", "短期记忆怎样表示信念", "配置器怎样拆子目标（“最神秘”）"]
x, y = 84, 462
for g in gaps:
    w = estimate_width(g, 15) + 28
    if x + w > W - 84:
        x, y = 84, y + 44
    P.append(chip(x, y, w, 36, g, size=15))
    x += w + 12

# timeline
P.append(text(60, 604, "之后的 JEPA 工作（括号内为本仓库编号）", 17, weight=800))
ev = [("2022-06", "本文", "提出 JEPA / H-JEPA", True),
      ("2023-01", "I-JEPA (310)", "图像：上下文块预测目标块的表示", False),
      ("2024-02", "V-JEPA (313)", "视频：只靠特征预测", False),
      ("2025-06", "V-JEPA 2 (316)", "100 万+ 小时视频；<62 h 机器人视频后零样本抓放", False),
      ("2025-11", "LeJEPA (318)", "SIGReg 正则，去掉停止梯度、师生网络", False),
      ("2026-10", "H-JEPA (324)", "端到端分层世界模型；AntMaze 18%→73%", False)]
tx0, tx1, ty = 175, W - 175, 668
P.append(line(tx0, ty, tx1, ty, LINE, 3))
step = (tx1 - tx0) / (len(ev) - 1)
for i, (d, n, s, me) in enumerate(ev):
    x = tx0 + i * step
    P.append(circle(x, ty, 9 if me else 7, INK if me else "#FFFFFF", INK, 2))
    P.append(text(x, ty - 18, d, 13.5, fill=MUTED, anchor="middle", weight=600))
    P.append(text(x, ty + 36, n, 16, anchor="middle", weight=800))
    P.append(text(x, ty + 62, wrap(s, 230, 14), 14, fill=MUTED, anchor="middle", lh=1.4))
P.append(text(60, 828, "注意：I-JEPA、V-JEPA 防坍缩用的是 EMA 目标编码器 + 停止梯度，不是本文主推的 VICReg；LeJEPA 才回到“用正则项防坍缩”。后续数字取自各论文摘要", 13, fill=MUTED))
P.append(footer(7))
render("07-position-and-legacy", "".join(P))
