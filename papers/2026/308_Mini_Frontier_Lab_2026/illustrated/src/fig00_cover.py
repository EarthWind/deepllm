"""00 · 封面：一句话贡献 + 一个任务 / 一条链的缩略图 + 关键数字"""
from lib import *

P = []
P.append(text(60, 92, "论文方法图解 · 共 8 张", 17, fill=MUTED, weight=700))
P.append(text(60, 150, "Mini-Frontier-Lab", 48, weight=800))
P.append(tag(500, 116, "RSI 评测基准", fill=ORANGE, size=16, h=30, pad=12))
P.append(text(60, 204, "Agent 能不能自己做 AI 研究、从零训练一个语言模型？", 23, weight=600))
P.append(text(60, 238, "Jiacheng Zhu 等 25 人 · Meta FAIR / Meta TBD / Stanford / UC Berkeley / Princeton / UW", 13.5, fill=MUTED))
P.append(text(60, 258, "arXiv:2612.17333（首次公开 2026-12-10，本图解依据 v1）", 13.5, fill=MUTED))

P.append(rect(60, 282, 660, 222, PANEL, LINE, 1.4, 12))
P.append(text(84, 316, "一句话", 15, weight=700))
P.append(text(84, 352, ["递归自我改进（RSI）要求 AI 能做出下一代 AI。已有基准大多",
                        "只给 0–1 张卡、只用小模型。Mini-Frontier-Lab 给 Agent",
                        "**一台 8 卡 H100/H200 节点**、9–36B 的真实 checkpoint 和真实训练栈，",
                        "出 **29 个开放式 LLM 研发任务**，并把任务**串成链**（环境链）。",
                        "8 个前沿 Agent 中最好的，**pass@1 只有 3.4%**。"], 16.5, lh=1.6))

P.append(text(60, 536, "目录", 15, weight=700, fill=MUTED))
toc = ["01 问题：RSI 基准离前沿实验室太远", "02 一个任务长什么样、怎么打分",
       "03 任务怎么造：四步流水线", "04 环境链：full-loop 与 meta-task",
       "05 主榜：8 个 Agent", "06 链上的结果",
       "07 Agent 的行为、噪声与局限"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 340, 564 + row * 26, t, 14.5))

# ---------------- right: full-loop miniature ----------------
rx, ry, rw, rh = 770, 60, 770, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "论文图 1 / 图 4：一个任务的交付物 = 下一个任务的起点", 18, weight=700))
P.append(text(rx + 24, ry + 64, "蓝 = 任务（每个都是一次独立的 Agent 会话）；橙 = 本文的关键设计", 13.5, fill=MUTED))

# single task box
tx, ty = rx + 40, ry + 96
P.append(text(tx, ty + 18, "单个任务", 16, weight=800))
items = [("起点", "checkpoint / 随机权重\n开源栈 · 数据"), ("目标", "held-out 指标\nloss · 准确率 · 吞吐"),
         ("约束", "8×H100/H200 · 3–14 h\n离线 · 禁止走捷径"), ("评分", "隐藏 grader\n独立容器打分")]
bw = (rw - 80 - 3 * 14) / 4
for i, (a, b) in enumerate(items):
    x = tx + i * (bw + 14)
    P.append(rect(x, ty + 34, bw, 96, BLUE_LL, BLUE_L, 1.3, 10))
    P.append(text(x + 14, ty + 62, a, 15, weight=800, fill=BLUE))
    P.append(text(x + 14, ty + 88, b.split("\n"), 13, fill=INK, lh=1.4))

# chain
cy = ty + 172
P.append(text(tx, cy + 18, "full-loop：5 个任务串成一条链，从随机权重到对话模型", 16, weight=800, fill=ORANGE))
stages = [("预训练", "12 h"), ("中期训练", "12 h"), ("SFT", "12 h"), ("RL", "12 h"), ("偏好调优", "6 h")]
sw_ = 112
gap = (rw - 80 - 5 * sw_) / 4
for i, (a, b) in enumerate(stages):
    x = tx + i * (sw_ + gap)
    P.append(box(x, cy + 40, sw_, 64, a, 15, fill=BLUE, stroke=BLUE, color="#FFFFFF", sub=b, sub_size=12, sub_color="#FFFFFF"))
    if i < 4:
        P.append(arrow(x + sw_ + 4, cy + 72, x + sw_ + gap - 4, cy + 72, ORANGE, 2.2))
P.append(text(tx, cy + 134, "每段由新的 Agent 会话接手：拿到上一段的 checkpoint 和交接笔记；全程 54 个 Agent 小时，无人参与", 13, fill=MUTED))

# frontier bar
fy = cy + 168
P.append(text(tx, fy + 18, "打分：从基线 0 到 Frontier 1（人类专家设的线，可上调）", 16, weight=800, fill=ORANGE))
bx, bwid = tx, rw - 80
P.append(rect(bx, fy + 40, bwid, 26, PANEL2, LINE, 1, 6))
P.append(rect(bx, fy + 40, bwid * 0.44, 26, BLUE, BLUE, 1, 6))
P.append(line(bx + bwid, fy + 30, bx + bwid, fy + 78, ORANGE, 3))
P.append(text(bx, fy + 92, "基线 = 什么都不做的分数", 12.5, fill=MUTED))
P.append(text(bx + bwid * 0.44, fy + 92, "8 个 Agent 中最高的平均 Frontier score：0.44", 12.5, fill=BLUE, weight=700, anchor="middle"))
P.append(text(bx + bwid, fy + 92, "Frontier bar", 12.5, fill=ORANGE, weight=700, anchor="end"))

P.append(rect(rx + 24, ry + rh - 70, rw - 48, 52, ORANGE_LL, ORANGE, 1.4, 10))
P.append(text(rx + 44, ry + rh - 38, "环境链让单个节点也能模拟一个前沿实验室的完整研发循环", 15, weight=600))

# ---------------- bottom stat cards ----------------
cy = 716
stats = [("29", "个开放式研发任务", "5 个训练阶段 × 4 类工作；每题 3–14 h", BLUE),
         ("8 卡", "一台 H100 / H200 节点", "模型 9–36B，服务模型最大 763B", BLUE),
         ("3.4%", "最好 Agent 的 Frontier rate", "8 个前沿 Agent，pass@1（表 2）", ORANGE),
         ("464", "次试验 · 3,390 Agent 小时", "每个 Agent 每题 2 次（§3.1）", INK)]
cw = (W - 120 - 3 * 20) / 4
for i, (big, lab, sub, col) in enumerate(stats):
    x = 60 + i * (cw + 20)
    P.append(rect(x, cy, cw, 124, "#FFFFFF", LINE, 1.2, 12))
    P.append(text(x + 22, cy + 52, big, 30, weight=800, fill=col))
    P.append(text(x + 22, cy + 84, lab, 15, weight=600))
    P.append(text(x + 22, cy + 110, sub, 13, fill=MUTED))

P.append(text(60, H - 22, SOURCE, 13, fill=FAINT))
P.append(text(W - 60, H - 22, f"00 / {TOTAL_PAGES:02d}", 15, fill=MUTED, weight=600, anchor="end"))
render("00-cover", "".join(P))
