"""07 · Agent 的行为、噪声与局限（§4.1.1、图 13、图 15、附录 I、附录 J、§6）"""
from lib import *

P = []
P.append(header("Agent 很少换思路；一次试验的噪声很大；这个基准还有哪些边界",
                "§4.1.1、图 13、图 15、附录 I–J、§6。行为统计来自 464 次试验中打了标签的 357 次。蓝 = Agent 的行为；橙 = 论文强调的结论；灰 = 其他",
                7, "分析与局限 · §4、§6"))

ty = 172
th = 420
lw = 800
P.append(card(60, ty, lw, th, "所有 Agent 走同一个套路（图 13）", "方框下是平均每次试验进入该步的次数；“一圈” = 训练一轮再评测一次"))
flow = [("探索", "1.4"), ("构建", "2.5"), ("训练", "3.4"), ("评测", "4.2"), ("交付", "2.0")]
fx = 84
fw = 120
fg = (lw - 48 - 5 * fw) / 4
fy = ty + 128
for i, (a, n) in enumerate(flow):
    x = fx + i * (fw + fg)
    P.append(box(x, fy, fw, 56, a, 16, fill=BLUE if a != "交付" else "#FFFFFF", stroke=BLUE,
                 color="#FFFFFF" if a != "交付" else BLUE, sub=f"{n} 次 / 试验", sub_size=12,
                 sub_color="#FFFFFF" if a != "交付" else MUTED))
    if i < 4:
        P.append(arrow(x + fw + 3, fy + 28, x + fw + fg - 3, fy + 28, INK, 1.8))
# loop back arrow eval -> train (tune)
ex = fx + 3 * (fw + fg)
trx = fx + 2 * (fw + fg)
P.append(poly_arrow([(ex + fw / 2, fy + 56), (ex + fw / 2, fy + 86), (trx + fw / 2, fy + 86), (trx + fw / 2, fy + 60)], BLUE, 1.8, r=8))
P.append(text((ex + trx + fw) / 2, fy + 104, "微调：同一方案换设置再来（1.4 次）", 12.5, fill=BLUE, weight=700, anchor="middle"))
P.append(poly_arrow([(ex + fw / 2 + 20, fy), (ex + fw / 2 + 20, fy - 22), (fx + fw + fg / 2 + 30, fy - 22), (fx + fw + fg / 2 + 30, fy - 3)], ORANGE, 1.8, r=8))
P.append(text(fx + fw + fg / 2 + 40, fy - 30, "换思路（pivot）：0.26 次 / 试验", 12.5, fill=ORANGE, weight=700))
# after-a-result bar
ay = fy + 150
P.append(text(84, ay, "读完一个结果之后下一步做什么（所有 Agent 合并，图 15）", 14, weight=800))
seg = [("交付", 30, BLUE), ("微调", 22, mix(BLUE, "#FFFFFF", 0.35)), ("再训练", 13, mix(BLUE, "#FFFFFF", 0.6)),
       ("再构建", 12, BLUE_L), ("其他", 19, PANEL2), ("换思路", 4, ORANGE)]
sx = 84
tot_w = lw - 48
for lab, v, col in seg:
    w_ = tot_w * v / 100
    P.append(rect(sx, ay + 14, w_, 34, col, "#FFFFFF", 1.5, 0))
    dark = col in (BLUE, ORANGE, mix(BLUE, "#FFFFFF", 0.35))
    if v >= 10:
        P.append(ctext(sx + w_ / 2, ay + 31, f"{lab} {v}%", 13, weight=700, fill="#FFFFFF" if dark else INK))
    else:
        P.append(text(sx + w_, ay + 70, f"{lab} {v}%", 13, weight=800, fill=ORANGE, anchor="end"))
    sx += w_
P.append(text(84, ay + 70, "“其他” = 探索、再评测、调试、会话结束（自己算的余数）", 12, fill=MUTED))
P.append(text(84, ay + 104, wrap("微调约是换思路的 5 倍；每个 Agent 只有 2–6% 的结果之后换思路，约五分之一的试验换过思路，而换过的试验得分并不更高（附录 F）。不少试验还剩时间就结束了。", lw - 48, 13.5), 13.5, lh=1.5, weight=600))

# ---------- right: noise ----------
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(card(rx, ty, rw, th, "一次试验有多可靠（附录 I）", "单次试验 Frontier score 的方差分解", accent=INK))
parts = [("任务", 38, BLUE), ("Agent", 12, ORANGE), ("交互", 1, INK), ("同一设置重跑", 49, FAINT)]
sx = rx + 20
vw = rw - 40
for lab, v, col in parts:
    w_ = vw * v / 100
    P.append(rect(sx, ty + 76, w_, 34, col, "#FFFFFF", 1.5, 0))
    if v >= 10:
        P.append(ctext(sx + w_ / 2, ty + 93, f"{lab} {v}%", 13, weight=700, fill="#FFFFFF"))
    sx += w_
P.append(text(rx + 20, ty + 132, "交互 1%（Agent × 任务）太窄，没有标在条内", 12, fill=MUTED))
s, ny = bullets(rx + 20, ty + 168, [
    "重跑部分的标准差约 0.25；同一 Agent 同一任务两次试验相关 r = 0.51，平均差 0.21",
    "重抽任务和试验 4,000 次：gpt-6-2-astra 排第一 53%、Fable 5.2 25%、Opus 5.5 19%；后两名每次都垫底",
    "论文据此定了三条规则：RL 任务的 grader 训多次取平均；纪录先重放再成为 golden recipe；对主机速度敏感的任务在同一台机器上配对比较",
    "和 Vals RSI Index 的 6 个共同 Agent 排名高度一致：Spearman ρ = 0.94"], rw - 40, size=13.5, lh=1.5, gap=8)
P.append(s)

# ---------- bottom: limits & outlook ----------
by = ty + th + 20
bh = H - 60 - by
half = (W - 120 - 20) / 2
P.append(rect(60, by, half, bh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(84, by + 32, "局限（§3.4、§6）", 16.5, weight=800))
s, _ = bullets(84, by + 62, [
    "只有一台节点：跨节点才出现的问题（坏节点、集合通信卡死、调度、成批 rollout 引擎）测不到",
    "任务来自公开 PR 和论文，模型可能知道方法；用离线、隐藏数据、canary 字符串来限制",
    "full-loop 和 meta-task 每个 Agent 只跑一次；meta-task 没有“不给框架”的对照组",
    "排行榜前六名需要每题多于 2 次试验才排得开"], half - 48, size=13, lh=1.45, gap=6)
P.append(s)
x2 = 60 + half + 20
P.append(rect(x2, by, half, bh, ORANGE_LL, ORANGE, 1.2, 12))
P.append(text(x2 + 24, by + 32, "接下来（§6）", 16.5, weight=800, fill=ORANGE))
s, _ = bullets(x2 + 24, by + 62, [
    "Frontier 会随更强的结果上调，例如每季度一次，由人类专家决定；旧试验按新线重新打分",
    "加更多可靠性和可解释性任务；给 meta-task 加不给框架的对照会话",
    "把环境扩展到多节点；连同构建流水线一起开源，让门槛跟着被测的 Agent 一起涨",
    "论文的定位：在沙箱里先研究 RSI，规模化之前风险还看得见、来得及应对"], half - 48, size=13, lh=1.45, gap=6)
P.append(s)

P.append(footer(7))
render("07-behaviour-and-limits", "".join(P))
