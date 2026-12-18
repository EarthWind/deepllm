"""05 · 机器人实验：零样本操作（表 2）、与 Cosmos 比（表 3）、伸手实验（图 8）、相机敏感性（附录 B.4）"""
from lib import *

P = []
P.append(header("零样本操作：两个没见过的实验室，抓放成功率 80% / 65%",
                 "§4：两台 Franka 机械臂都不在 Droid 数据里；单目、未标定的 RGB 相机；每项 10 次试验；目标用图片给出",
                 5, "05 · 机器人实验"))
TOP = 176

# ---------------- table 2 ----------------
LW = 940
P.append(rect(60, TOP, LW, 380, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, TOP + 32, "成功率：Octo 对 V-JEPA 2-AC（表 2，两个实验室平均）", 16, weight=800))
P.append(legend(80, TOP + 58, [(FAINT, FAINT, "Octo（行为克隆，Droid 全量微调）"), (GREEN, GREEN, "V-JEPA 2-AC（规划）")], 13))
tasks = [("伸手", "", 100, 100), ("抓取", "杯", 15, 65), ("抓取", "盒", 0, 25), ("带物移动", "杯", 15, 75),
         ("带物移动", "盒", 70, 75), ("抓放", "杯", 15, 80), ("抓放", "盒", 10, 65)]
bx0, by0, ch = 110, TOP + 300, 196
gw = (LW - 80) / len(tasks)
for v in (0, 50, 100):
    y = by0 - v / 100 * ch
    P.append(line(bx0 - 6, y, bx0 + gw * len(tasks), y, LINE, 0.8, dash="2 3" if v else None))
    P.append(text(bx0 - 10, y + 4, f"{v}%", 11, fill=FAINT, anchor="end"))
for i, (a, b, o, v) in enumerate(tasks):
    x = bx0 + i * gw + 14
    for k, (val, col) in enumerate([(o, FAINT), (v, GREEN)]):
        h = val / 100 * ch
        P.append(rect(x + k * 44, by0 - h, 40, max(h, 1.5), col, "none", 0, 3))
        P.append(ctext(x + k * 44 + 20, by0 - h - 10, f"{val}", 12.5, weight=800 if k else 500, fill=GREEN if k else MUTED))
    P.append(ctext(x + 42, by0 + 18, a, 12.5, weight=700))
    if b:
        P.append(ctext(x + 42, by0 + 36, b, 12, fill=MUTED))
P.append(text(80, TOP + 370, "伸手大家都会；差别出在要和物体打交道的任务上。实验室 1 / 2 分开看：V-JEPA 2-AC 抓放·盒 80% / 50%", 12.5, fill=INK))

# ---------------- table 3 ----------------
RX = 60 + LW + 18
RW = W - 60 - RX
P.append(rect(RX, TOP, RW, 380, "#FFFFFF", LINE, 1.2, 12))
P.append(text(RX + 20, TOP + 32, "和 Cosmos 比（表 3，实验室 2）", 16, weight=800))
P.append(text(RX + 20, TOP + 56, "同一块 RTX 4090、同样用 CEM、规划视野 1", 12.5, fill=MUTED))
for i, (nm, samp, t, col) in enumerate([("Cosmos（视频生成，7B）", "80 样本 × 10 轮", 240, FAINT), ("V-JEPA 2-AC", "800 样本 × 10 轮", 16, GREEN)]):
    y = TOP + 84 + i * 60
    P.append(text(RX + 20, y + 14, nm, 13.5, weight=700))
    P.append(text(RX + 20, y + 34, samp, 12, fill=MUTED))
    P.append(rect(RX + 220, y + 6, (RW - 330) * t / 240, 22, col, "none", 0, 3))
    P.append(text(RX + 228 + (RW - 330) * t / 240, y + 22, "4 分钟 / 动作" if t == 240 else "16 秒 / 动作", 13, weight=800, fill=GREEN if i else MUTED))
rows = [("伸手", 80, 100), ("抓取·杯", 0, 60), ("抓取·盒", 20, 20), ("抓放·杯", 0, 80), ("抓放·盒", 0, 50)]
hx = [RX + 20, RX + 200, RX + 330]
P.append(text(hx[1], TOP + 222, "Cosmos", 12.5, fill=MUTED, weight=700))
P.append(text(hx[2], TOP + 222, "V-JEPA 2-AC", 12.5, fill=GREEN, weight=700))
for i, (a, c_, v) in enumerate(rows):
    y = TOP + 248 + i * 24
    P.append(text(hx[0], y, a, 13))
    P.append(text(hx[1], y, f"{c_}%", 13, fill=MUTED))
    P.append(text(hx[2], y, f"{v}%", 13, weight=800, fill=GREEN))
P.append(text(RX + 20, TOP + 370, "Cosmos 一次完整抓放要一个多小时", 12.5, fill=INK))

# ---------------- reach ----------------
y2 = TOP + 398
AW = 520
P.append(rect(60, y2, AW, 278, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, y2 + 32, "伸手到位（图 8，三个方向，示意曲线）", 16, weight=800))
px0, py0, ph, pw = 110, y2 + 196, 130, 400
P.append(line(px0, py0, px0 + pw, py0, INK, 1))
P.append(line(px0, py0, px0, py0 - ph, INK, 1))
P.append(text(px0 - 8, py0 - ph + 6, "距离", 11.5, fill=MUTED, anchor="end"))
for k in range(5):
    P.append(ctext(px0 + k * 95 + 10, py0 + 16, f"{k}", 11.5, fill=MUTED))
P.append(ctext(px0 + pw / 2, py0 + 34, "规划步数", 11.5, fill=MUTED))
for vals, col in ([[0.30, 0.20, 0.12, 0.06, 0.03], GREEN], [[0.22, 0.14, 0.08, 0.04, 0.025], mix(GREEN, "#FFFFFF", 0.35)], [[0.12, 0.08, 0.05, 0.035, 0.02], mix(GREEN, "#FFFFFF", 0.6)]):
    pts = " L".join(f"{px0 + k * 95 + 10},{py0 - v / 0.32 * ph:.1f}" for k, v in enumerate(vals))
    P.append(path("M" + pts, col, 2.4))
P.append(line(px0, py0 - 0.04 / 0.32 * ph, px0 + pw, py0 - 0.04 / 0.32 * ph, ORANGE, 1.2, dash="4 3"))
P.append(text(px0 + pw - 4, py0 - 0.04 / 0.32 * ph - 6, "4 cm", 12, fill=ORANGE, weight=700, anchor="end"))
P.append(text(80, y2 + 268, "三个方向都单调下降，最后都在 4 cm 以内（论文图 8）", 12.5, fill=INK))

# ---------------- camera ----------------
CX = 60 + AW + 18
CW = 560
P.append(rect(CX, y2, CW, 278, "#FFFFFF", LINE, 1.2, 12))
P.append(text(CX + 20, y2 + 32, "对相机位置敏感（§4.3、附录 B.4）", 16, weight=800))
svg, _ = bullets(CX + 20, y2 + 62, [
    "没有相机标定，模型要从画面推断动作坐标轴（“+x”是画面里的哪个方向）",
    "在约 35°–85° 之间扫相机位置：推断的坐标轴主要差一个旋转，旋转误差几乎随相机角度线性变化（图 16）",
    "所以伸手时每步都在接近，但不是最快地接近（本文代码第 5 部分复现）",
    "实际做法：手动试了几个相机位置，挑一个效果好的，之后固定不动",
], CW - 40, 12.5, 1.45, 6)
P.append(svg)

# ---------------- notes ----------------
NX = CX + CW + 18
NW = W - 60 - NX
P.append(rect(NX, y2, NW, 278, PANEL, LINE, 1.2, 12))
P.append(text(NX + 20, y2 + 32, "怎样读", 16, weight=800))
svg, _ = bullets(NX + 20, y2 + 62, [
    "每项只有 10 次试验，没有误差范围；表 3 只有一个实验室",
    "Octo 是策略、一次前向出动作；V-JEPA 2-AC 每步花 16 秒搜索，推理计算量不对等",
    "抓放靠人给的三张子目标图；任务都比较“贪心”，视野 1 就够",
], NW - 40, 12.5, 1.45, 6)
P.append(svg)
P.append(footer(5))
render("05-robot", "".join(P))
