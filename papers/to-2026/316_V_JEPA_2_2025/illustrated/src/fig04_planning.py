"""04 · 规划：能量函数（式 5、图 7）、CEM、MPC 循环、能量地形（图 9）、动作约束"""
import math
import random
from lib import *

P = []
P.append(header("规划：在表示空间里试动作，挑一个让“想象中的下一帧”最像目标图的",
                 "§3.2、式 5、图 7：能量 = 预测表示与目标表示的 L1 距离；用交叉熵方法（CEM）搜动作，执行第一步后重新规划（MPC）",
                 4, "04 · 用世界模型规划"))
TOP = 176

# ---------------- ① energy ----------------
AW = 900
P.append(rect(60, TOP, AW, 300, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, TOP + 32, "① 能量函数（式 5）", 16, weight=800))
P.append(box(90, TOP + 70, 120, 56, "当前画面 x_{k}", 13.5, "#FFFFFF", INK, 1.4, 8, INK, 700))
P.append(box(90, TOP + 210, 120, 56, "目标图 x_{g}", 13.5, ORANGE_LL, ORANGE, 1.4, 8, ORANGE, 700))
P.append(vit_box(250, TOP + 70, 150, 56, "冻结编码器", None, BLUE, 14))
P.append(vit_box(250, TOP + 210, 150, 56, "冻结编码器", None, BLUE, 14))
P.append(arrow(212, TOP + 98, 246, TOP + 98, INK, 1.4))
P.append(arrow(212, TOP + 238, 246, TOP + 238, ORANGE, 1.4))
P.append(chip(430, TOP + 82, 54, 32, "z_{k}", BLUE_L, BLUE, BLUE, 14, 800))
P.append(chip(430, TOP + 222, 54, 32, "z_{g}", ORANGE_L, ORANGE, ORANGE, 14, 800))
P.append(arrow(402, TOP + 98, 426, TOP + 98, BLUE, 1.4))
P.append(arrow(402, TOP + 238, 426, TOP + 238, ORANGE, 1.4))
P.append(chip(430, TOP + 140, 120, 32, "候选动作 â, 状态 s_{k}", GREEN_L, GREEN, GREEN, 12, 700))
P.append(vit_box(580, TOP + 76, 150, 80, "V-JEPA 2-AC", "往前推 T 步", GREEN, 14))
P.append(arrow(486, TOP + 98, 576, TOP + 104, BLUE, 1.4))
P.append(arrow(552, TOP + 156, 576, TOP + 138, GREEN, 1.4))
P.append(chip(760, TOP + 100, 54, 32, "ẑ_{k+T}", GREEN_L, GREEN, GREEN, 13, 800))
P.append(arrow(732, TOP + 116, 756, TOP + 116, GREEN, 1.4))
P.append(box(744, TOP + 196, 190, 64, "能量 E = ‖ẑ − z_{g}‖₁", 14, "#FFFFFF", INK, 1.6, 10, INK, 800, sub="越小越接近目标", sub_size=12))
P.append(arrow(787, TOP + 134, 800, TOP + 192, GREEN, 1.4))
P.append(path(f"M486,{TOP + 238} L740,{TOP + 238}", ORANGE, 1.6, arrow=True))
P.append(text(80, TOP + 290, "规划 = 找能量最小的动作串；论文实验里规划视野 T = 1（任务比较“贪心”）", 12.5, fill=INK))

# ---------------- ④ landscape ----------------
LX = 60 + AW + 18
LW = W - 60 - LX
P.append(rect(LX, TOP, LW, 300, "#FFFFFF", LINE, 1.2, 12))
P.append(text(LX + 20, TOP + 32, "② 能量地形（图 9，示意重画）", 16, weight=800))
n, c = 15, 12
gx, gy = LX + 70, TOP + 56
mx, my = 0.0, -0.05
for i in range(n):
    for j in range(n):
        dx = -0.05 + j * 0.10 / (n - 1)
        dy = 0.05 - i * 0.10 / (n - 1)
        e = math.hypot(dx - mx, (dy - my) * 1.2)
        P.append(rect(gx + j * c, gy + i * c, c, c, mix(BLUE, "#FFFFFF", min(1, e / 0.08)), "none", 0, 0))


def gpos(dx, dy):
    return gx + (dx + 0.05) / 0.10 * (n - 1) * c + c / 2, gy + (0.05 - dy) / 0.10 * (n - 1) * c + c / 2


px, py = gpos(0, -0.05)
P.append(circle(px, py, 5, "#FFFFFF", BLUE, 2))
qx, qy = gpos(0, -0.05)
P.append(f'<text x="{qx}" y="{gy + n * c + 22}" text-anchor="middle" font-family="{FONT}" font-size="12" fill="{ORANGE}" font-weight="700">真实动作 (0, −0.1) 在图外下方 ↓</text>')
P.append(ctext(gx + n * c / 2, gy + n * c + 44, "Δx、Δy ∈ [−0.05, 0.05]，Δz = 0；白点 = 能量最低", 11.5, fill=MUTED))
tx = gx + n * c + 18
P.append(text(tx, gy + 20, wrap("能量最低点约在 (0, −0.05)，真实动作是 (0, −0.1)：方向对，幅度只有一半。", LW - (tx - LX) - 20, 12.5), 12.5, lh=1.45))
P.append(text(tx, gy + 120, wrap("地形平滑、局部凸，利于搜索；MPC 每步重新规划，能弥补幅度偏小。", LW - (tx - LX) - 20, 12.5), 12.5, fill=MUTED, lh=1.45))

# ---------------- ③ CEM ----------------
y2 = TOP + 318
CW = 640
P.append(rect(60, y2, CW, 356, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, y2 + 32, "③ 交叉熵方法（CEM，示意：只画 Δx、Δy 两维）", 16, weight=800))
rng = random.Random(7)
goal = (0.03, -0.05)
mu, sd = [0.0, 0.0], [0.05, 0.05]
pw = 150
for it in range(3):
    ox, oy = 90 + it * 190, y2 + 70
    P.append(rect(ox, oy, pw, pw, PANEL2, LINE, 1, 4))
    P.append(rect(ox + 4, oy + 4, pw - 8, pw - 8, "none", FAINT, 1, 2, dash="4 3"))
    S = lambda v: (v + 0.08) / 0.16 * pw
    pts = []
    for _ in range(60):
        a = [max(-0.075, min(0.075, rng.gauss(mu[k], sd[k]))) for k in range(2)]
        pts.append((abs(a[0] - goal[0]) + abs(a[1] - goal[1]), a))
    pts.sort()
    top = [a for _, a in pts[:8]]
    for e, a in pts:
        sel = a in top
        P.append(circle(ox + S(a[0]), oy + pw - S(a[1]), 3.2 if sel else 2.2, GREEN if sel else FAINT, GREEN if sel else FAINT, 0.5))
    P.append(f'<text x="{ox + S(goal[0])}" y="{oy + pw - S(goal[1]) + 5}" text-anchor="middle" font-size="16" fill="{ORANGE}" font-weight="800">×</text>')
    P.append(ctext(ox + pw / 2, oy + pw + 18, f"第 {it + 1} 轮", 12.5, weight=700))
    nm = [sum(a[k] for a in top) / len(top) for k in range(2)]
    ns = [max(0.004, math.sqrt(sum((a[k] - nm[k]) ** 2 for a in top) / (len(top) - 1))) for k in range(2)]
    mu = [0.75 * nm[k] + 0.25 * mu[k] for k in range(2)]
    sd = [0.5 * ns[k] + 0.5 * sd[k] for k in range(2)]
    if it < 2:
        P.append(arrow(ox + pw + 8, oy + pw / 2, ox + 182, oy + pw / 2, INK, 1.2))
P.append(text(80, y2 + 278, wrap("每轮从高斯里采样（论文 800 个）→ 世界模型算能量 → 取最好的 10 个（绿）→ 用它们的均值、方差更新高斯；10 轮后返回均值。橙 × 是能量最低处，虚线框是每轴 ±0.075 的约束。", CW - 40, 12.5), 12.5, lh=1.45))

# ---------------- MPC ----------------
MX = 60 + CW + 18
MW = 420
P.append(rect(MX, y2, MW, 356, "#FFFFFF", LINE, 1.2, 12))
P.append(text(MX + 20, y2 + 32, "④ 模型预测控制（MPC）", 16, weight=800))
cx, cy, r = MX + MW / 2, y2 + 180, 92
steps = [("看当前画面", -90), ("CEM 规划", 30), ("只执行第一个动作", 150)]
for nm, ang in steps:
    t = math.radians(ang)
    x, y = cx + r * math.cos(t), cy + r * math.sin(t)
    P.append(box(x - 74, y - 20, 148, 40, nm, 13, GREEN_LL, GREEN, 1.4, 20, INK, 700))
for a0, a1 in ((-60, 0), (60, 120), (180, 240)):
    t0, t1 = math.radians(a0), math.radians(a1)
    P.append(path(f"M{cx + r * math.cos(t0):.1f},{cy + r * math.sin(t0):.1f} A{r},{r} 0 0 1 {cx + r * math.cos(t1):.1f},{cy + r * math.sin(t1):.1f}", GREEN, 1.6, arrow=True))
P.append(text(MX + 20, y2 + 314, wrap("用真实画面不断纠正世界模型的误差。每个动作约 16 秒（RTX 4090）；抓放任务按 4、10、4 步切换三张子目标图。", MW - 40, 12.5), 12.5, lh=1.45))

# ---------------- notes ----------------
NX = MX + MW + 18
NW = W - 60 - NX
P.append(rect(NX, y2, NW, 356, PANEL, LINE, 1.2, 12))
P.append(text(NX + 20, y2 + 32, "论文与代码的出入", 16, weight=800))
svg, _ = bullets(NX + 20, y2 + 62, [
    "论文说动作在“半径 0.075 的 L1 球”里、每步最多约 13 cm；L1 球最多只能走 0.075 m，每轴 ±0.075 的方盒才是 0.075·√3 ≈ 0.13 m",
    "官方 CEM（notebooks/utils/mpc_utils.py）确实按每轴截断；初始标准差是 maxnorm，不是图 7 说的单位方差；均值、方差用动量更新",
    "姿态 3 维直接置 0，只规划 xyz + 夹爪",
], NW - 40, 12.5, 1.45, 8)
P.append(svg)
P.append(footer(4))
render("04-planning", "".join(P))
