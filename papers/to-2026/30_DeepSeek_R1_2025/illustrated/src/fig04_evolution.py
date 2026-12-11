"""04 · R1-Zero 的自我进化（§2.2.4，图 2、图 3、表 2、表 3）：准确率上升、回答变长、aha moment、缺点"""
import math
from lib import *

P = []
P.append(header("R1-Zero 的自我进化：只靠 RL，准确率上去了，思考也变长了",
                "橙 = R1-Zero；灰 = OpenAI o1 参照线。曲线形状为示意（只有起点、终点和参照线取自原文）",
                4, "现象 · §2.2.4"))

# ---------------- panel 1: AIME curve ----------------
def axes(x, y, w, h):
    return line(x, y + h, x + w, y + h, INK, 1.4) + line(x, y, x, y + h, INK, 1.4)

px, py, pw, ph = 60, 180, 500, 430
P.append(rect(px, py, pw, ph, "#FFFFFF", LINE, 1.2, 12))
P.append(text(px + 22, py + 34, "① AIME 2024 准确率（图 2）", 17, weight=700))
P.append(text(px + 22, py + 58, "每题采 16 次取平均，评估更稳定", 13, fill=MUTED))
ax, ay, aw, ah = px + 70, py + 84, pw - 110, 270
P.append(axes(ax, ay, aw, ah))
yv = lambda v: ay + ah - (v / 100) * ah
for v in (20, 40, 60, 80, 100):
    P.append(line(ax, yv(v), ax + aw, yv(v), PANEL2, 1))
    P.append(text(ax - 10, yv(v) + 5, f"{v}", 12.5, fill=MUTED, anchor="end"))
for v, lab in ((74.4, "o1-0912 pass@1 74.4"), (83.3, "o1-0912 cons@64 83.3")):
    P.append(line(ax, yv(v), ax + aw, yv(v), FAINT, 1.3, dash="6 5"))
    P.append(text(ax + 8, yv(v) - 6, lab, 12, fill=MUTED))
pts = []
for i in range(41):
    t = i / 40
    v = 15.6 + (71.0 - 15.6) * (1 - math.exp(-3.2 * t)) / (1 - math.exp(-3.2))
    pts.append((ax + t * aw, yv(v)))
P.append(path("M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts), ORANGE, 2.6))
cons = []
for i in range(41):
    t = i / 40
    v = 15.6 + 8 + (86.7 - 23.6) * (1 - math.exp(-3.6 * t)) / (1 - math.exp(-3.6))
    cons.append((ax + t * aw, yv(v)))
P.append(path("M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in cons), ORANGE, 1.8, dash="3 4"))
P.append(circle(pts[0][0], pts[0][1], 5, ORANGE, ORANGE))
P.append(text(pts[0][0] + 10, pts[0][1] + 18, "15.6", 14, weight=700, fill=ORANGE))
P.append(circle(pts[-1][0], pts[-1][1], 5, ORANGE, ORANGE))
P.append(text(pts[-1][0] - 6, pts[-1][1] + 22, "71.0（pass@1）", 13.5, weight=700, fill=ORANGE, anchor="end"))
P.append(text(cons[-1][0] - 6, cons[-1][1] - 10, "86.7（cons@64）", 13.5, weight=700, fill=ORANGE, anchor="end"))
P.append(text(ax + aw / 2, ay + ah + 30, "RL 训练步数（数千步）", 13.5, fill=MUTED, anchor="middle"))
P.append(text(px + 22, py + ph - 14, "曲线形状为示意", 12.5, fill=FAINT))

# ---------------- panel 2: response length ----------------
qx = px + pw + 20
P.append(rect(qx, py, pw, ph, "#FFFFFF", LINE, 1.2, 12))
P.append(text(qx + 22, py + 34, "② 平均回答长度（图 3）", 17, weight=700))
P.append(text(qx + 22, py + 58, "训练集上，回答随 RL 自己变长", 13, fill=MUTED))
bx_, by_ = qx + 70, py + 84
P.append(axes(bx_, by_, aw, ah))
n = 26
for i in range(n):
    t = i / (n - 1)
    v = 0.06 + 0.94 * (t ** 1.15)
    hgt = v * (ah - 56)
    x = bx_ + 8 + i * (aw - 16) / n
    P.append(rect(x, by_ + ah - hgt, (aw - 16) / n - 4, hgt, ORANGE_L if i < n - 1 else ORANGE, ORANGE, 0.8, 2))
P.append(text(bx_ + 14, by_ + ah - 64, "几百 token", 13.5, weight=700, fill=ORANGE))
P.append(text(bx_ + aw - 8, by_ + 30, "几千 token", 13.5, weight=700, fill=ORANGE, anchor="end"))
P.append(text(bx_ + aw / 2, by_ + ah + 30, "RL 训练步数", 13.5, fill=MUTED, anchor="middle"))
P.append(text(qx + 22, py + ph - 14, "柱高为示意；论文：从几百到几千个推理 token", 12.5, fill=FAINT))

# ---------------- panel 3: aha moment ----------------
rx = qx + pw + 20
rw = W - 60 - rx
P.append(rect(rx, py, rw, ph, ORANGE_LL, ORANGE, 1.6, 12))
P.append(text(rx + 22, py + 34, "③ “aha moment”（表 3）", 17, weight=700, fill=ORANGE))
P.append(text(rx + 22, py + 58, "出现在训练中途的某个版本", 13, fill=MUTED))
P.append(rect(rx + 22, py + 76, rw - 44, 210, "#FFFFFF", ORANGE, 1.2, 8))
P.append(text(rx + 38, py + 104, ["Question: If a > 1, then the sum of", "the real solutions of √(a − √(a + x)) = x", "is equal to", "Response: <think> … squaring both …",
                                    "**Wait, wait. Wait. That's an aha**", "**moment I can flag here.**", "Let's reevaluate this step-by-step …"], 13, family=MONO, lh=1.62))
P.append(text(rx + 22, py + 318, ["模型用拟人的语气停下来，回头重新", "检查前面的步骤。反思、换思路都不是", "程序写进去的，是 RL 环境里自己长出来的"], 14, lh=1.6))

# ---------------- bottom: table 2 + drawbacks ----------------
by = 636
P.append(text(60, by, "④ 表 2：R1-Zero 与 o1 对比（推理基准）", 17, weight=700))
cols = ["模型", "AIME pass@1", "AIME cons@64", "MATH-500", "GPQA", "LiveCodeBench", "Codeforces"]
rows = [("OpenAI-o1-mini", "63.6", "80.0", "90.0", "60.0", "53.8", "1820", MUTED),
        ("OpenAI-o1-0912", "74.4", "83.3", "94.8", "77.3", "63.4", "1843", MUTED),
        ("DeepSeek-R1-Zero", "71.0", "86.7", "95.9", "73.3", "50.0", "1444", ORANGE)]
xs = [60, 300, 430, 570, 680, 770, 920]
tw = 1000
P.append(rect(60, by + 14, tw, 34, PANEL2, "none", 0, 6))
for x, c in zip(xs, cols):
    P.append(text(x + 12, by + 37, c, 13.5, weight=700, fill=MUTED))
for j, r in enumerate(rows):
    y = by + 78 + j * 36
    for k, (x, v) in enumerate(zip(xs, r[:7])):
        P.append(text(x + 12, y, v, 14.5, weight=700 if r[7] == ORANGE else 400, fill=r[7] if k == 0 else (ORANGE if r[7] == ORANGE else INK)))
dx = 60 + tw + 24
P.append(rect(dx, by - 18, W - 60 - dx, 176, PANEL2, LINE, 1.2, 12))
P.append(text(dx + 22, by + 14, "⑤ 缺点：为什么还要做 R1", 17, weight=700))
P.append(text(dx + 22, by + 48, ["· 可读性差：不适合直接给人看", "· 语言混杂：一段思考里中英文夹杂", "→ 用冷启动数据和多阶段训练来修（见 05）"], 14.5, lh=1.65))

P.append(footer(4))
render("04-r1-zero-evolution", "".join(P))
