"""02 · Mode-1 / Mode-2 与两者之间的蒸馏（论文图 3–5）"""
from lib import *

P = [header("Mode-2 就是用学出来的世界模型做 MPC", "§3.1：Mode-1 一次前向就出动作；Mode-2 展开世界模型、对动作序列最小化代价；再把 Mode-2 的结果蒸馏成 Mode-1", 2, "02 · 两种模式")]

# Mode-2 chain
bx, by = 60, 175
P.append(rect(bx, by, 1480, 330, PANEL, LINE, 1.2, 12))
P.append(text(bx + 24, by + 36, "Mode-2（图 4）：推理与规划", 19, weight=800))
P.append(text(bx + 300, by + 36, "类比 Kahneman 的“系统 2”；费力，一次只能做一件事", 14, fill=MUTED))
xs = [230, 480, 730, 980, 1230]
labs = ["s[0]", "s[1]", "s[2]", "s[3]", "s[T]"]
sy = by + 190
P.append(var_node(110, sy, "x", "obs", 24, 18))
P.append(arrow(136, sy, xs[0] - 32, sy, BLUE, 1.8))
P.append(text(152, sy - 10, "Enc", 13, fill=BLUE, weight=700))
for i, (x, l) in enumerate(zip(xs, labs)):
    P.append(var_node(x, sy, l, "rep", 30, 15))
    P.append(energy_box(x - 42, sy - 118, 84, 38, f"C({l})", 14))
    P.append(line(x, sy - 30, x, sy - 80, ORANGE, 1.5))
    if i < len(xs) - 1:
        P.append(fn_box(x + 55, sy - 24, 140, 48, "Pred(s, a)", 15))
        P.append(arrow(x + 30, sy, x + 53, sy, BLUE, 1.8))
        P.append(arrow(x + 195, sy, xs[i + 1] - 32, sy, BLUE, 1.8))
        P.append(rect(x + 95, sy + 62, 60, 34, "#FFFFFF", INK, 1.5, 6) + ctext(x + 125, sy + 79, ["a[0]", "a[1]", "a[2]", "a[T-1]"][i], 14, family=MATH, weight=700))
        P.append(arrow(x + 125, sy + 60, x + 125, sy + 26, INK, 1.6))
        P.append(path(f"M{x + 208},{sy - 99} C{x + 222},{sy - 40} {x + 222},{sy + 50} {x + 158},{sy + 78}", ORANGE, 1.6, arrow=True, dash="6 5"))
P.append(text(1320, sy - 92, "总能量", 14, fill=ORANGE, weight=700))
P.append(text(1320, sy - 70, "F = Σ_{t} C(s[t])", 16, fill=ORANGE, weight=700, family=MATH))
P.append(text(1320, sy + 70, "行动者 actor", 14, weight=700))
P.append(text(1320, sy + 92, wrap("沿橙色虚线拿到梯度，改动作序列；收敛后只执行 a[0]，下一回合重来", 180, 13), 13, fill=MUTED))
steps = "① 感知  ② 提出动作序列  ③ 世界模型模拟  ④ 代价求和  ⑤ 梯度下降改动作（必要时重复 ②–⑤）  ⑥ 执行第一个动作  ⑦ 把状态和代价写入短期记忆"
P.append(text(bx + 24, by + 312, steps, 14, fill=INK))

# Mode-1
y2 = 530
P.append(rect(60, y2, 470, 300, "#FFFFFF", LINE, 1.2, 12))
P.append(text(84, y2 + 36, "Mode-1（图 3）：反应式", 19, weight=800))
P.append(var_node(120, y2 + 120, "x", "obs", 24, 18))
P.append(arrow(146, y2 + 120, 196, y2 + 120, BLUE, 1.8))
P.append(var_node(228, y2 + 120, "s[0]", "rep", 30, 15))
P.append(arrow(260, y2 + 120, 300, y2 + 120, INK, 1.8))
P.append(rect(302, y2 + 96, 90, 48, "#FFFFFF", INK, 1.8, 12) + ctext(347, y2 + 120, "A(s)", 16, family=MATH, weight=700))
P.append(arrow(394, y2 + 120, 440, y2 + 120, INK, 1.8))
P.append(text(448, y2 + 125, "a[0]", 16, family=MATH, weight=700))
P.append(text(84, y2 + 190, wrap("策略网络一次前向，不用世界模型也不用代价。代价受动作影响要经过外部世界，世界不可微，梯度只能靠多次试动作来估计，这就是策略梯度：慢，而且可能危险。", 420, 14), 14, fill=MUTED, lh=1.5))

# distillation
P.append(rect(560, y2, 980, 300, "#FFFFFF", LINE, 1.2, 12))
P.append(text(584, y2 + 36, "从 Mode-2 到 Mode-1（图 5）：把规划“编译”成技能", 19, weight=800))
P.append(rect(590, y2 + 70, 250, 80, PANEL2, LINE, 1.2, 10) + ctext(715, y2 + 98, "Mode-2 规划出的最优动作", 14.5, weight=700) + ctext(715, y2 + 126, "ǎ[0], …, ǎ[T]", 16, family=MATH, weight=700))
P.append(energy_box(900, y2 + 86, 190, 48, "D(ǎ[t], A(s[t]))", 15))
P.append(arrow(842, y2 + 110, 898, y2 + 110, ORANGE, 1.8))
P.append(rect(1150, y2 + 70, 360, 80, "#FFFFFF", INK, 1.8, 12) + ctext(1330, y2 + 98, "策略模块 A(s[t])", 15, weight=700) + ctext(1330, y2 + 126, "训练它逼近 ǎ[t]", 13.5, fill=MUTED))
P.append(arrow(1148, y2 + 110, 1092, y2 + 110, INK, 1.8))
bl, _ = bullets(590, y2 + 190, [
    "这是**摊销推断**：把每次都要做的优化，换成一个学好的函数",
    "训练好的策略可以直接用于 Mode-1，也能给 Mode-2 提供初始动作序列，加快优化",
    "类比：学开车时每一步都要想，熟练之后几乎下意识"], 900, 14.5)
P.append(bl)
P.append(footer(2))
render("02-two-modes", "".join(P))
