"""06 · H-JEPA 与分层规划（论文图 15–17）"""
from lib import *

P = [header("高层的“动作”是给低层设的子目标", "§4.6–4.8 · 图 16：高层在抽象表示上做长期预测，低层在细节表示上做短期预测；两层都用 Mode-2 规划", 6, "06 · H-JEPA 与分层规划")]

lx, ly, lw, lh = 60, 175, 1010, 655
P.append(rect(lx, ly, lw, lh, PANEL, LINE, 1.2, 12))
P.append(text(lx + 22, ly + 36, "两层规划（图 16）", 19, weight=800))
P.append(text(lx + 200, ly + 36, "上：JEPA-2，粗、长期　下：JEPA-1，细、短期", 14, fill=MUTED))
low = [150, 360, 570, 780, 990]
TY, LY = ly + 190, ly + 470
# top row
P.append(energy_box(low[4] - 55, TY - 120, 110, 40, "C(s₂[4])", 15))
P.append(line(low[4], TY - 80, low[4], TY - 28, ORANGE, 1.5))
for i, k in enumerate([0, 2, 4]):
    P.append(var_node(low[k], TY, f"s₂[{k}]", "rep", 28, 14))
for a, b in ((0, 2), (2, 4)):
    mx = (low[a] + low[b]) / 2
    P.append(arrow(low[a] + 30, TY, mx - 62, TY, BLUE, 1.8))
    P.append(fn_box(mx - 60, TY - 24, 120, 48, "Pred₂", 15))
    P.append(arrow(mx + 60, TY, low[b] - 30, TY, BLUE, 1.8))
    P.append(rect(mx - 34, TY + 62, 68, 32, "#FFFFFF", INK, 1.6, 6) + ctext(mx, TY + 78, f"a₂[{b}]", 14, family=MATH, weight=700))
    P.append(arrow(mx, TY + 60, mx, TY + 26, INK, 1.5))
    # subgoal: a2[b] -> C(s[b])
    P.append(path(f"M{mx + 34},{TY + 78} C{low[b] - 40},{TY + 90} {low[b]},{TY + 120} {low[b]},{LY - 128}", ORANGE, 1.6, arrow=True, dash="6 5"))
    P.append(energy_box(low[b] - 48, LY - 126, 96, 38, f"C(s[{b}])", 14))
    P.append(line(low[b], LY - 88, low[b], LY - 28, ORANGE, 1.5))
P.append(text(low[1] - 70, TY + 150, "子目标：低层状态要满足的条件", 13.5, fill=ORANGE, weight=700))
# Enc2
P.append(fn_box(low[0] - 50, (TY + LY) / 2 - 22, 100, 44, "Enc₂", 15))
P.append(arrow(low[0], LY - 28, low[0], (TY + LY) / 2 + 24, BLUE, 1.6))
P.append(arrow(low[0], (TY + LY) / 2 - 22, low[0], TY + 30, BLUE, 1.6))
# bottom row
for i, x in enumerate(low):
    P.append(var_node(x, LY, f"s[{i}]", "rep", 28, 14))
    if i < 4:
        mx = (x + low[i + 1]) / 2
        P.append(arrow(x + 30, LY, mx - 50, LY, BLUE, 1.6))
        P.append(fn_box(mx - 48, LY - 22, 96, 44, "Pred₁", 14))
        P.append(arrow(mx + 48, LY, low[i + 1] - 30, LY, BLUE, 1.6))
        P.append(rect(mx - 30, LY + 58, 60, 30, "#FFFFFF", INK, 1.5, 6) + ctext(mx, LY + 73, f"a[{i}]", 14, family=MATH, weight=700))
        P.append(arrow(mx, LY + 56, mx, LY + 24, INK, 1.4))
P.append(var_node(low[0], LY + 120, "x", "obs", 22, 16))
P.append(arrow(low[0], LY + 98, low[0], LY + 30, MUTED, 1.5))
P.append(text(low[0] + 14, LY + 70, "Enc₁", 13, fill=BLUE, weight=700))
P.append(text(lx + 300, ly + lh - 24, "① 高层推断 a₂ 使 C(s₂[4]) 最小 → ② a₂ 成为低层代价 C(s[2])、C(s[4]) → ③ 低层推断 a[0..3]", 13.5, fill=MUTED))
P.append(text(lx + 300, ly + lh - 50, "原文：自顶向下是贪心做法，更好的是两层联合优化", 13.5, fill=ORANGE, weight=700))

rx, rw = 1090, 450
P.append(rect(rx, ly, rw, 300, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 22, ly + 36, "为什么要分层（§4.6）", 18, weight=800))
tree = [(0, "去上班"), (1, "开车去火车站 · 坐火车 …"), (2, "走出家门 · 发动车 · 开车"), (3, "站起来 · 走到门口 · 开门"), (4, "… 毫秒级肌肉控制")]
for i, (d, s) in enumerate(tree):
    y = ly + 76 + i * 36
    P.append(text(rx + 30 + d * 22, y, ("└ " if d else "") + s, 14.5, weight=700 if d == 0 else 400))
P.append(text(rx + 22, ly + 268, wrap("细节轨迹只能短期预测；“大约几点到”可以长期预测。最低层要等看到红绿灯、障碍物才能具体化", rw - 44, 13), 13, fill=MUTED, lh=1.4))

P.append(rect(rx, ly + 320, rw, 335, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 22, ly + 356, "不确定环境里（§4.8，图 17）", 18, weight=800))
bl, yy = bullets(rx + 22, ly + 390, [
    "每一步预测都带潜变量 z，从正则项 R(z) 对应的 Gibbs 分布中采样",
    "每个 z 有 k 个离散取值时，轨迹数随步数 t 按 k^{t} 增长，要像 MCTS 一样定向搜索、剪枝",
    "有多条轨迹后，可最小化平均代价，或平均代价 + 方差（规避风险）",
    "七种不确定性：3 种偶然（随机、混沌、部分可观测）+ 4 种认知（传感器、表示、模型能力、数据量）"], rw - 44, 13.5)
P.append(bl)
P.append(footer(6))
render("06-hierarchy", "".join(P))
