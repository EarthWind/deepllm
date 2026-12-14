"""05 · 非对比训练 JEPA：四条准则（图 13）、潜变量坍缩、VICReg（图 14）"""
from lib import *

P = [header("防坍缩：表示要信息多，潜变量要信息少", "§4.5：四条准则；VICReg 在维度之间做对比，而不是在样本之间做对比", 5, "05 · 训练 JEPA")]

# ---- left: four criteria on the JEPA
lx, ly, lw, lh = 60, 175, 560, 655
P.append(rect(lx, ly, lw, lh, PANEL, LINE, 1.2, 12))
P.append(text(lx + 22, ly + 36, "四条准则（图 13）", 19, weight=800))
P.append(jepa(lx + 30, ly + 40, 0.88, labels=False))
def badge(x, y, n):
    return step_badge(x, y, n, INK, 14)
P.append(badge(lx + 125, ly + 160, 1))
P.append(badge(lx + 475, ly + 160, 2))
P.append(badge(lx + 415, ly + 52, 3))
P.append(badge(lx + 300, ly + 300, 4))
items = [("1", "最大化 s_{x} 关于 x 的信息量", "防信息坍缩"),
         ("2", "最大化 s_{y} 关于 y 的信息量", "防信息坍缩"),
         ("3", "让 s_{y} 容易从 s_{x} 预测", "= 能量项 D"),
         ("4", "最小化潜变量 z 的信息量", "防潜变量坍缩")]
y = ly + 410
for n, s, why in items:
    P.append(step_badge(lx + 36, y, int(n), INK, 13))
    P.append(text(lx + 60, y + 6, s, 15.5, weight=600))
    P.append(text(lx + lw - 22, y + 6, why, 13.5, fill=ORANGE if n == "3" else MUTED, anchor="end", weight=700))
    y += 44
P.append(text(lx + 22, y + 20, wrap("1、2 防止编码器输出常数；4 防止预测器“抄” z。也可用对比方法训练 JEPA，但相关维度是 s_{y} 的维度，仍嫌太高。", lw - 44, 13.5), 13.5, fill=MUTED, lh=1.5))

# ---- middle: latent collapse
mx, mw = 645, 420
P.append(rect(mx, ly, mw, lh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(mx + 22, ly + 36, "为什么要限制 z（思想实验）", 19, weight=800))
P.append(text(mx + 22, ly + 74, wrap("设 z 与 s_{y} 同维，预测器忽略 s_{x}，直接输出 s̃_{y} = z。对任何 s_{y}，令 z = s_{y} 就能让能量为 0：能量面完全平了。", mw - 44, 14.5), 14.5, lh=1.5))
P.append(rect(mx + 22, ly + 168, mw - 44, 40, PANEL2, LINE, 1, 8))
P.append(ctext(mx + mw / 2, ly + 188, "示意：z 不受约束时，任意 s_{y} 的能量都是 0", 13.5, fill=MUTED))
P.append(text(mx + 22, ly + 246, "限制 z 的四类办法（§4.5）", 16, weight=800))
regs = [("离散", "z 取 K 个值 → 最多 K 个零能量点（K 个二次井）", "VQ-VAE"),
        ("低维", "z 是 d 维 → 预测最多铺成一个 d 维流形", "隐式降秩 AE"),
        ("稀疏", "加 L1 正则 R(z) → 低能量区是低维子空间的并", "稀疏编码、LISTA"),
        ("加噪声", "z 从熵最大化的分布采样", "VAE、带噪 AE")]
y = ly + 270
for k, s, ex in regs:
    P.append(rect(mx + 22, y, mw - 44, 84, "#FFFFFF", LINE, 1.1, 10))
    P.append(tag(mx + 36, y + 12, k, fill=ORANGE, size=13))
    P.append(text(mx + 130, y + 30, ex, 13, fill=MUTED))
    P.append(text(mx + 36, y + 62, wrap(s, mw - 64, 13.5), 13.5, lh=1.4))
    y += 94

# ---- right: VICReg
rx, rw = 1090, 450
P.append(rect(rx, ly, rw, lh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 22, ly + 36, "准则 1、2 的实现：VICReg（图 14）", 19, weight=800))
P.append(var_node(rx + 60, ly + 110, "s_{y}", "rep", 24, 15))
P.append(arrow(rx + 86, ly + 110, rx + 120, ly + 110, BLUE, 1.6))
P.append(fn_box(rx + 122, ly + 86, 110, 48, "expander", 14))
P.append(arrow(rx + 234, ly + 110, rx + 266, ly + 110, BLUE, 1.6))
P.append(var_node(rx + 292, ly + 110, "v_{y}", "rep", 24, 15))
P.append(text(rx + 330, ly + 104, "更高维", 13, fill=MUTED))
P.append(text(rx + 330, ly + 124, "批次统计", 13, fill=MUTED))
terms = [("V 方差", "每个分量在批次内的标准差不低于阈值"),
         ("I 不变", ["预测误差 D(s_{y}, s̃_{y})", "最简单时：||s_{y} − s_{x}||²"]),
         ("C 协方差", "不同分量之间的协方差推向 0，去相关")]
y = ly + 162
for k, s in terms:
    P.append(energy_box(rx + 22, y, 96, 34, k, 14))
    P.append(text(rx + 132, y + 14, s if isinstance(s, list) else wrap(s, rw - 160, 13.5), 13.5, lh=1.4))
    y += 64
# toy bars
P.append(text(rx + 22, ly + 382, "示意：同一个 VICReg 损失看两个批次", 14.5, weight=700))
rows = [("正常表示", 0.040, 0.048), ("坍缩为常数", 0.000, 1.980)]
y = ly + 410
for name, inv, var in rows:
    P.append(text(rx + 22, y + 18, name, 14, weight=700))
    P.append(text(rx + 120, y + 18, "不变", 12.5, fill=MUTED))
    P.append(hbar(rx + 160, y + 6, 220, 16, inv / 2.0, ORANGE_L, f"{inv:.3f}", 12.5))
    P.append(text(rx + 120, y + 46, "方差", 12.5, fill=MUTED))
    P.append(hbar(rx + 160, y + 34, 220, 16, var / 2.0, ORANGE, f"{var:.3f}", 12.5))
    y += 72
P.append(text(rx + 22, y + 10, wrap("只看不变项，坍缩是“完美解”；方差项把它挡住。数字来自本文代码第 3 部分。", rw - 44, 13), 13, fill=MUTED, lh=1.45))
P.append(rect(rx + 22, ly + 588, rw - 44, 50, BLUE_LL, "none", 0, 8))
P.append(text(rx + 36, ly + 618, "对比方法：样本之间要不同 · VICReg：维度之间要不同", 14, fill=BLUE, weight=700))
P.append(footer(5))
render("05-training-jepa", "".join(P))
