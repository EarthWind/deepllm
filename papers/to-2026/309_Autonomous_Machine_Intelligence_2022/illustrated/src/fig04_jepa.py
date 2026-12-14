"""04 · JEPA（论文图 12，式 10–12）与两条表示多模态的途径"""
from lib import *

P = [header("JEPA：只预测 y 的表示，不预测 y 本身", "§4.4 · 图 12：能量 = 表示空间里的预测误差；编码器可以丢掉预测不了的细节", 4, "04 · JEPA")]

lx, ly, lw, lh = 60, 175, 700, 655
P.append(rect(lx, ly, lw, lh, PANEL, LINE, 1.2, 12))
P.append(text(lx + 22, ly + 36, "结构", 19, weight=800))
P.append(jepa(lx + 70, ly + 60, 1.0))
P.append(text(lx + 22, ly + 490, "E_{w}(x, y, z) = D(s_{y}, Pred(s_{x}, z))", 18, family=MATH, fill=ORANGE, weight=700))
P.append(text(lx + 22, ly + 524, "F_{w}(x, y) = min_{z} D(s_{y}, Pred(s_{x}, z))", 18, family=MATH, fill=ORANGE, weight=700))
bl, _ = bullets(lx + 22, ly + 562, [
    "两个编码器**不必相同**，可以不共享参数，x、y 可以是不同模态（如视频和音频）",
    "简化版本：没有预测器（强制 s_{x} = s_{y}）、预测器无潜变量，或只用离散 z"], lw - 44, 14.5)
P.append(bl)
P.append(legend(lx + 400, ly + 36, [("obs", "观测"), ("rep", "表示"), ("latent", "潜变量"), ("energy", "能量项")], 13, 14))

rx, rw = 790, 750
P.append(text(rx, ly + 26, "一个 x 对应多个 y：两条途径", 19, weight=800))
# route 1: invariance
P.append(rect(rx, ly + 46, rw, 220, "#FFFFFF", LINE, 1.2, 12))
P.append(tag(rx + 20, ly + 64, "途径 1", fill=BLUE, size=13))
P.append(text(rx + 100, ly + 82, "编码器的不变性", 17, weight=800, fill=BLUE))
for i, lab in enumerate(["y₁：树叶这样晃", "y₂：树叶那样晃", "y₃：涟漪不同"]):
    yy = ly + 118 + i * 44
    P.append(rect(rx + 24, yy, 190, 34, PANEL2, LINE, 1.2, 8) + ctext(rx + 119, yy + 17, lab, 13.5))
    P.append(path(f"M{rx + 216},{yy + 17} C{rx + 290},{yy + 17} {rx + 290},{ly + 179} {rx + 330},{ly + 179}", MUTED, 1.4, arrow=True))
P.append(fn_box(rx + 334, ly + 155, 96, 48, "Enc_{y}", 16))
P.append(arrow(rx + 432, ly + 179, rx + 470, ly + 179, BLUE, 1.8))
P.append(var_node(rx + 498, ly + 179, "s_{y}", "rep", 26, 16))
P.append(text(rx + 540, ly + 150, wrap("同一个 s_{y} → 能量完全相同", 200, 14), 14, fill=BLUE, weight=700))
P.append(text(rx + 540, ly + 196, wrap("“失去了生成输出的能力，但获得了表示多模态依赖的有力方法”", 195, 13), 13, fill=MUTED, lh=1.4))

# route 2: latent
y2 = ly + 282
P.append(rect(rx, y2, rw, 373, "#FFFFFF", LINE, 1.2, 12))
P.append(tag(rx + 20, y2 + 18, "途径 2", fill=BLUE, size=13))
P.append(text(rx + 100, y2 + 36, "预测器的潜变量 z", 17, weight=800, fill=BLUE))
P.append(text(rx + 20, y2 + 72, wrap("z 遍历集合 Z，预测器给出一组合理预测 {Pred(s_{x}, z), z ∈ Z}。论文的例子：车驶向岔路口，s 只记位置、方向、速度，路边的树被编码器忽略；z = 0 左支，z = 1 右支。", rw - 40, 14.5), 14.5, lh=1.5))
# fork sketch
fx, fy = rx + 40, y2 + 160
P.append(path(f"M{fx},{fy + 120} L{fx + 120},{fy + 120}", INK, 6))
P.append(path(f"M{fx + 120},{fy + 120} C{fx + 170},{fy + 120} {fx + 190},{fy + 50} {fx + 260},{fy + 40}", INK, 6))
P.append(path(f"M{fx + 120},{fy + 120} C{fx + 170},{fy + 120} {fx + 190},{fy + 190} {fx + 260},{fy + 200}", INK, 6))
P.append(rect(fx + 40, fy + 108, 36, 24, BLUE_L, BLUE, 1.6, 5))
P.append(text(fx + 58, fy + 160, "s_{x}", 14, family=MATH, fill=BLUE, anchor="middle", weight=700))
P.append(text(fx + 270, fy + 44, "z = 0 → s̃_{y}", 14, family=MATH, fill=BLUE, weight=700))
P.append(text(fx + 270, fy + 204, "z = 1 → s̃_{y}", 14, family=MATH, fill=BLUE, weight=700))
# energy table from toy code
tx, ty = rx + 440, y2 + 150
P.append(text(tx, ty, "示意：s_{x} = 0，左 −1、右 +1", 14, weight=700))
rows = [("s_{y}", "F", "ž"), ("−1.0", "0.00", "0"), ("−0.5", "0.25", "0"), ("0.0", "1.00", "0"), ("+0.5", "0.25", "1"), ("+1.0", "0.00", "1")]
for i, r in enumerate(rows):
    yy = ty + 18 + i * 30
    fill = PANEL2 if i == 0 else ("#FFFFFF" if i % 2 else PANEL)
    P.append(rect(tx, yy, 270, 30, fill, LINE, 0.8, 0))
    for j, c in enumerate(r):
        col = ORANGE if (j == 1 and i > 0) else INK
        P.append(ctext(tx + 45 + j * 90, yy + 15, c, 14, fill=col, weight=700 if i == 0 else 500, family=MATH if i == 0 else FONT))
P.append(text(tx, ty + 214, "本文代码第 1 部分的输出", 12.5, fill=FAINT))
P.append(footer(4))
render("04-jepa", "".join(P))
