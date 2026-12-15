"""04 · 防坍缩：平凡解、三处不对称、EMA 动量、与其他防坍缩路线对比"""
from lib import *

P = []
P.append(header("不加任何正则项，靠“不对称”防止坍缩",
                "JEPA 和 JEA 一样有平凡解；I-JEPA 用 EMA 目标编码器 + 停止梯度 + 单侧预测器挡住它（论文 §2、§3、附录 B）",
                4, "04 · 防坍缩"))

TOP, TH = 176, 440
# ---------------- panel 1: trivial solution ----------------
x1, w1 = 60, 470
P.append(rect(x1, TOP, w1, TH, PANEL, LINE, 1.2, 12))
P.append(text(x1 + 20, TOP + 32, "① 平凡解：什么都不学，损失也是 0", 17, weight=800))
cx = x1 + 40
yy = TOP + 66
P.append(box(cx, yy, 130, 46, "上下文编码器", 14, "#FFFFFF", FAINT, 1.4, 10, MUTED, 600))
P.append(box(cx + 260, yy, 130, 46, "目标编码器", 14, "#FFFFFF", FAINT, 1.4, 10, MUTED, 600))
P.append(arrow(cx + 65, yy + 48, cx + 65, yy + 90, FAINT, 1.6))
P.append(arrow(cx + 325, yy + 48, cx + 325, yy + 90, FAINT, 1.6))
P.append(chip(cx + 15, yy + 92, 100, 34, "常数 c", PANEL2, LINE, MUTED, 15, 700))
P.append(chip(cx + 275, yy + 92, 100, 34, "常数 c", PANEL2, LINE, MUTED, 15, 700))
P.append(arrow(cx + 65, yy + 128, cx + 65, yy + 160, FAINT, 1.6))
P.append(box(cx, yy + 162, 130, 40, "预测器 → c", 14, "#FFFFFF", FAINT, 1.4, 10, MUTED, 600))
P.append(rect(cx + 150, yy + 230, 120, 40, "#FFFFFF", INK, 1.6, 6))
P.append(ctext(cx + 210, yy + 250, "‖c − c‖² = 0", 15, family=MATH, weight=700))
P.append(path(f"M{cx+65},{yy+204} L{cx+160},{yy+230}", FAINT, 1.4))
P.append(path(f"M{cx+325},{yy+128} L{cx+260},{yy+230}", FAINT, 1.4))
P.append(text(x1 + 20, TOP + TH - 46, wrap("编码器不管看到什么都输出同一个向量，预测永远“正确”。"
                                          "目标先做 layer norm 也没用：常数向量归一化后是全 0（本文代码第 3 部分）", w1 - 40, 13.5),
              13.5, fill=MUTED))

# ---------------- panel 2: three asymmetries ----------------
x2, w2 = 550, 560
P.append(rect(x2, TOP, w2, TH, "#FFFFFF", LINE, 1.2, 12))
P.append(text(x2 + 20, TOP + 32, "② I-JEPA 的三处不对称", 17, weight=800))
items = [
    ("只有上下文分支回传梯度", "目标编码器在 torch.no_grad() 下前向，目标不随当前一步的参数一起滑向常数",
     "train.py:296"),
    ("目标编码器是 EMA，比上下文编码器慢半拍", "每步把上下文编码器的权重按 1 − m 的比例混进来；动量 0.996 时约等于最近 250 步的平均",
     "train.py:332–336"),
    ("只有上下文分支有预测器", "两边结构不同，没法靠“两边一起输出同一个常数”的对称解逃掉",
     "train.py:305–308"),
]
yy = TOP + 70
for i, (a, b, c) in enumerate(items):
    P.append(step_badge(x2 + 36, yy + 8, i + 1, ORANGE if i < 2 else BLUE))
    P.append(text(x2 + 62, yy + 14, a, 15.5, weight=800, fill=ORANGE if i < 2 else BLUE))
    ls = wrap(b, w2 - 90, 13.5)
    P.append(text(x2 + 62, yy + 40, ls, 13.5, fill=INK, lh=1.45))
    P.append(text(x2 + 62, yy + 40 + 13.5 * 1.45 * len(ls) + 4, "官方代码 " + c, 12, fill=FAINT, family=MONO))
    yy += 100
P.append(text(x2 + 20, TOP + TH - 22, "和 BYOL、DINO、data2vec 同一类做法；附录 B 承认其原理只在简化设定下被理解", 12.5, fill=MUTED))

# ---------------- panel 3: EMA schedule ----------------
x3 = 1130
w3 = W - 60 - x3
P.append(rect(x3, TOP, w3, TH, "#FFFFFF", LINE, 1.2, 12))
P.append(text(x3 + 20, TOP + 32, "③ EMA 动量 m：0.996 → 1.0", 17, weight=800))
P.append(text(x3 + 20, TOP + 54, "线性增加（附录 A.1）；1/(1−m) ≈ 目标编码器平均了多少步", 12.5, fill=MUTED))
ax, ay, aw, ah = x3 + 70, TOP + 100, w3 - 110, 230
P.append(line(ax, ay + ah, ax + aw, ay + ah, INK, 1.2))
P.append(line(ax, ay, ax, ay + ah, INK, 1.2))
for v, lab in [(0.996, "0.996"), (0.998, "0.998"), (1.0, "1.000")]:
    yv = ay + ah - (v - 0.996) / 0.004 * ah
    P.append(line(ax - 4, yv, ax + aw, yv, LINE, 1, dash="3 4"))
    P.append(text(ax - 8, yv + 4, lab, 12, fill=MUTED, anchor="end", family=MONO))
P.append(path(f"M{ax},{ay+ah} L{ax+aw},{ay}", ORANGE, 2.6))
for frac, mem in [(0.0, "250 步"), (0.5, "500 步"), (0.9, "2500 步"), (1.0, "∞")]:
    px = ax + frac * aw
    py = ay + ah - frac * ah
    P.append(circle(px, py, 5, ORANGE, ORANGE))
    dx, dy, anc = {0.0: (10, -12, "start"), 0.5: (10, 22, "start"), 0.9: (-10, -10, "end"), 1.0: (-8, -14, "end")}[frac]
    P.append(text(px + dx, py + dy, mem, 12.5, fill=ORANGE, weight=700, anchor=anc))
P.append(text(ax, ay + ah + 22, "训练开始", 12, fill=MUTED))
P.append(text(ax + aw, ay + ah + 22, "训练结束", 12, fill=MUTED, anchor="end"))
P.append(text(x3 + 20, TOP + TH - 46, wrap("越到后期目标越稳；最后几乎冻结。步数为示意（本文代码第 4 部分）", w3 - 40, 13), 13, fill=MUTED))

# ---------------- bottom: three routes ----------------
by = TOP + TH + 30
P.append(text(60, by + 8, "防坍缩的三条路线：I-JEPA 走的不是 LeCun 2022 年主推的那条", 17, weight=800))
routes = [
    ("正则化：VICReg", "LeCun 2022（309 号）主推", "方差项、协方差项直接要求表示有信息量；不需要 EMA", INK, "#FFFFFF", LINE),
    ("架构不对称：EMA + stop-grad", "I-JEPA 2023 · BYOL · DINO · data2vec", "没有显式损失项；经验上有效，没有理论保证", ORANGE, ORANGE_LL, ORANGE),
    ("正则化：SIGReg", "LeJEPA 2025（318 号）", "约束嵌入分布接近各向同性高斯，去掉 EMA 和 stop-grad", INK, "#FFFFFF", LINE),
]
cw = (W - 120 - 2 * 20 - 40) / 3
for i, (a, b, c, col, f, s) in enumerate(routes):
    x = 60 + i * (cw + 40)
    P.append(rect(x, by + 26, cw, 130, f, s, 1.8 if col == ORANGE else 1.2, 12))
    P.append(text(x + 20, by + 60, a, 17, weight=800, fill=col))
    P.append(text(x + 20, by + 84, b, 13, fill=MUTED))
    P.append(text(x + 20, by + 116, wrap(c, cw - 40, 14), 14, fill=INK, lh=1.45))
    if i < 2:
        P.append(arrow(x + cw + 6, by + 100, x + cw + 34, by + 100, FAINT, 1.6))
P.append(footer(4))
render("04-collapse-ema", "".join(P))
