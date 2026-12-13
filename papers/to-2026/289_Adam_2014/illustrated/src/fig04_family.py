"""04 · 优化器家谱：SGD / 动量 / AdaGrad / RMSProp / Adam / AdaMax；§5 的 AdaGrad 对应与 NGD 关系"""
from lib import *

P = []
P.append(header("优化器家谱：Adam 把“动量”和“按坐标缩放”合在一起，再补上偏差校正",
                "灰 = 前人方法；蓝 = 一阶矩（动量）这一支；黑 = 二阶矩（缩放）这一支；橙 = 本文（Adam、AdaMax）。更新式统一写成逐元素形式",
                4, "相关工作 · §5 / §7.1"))

ty = 172
th = 380
P.append(rect(60, ty, W - 120, th, "#FFFFFF", LINE, 1.2, 12))
P.append(text(84, ty + 36, "① 更新式对照（η 为学习率，所有运算逐元素）", 17, weight=800))

def node(x, y, w, h, name, f1, f2, col, fill):
    return (rect(x, y, w, h, fill, col, 1.6, 10)
            + text(x + 16, y + 30, name, 16.5, weight=800, fill=col if col != LINE else INK)
            + text(x + 16, y + 62, f1, 14.5, family=MATH)
            + text(x + 16, y + 88, f2, 12.5, fill=MUTED))

nw, nh = 330, 104
row1, row2 = ty + 64, ty + 236
P.append(node(84, row1 + 86, nw - 40, nh, "SGD", "θ ← θ − η·g", "所有坐标同一学习率", LINE, PANEL))
P.append(node(450, row1, nw, nh, "动量 / Nesterov", "m ← μm + g；θ ← θ − η·m", "平滑噪声、加速穿越峡谷", BLUE, BLUE_LL))
P.append(node(450, row2, nw, nh, "AdaGrad（Duchi 2011）", "θ ← θ − η·g / √(Σ_{i≤t} g_{i}^{2})", "累加全部历史：擅长稀疏梯度", INK, PANEL2))
P.append(node(820, row2, nw, nh, "RMSProp（Tieleman & Hinton 2012）", "v ← βv + (1−β)g²；θ ← θ − η·g/√v", "滑动平均：擅长非平稳目标", INK, PANEL2))
P.append(node(820, row1, nw, nh, "RMSProp + 动量（Graves 2013）", "对“缩放后的梯度”再做动量", "无偏差校正", INK, PANEL2))
P.append(rect(1190, row1 + 10, 326, 140, ORANGE_LL, ORANGE, 2, 10))
P.append(text(1208, row1 + 42, "Adam（本文）", 18, weight=800, fill=ORANGE))
P.append(text(1208, row1 + 74, "θ ← θ − α · m̂ / (√v̂ + ε)", 15.5, family=MATH, weight=700))
P.append(text(1208, row1 + 102, ["直接用 g 的一、二阶矩估计更新；", "两者都做偏差校正"], 13, fill=MUTED, lh=1.45))
P.append(rect(1190, row2 + 30, 326, nh - 20, "#FFFFFF", ORANGE, 1.6, 10, dash="6 4"))
P.append(text(1208, row2 + 60, "AdaMax（§7.1）", 16.5, weight=800, fill=ORANGE))
P.append(text(1208, row2 + 88, "u ← max(β₂u, |g|)；θ ← θ − α̂·m/u", 14, family=MATH))
# arrows
P.append(poly_arrow([(374 + 0, row1 + 120), (412, row1 + 120), (412, row1 + 52), (446, row1 + 52)], BLUE, 2))
P.append(poly_arrow([(412, row1 + 120), (412, row2 + 52), (446, row2 + 52)], INK, 1.8))
P.append(arrow(780, row2 + 52, 816, row2 + 52, INK, 1.8))
P.append(text(783, row2 + 40, "EMA", 12, fill=MUTED))
P.append(arrow(985, row2, 985, row1 + nh + 4, INK, 1.8))
P.append(text(993, row2 - 20, "+ 动量", 12, fill=MUTED))
P.append(arrow(780, row1 + 30, 816, row1 + 30, BLUE, 1.8))
P.append(poly_arrow([(1150, row1 + 52), (1170, row1 + 52), (1170, row1 + 70), (1186, row1 + 70)], ORANGE, 2.2))
P.append(poly_arrow([(1150, row2 + 52), (1170, row2 + 52), (1170, row1 + 100), (1186, row1 + 100)], ORANGE, 2.2))
P.append(arrow(1353, row1 + 150, 1353, row2 + 26, ORANGE, 1.8))
P.append(text(1364, row1 + 184, "L² 换成 L^{∞}", 12, fill=ORANGE, weight=700))
P.append(text(84, ty + th - 18, "与“RMSProp + 动量”的两点区别（§5）：① Adam 的动量直接作用在梯度的一阶矩上，而不是缩放后的梯度；② RMSProp 没有偏差校正，β₂ 接近 1 时步子会很大、经常发散", 13.5, fill=MUTED))

# ---------- bottom left: AdaGrad correspondence ----------
by = ty + th + 20
bh = H - 60 - by
cw = (W - 120 - 20) / 2
x = 60
P.append(rect(x, by, cw, bh, ORANGE_LL, ORANGE, 1.4, 12))
P.append(text(x + 24, by + 36, "② §5：AdaGrad 是 Adam 的一个极限", 17, weight=800, fill=ORANGE))
P.append(text(x + 24, by + 70, "取 β₁ = 0，β₂ → 1⁻，α_{t} = α·t^{−1/2}，则 lim v̂_{t} = t^{−1} Σ g_{i}^{2}：", 15))
P.append(text(x + 24, by + 104, "θ − α t^{−1/2} · g_{t} / √(t^{−1}Σ g_{i}^{2})  =  θ − α · g_{t} / √(Σ g_{i}^{2})", 15, family=MATH, weight=700))
P.append(text(x + 24, by + 140, ["这一对应只在有偏差校正时成立。不校正（像 RMSProp）时 β₂ 无限接近 1",
                                 "会带来无限大的偏差和无限大的更新。"], 14, lh=1.55))
P.append(rect(x + 20, by + bh - 74, cw - 40, 56, "#FFFFFF", ORANGE, 1, 8))
P.append(text(x + 38, by + bh - 50, "自己算：50 步稀疏梯度后两者参数差 5.7×10⁻¹⁰；同一设置去掉校正，", 13.5, weight=600))
P.append(text(x + 38, by + bh - 28, "第一步移动 3162，而 AdaGrad 只移动 0.1", 13.5, weight=600))

# ---------- bottom right: others ----------
x = 60 + cw + 20
P.append(rect(x, by, cw, bh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(x + 24, by + 36, "③ §5 提到的其他方法", 17, weight=800))
oth = [("自然梯度 NGD", "v̂ 近似 Fisher 信息矩阵的对角；Adam 用其逆的平方根做预条件，比 NGD 更保守"),
       ("vSGD / AdaDelta / 自然牛顿", "都从一阶信息估计曲率来定步长"),
       ("SFO（Sohl-Dickstein 2014）", "minibatch 拟牛顿法；内存随数据分块数线性增长，GPU 上常放不下"),
       ("AdaMax", "把 L² 换成 L^{∞} 范数，得到不需偏差校正的 u_{t}（第 5 页）")]
for k, (a, b) in enumerate(oth):
    yy = by + 74 + k * 50
    P.append(text(x + 24, yy, a, 14.5, weight=800, fill=ORANGE if k == 3 else INK))
    P.append(text(x + 24, yy + 24, b, 13.5, fill=MUTED))

P.append(footer(4))
render("04-optimizer-family", "".join(P))
