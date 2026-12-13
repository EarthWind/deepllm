"""06 · 专家专精分析（§4.5，图 4、图 5、图 6）"""
from lib import *

P = []
P.append(header("专家专精分析：路由专家更难替代，少激活几个也够用",
                "§4.5，对象是表 1 的 DeepSeekMoE 2B（1 共享 + 63 选 7）。橙 = DeepSeekMoE；灰 = GShard。曲线数值为读图近似，原文只给图",
                6, "分析 · §4.5"))


def axes(x, y, w, h, xs, xlabels, ymin, ymax, yticks, xtitle, ytitle):
    out = [rect(x, y, w, h, "#FFFFFF", LINE, 1, 0)]
    for t in yticks:
        yy = y + h - (t - ymin) / (ymax - ymin) * h
        out.append(line(x, yy, x + w, yy, PANEL2, 1))
        out.append(text(x - 8, yy + 4, f"{t:g}", 11.5, fill=MUTED, anchor="end"))
    for xv, lb in zip(xs, xlabels):
        out.append(text(x + xv * w, y + h + 18, lb, 12, fill=MUTED, anchor="middle"))
    out.append(text(x + w / 2, y + h + 38, xtitle, 12.5, fill=MUTED, anchor="middle"))
    out.append(text(x - 40, y + h / 2, ytitle, 12.5, fill=MUTED, anchor="middle", rotate=-90))
    return "".join(out)


def series(x, y, w, h, xs, ys, ymin, ymax, col, marker="o"):
    pts = [(x + xv * w, y + h - (v - ymin) / (ymax - ymin) * h) for xv, v in zip(xs, ys)]
    d = "M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in pts)
    out = [path(d, col, 2.4)]
    for a, b in pts:
        out.append(circle(a, b, 4.5, col, col, 1))
    return "".join(out), pts


ty = 172
cw = (W - 120 - 2 * 20) / 3
ch = 568
# ---------- panel 1: Fig 4 ----------
x1 = 60
P.append(card(x1, ty, cw, ch, "① 关掉最受青睐的路由专家（图 4）", "每个 token 屏蔽概率最高的一部分路由专家，再从剩下的选 top-K"))
gx, gy, gw, gh = x1 + 70, ty + 100, cw - 110, 230
xs = [0, .25, .5, .75, 1]
P.append(axes(gx, gy, gw, gh, xs, ["0", "1/16", "2/16", "3/16", "4/16"], 1, 10, [2, 4, 6, 8, 10], "被屏蔽的 top 路由专家比例", "Pile loss"))
s, pd = series(gx, gy, gw, gh, xs, [1.81, 7.5, 8.2, 8.7, 9.05], 1, 10, ORANGE)
P.append(s)
s, pg = series(gx, gy, gw, gh, xs, [1.81, 5.6, 7.5, 7.6, 7.7], 1, 10, FAINT)
P.append(s)
P.append(text(gx + gw - 6, pd[-1][1] - 12, "DeepSeekMoE", 12.5, fill=ORANGE, weight=700, anchor="end"))
P.append(text(gx + gw - 6, pg[-1][1] + 22, "GShard×1.5", 12.5, fill=MUTED, weight=700, anchor="end"))
s, _ = bullets(x1 + 20, gy + gh + 70, ["不屏蔽时两者 Pile loss 都是 1.808，故选 GShard×1.5",
                                       "DeepSeekMoE 掉得更狠：每个路由专家更不可替代，冗余更少",
                                       "GShard×1.5 专家间冗余多，能“缓冲”掉一部分损失"], cw - 44, 13.5, gap=4)
P.append(s)

# ---------- panel 2: Fig 5 ----------
x2 = x1 + cw + 20
P.append(card(x2, ty, cw, ch, "② 少激活几个路由专家（图 5）", "共享专家保留，路由激活数从 7 减到 3，不重新训练", accent=ORANGE))
gx, gy = x2 + 70, ty + 100
xs5 = [0, .25, .5, .75, 1]
P.append(axes(gx, gy, gw, gh, xs5, ["3", "4", "5", "6", "7"], 1.80, 1.97, [1.80, 1.84, 1.88, 1.92, 1.96], "激活的路由专家数", "Pile loss"))
s, p5 = series(gx, gy, gw, gh, xs5, [1.956, 1.867, 1.831, 1.814, 1.808], 1.80, 1.97, ORANGE)
P.append(s)
yg = gy + gh - (1.867 - 1.80) / 0.17 * gh
P.append(line(gx, yg, gx + gw, yg, MUTED, 1.4, dash="5 4"))
P.append(text(gx + gw - 6, yg - 8, "GShard（全 top-2）1.867", 12, fill=MUTED, weight=700, anchor="end"))
P.append(circle(p5[1][0], p5[1][1], 9, "none", ORANGE, 2))
s, _ = bullets(x2 + 20, gy + gh + 70, ["只激活 4 个路由专家（+1 共享）就与 GShard 持平",
                                       "此时激活专家参数是 GShard 的 5/8（自己算）",
                                       "论文的解释：组合更灵活，所需知识取得更准"], cw - 44, 13.5, gap=4)
P.append(s)

# ---------- panel 3: Fig 6 ----------
x3 = x2 + cw + 20
P.append(card(x3, ty, cw, ch, "③ 从头训一个“半激活”模型（图 6）", "1 共享 + 63 选 3：激活专家参数只有 GShard 的一半", accent=ORANGE))
bench = [("HellaSwag", 50.5, 52), ("PIQA", 70.6, 71.5), ("ARC-easy", 43.9, 48), ("ARC-chal.", 31.6, 33), ("TriviaQA", 10.2, 16), ("NQ", 3.2, 5.3)]
bx, by0, bw2 = x3 + 120, ty + 96, cw - 200
for k, (n, g, d) in enumerate(bench):
    y = by0 + k * 40
    P.append(text(bx - 10, y + 17, n, 13, anchor="end", weight=600))
    P.append(hbar(bx, y + 2, bw2, 14, g / 80, FAINT, f"{g}", 11.5, lcolor=MUTED, weight=600))
    P.append(hbar(bx, y + 18, bw2, 14, d / 80, ORANGE, f"≈{d}", 11.5, lcolor=ORANGE))
ly = by0 + 6 * 40 + 6
P.append(rect(x3 + 20, ly, 14, 12, FAINT, "none", 0, 2))
P.append(text(x3 + 42, ly + 11, "GShard（0 + 16 选 2，表 1 原值）", 12.5))
P.append(rect(x3 + 20, ly + 22, 14, 12, ORANGE, "none", 0, 2))
P.append(text(x3 + 42, ly + 33, "DeepSeekMoE 1 + 63 选 3（读图近似）", 12.5))
s, _ = bullets(x3 + 20, ly + 70, ["专家总参数相同、激活专家参数减半，6 项全部高于 GShard",
                                  "论文的结论：激活专家里“有效参数”的比例比 GShard 高得多"], cw - 44, 13.5, gap=4)
P.append(s)

# ---------- bottom ----------
by = ty + ch + 20
P.append(rect(60, by, W - 120, H - 60 - by, ORANGE_LL, ORANGE, 1.4, 12))
P.append(text(84, by + 32, "另外一项（§4.5）：关掉共享专家、多开 1 个路由专家（计算量不变），Pile loss 从 1.808 升到 2.414 —— 共享专家装的通用知识，路由专家替代不了（第 3 页）", 15, weight=700))
P.append(text(84, by + 58, "三组证据合起来支撑论文的主张：DeepSeekMoE 的路由专家冗余更少、专精程度更高。注意这些都是 2B、100B token 规模上的观察", 13.5, fill=MUTED))

P.append(footer(6))
render("06-specialization", "".join(P))
