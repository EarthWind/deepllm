"""02 · 可预测扩展：§3.1 loss 外推（Figure 1）、§3.2 HumanEval 外推（Figure 2）、Hindsight Neglect（Figure 3）
曲线为示意：形状与坐标范围依原图，点位不是原始数据。"""
import math
from lib import *

P = []
P.append(header("可预测扩展：先用小模型画出曲线，再看 GPT-4 是否落在线上",
                "灰点 = 同方法训练的小模型；虚线 = 只用小模型拟合的幂律；橙点 = GPT-4（§3，Figure 1–3；曲线为示意，非原始数据）",
                2, "方法核心"))


def plot(x0, y0, w, h, title, sub, ylab, xticks, fn, pts_x, gpt_dy, note):
    out = [rect(x0, y0, w, h, "#FFFFFF", LINE, 1.4, 14),
           text(x0 + 22, y0 + 32, title, 17, weight=700), text(x0 + 22, y0 + 54, sub, 12.5, fill=MUTED)]
    ax, ay, aw, ah = x0 + 70, y0 + 80, w - 110, h - 170
    out.append(line(ax, ay + ah, ax + aw, ay + ah, INK, 1.4))
    out.append(line(ax, ay, ax, ay + ah, INK, 1.4))
    out.append(text(ax - 12, ay + ah / 2, ylab, 12.5, fill=MUTED, anchor="middle", rotate=-90))
    n = len(xticks)
    for i, t in enumerate(xticks):
        xx = ax + aw * i / (n - 1)
        out.append(line(xx, ay + ah, xx, ay + ah + 5, INK, 1.2))
        out.append(text(xx, ay + ah + 22, t, 12, fill=MUTED, anchor="middle"))
    out.append(text(ax + aw / 2, ay + ah + 44, "训练计算量（归一化：GPT-4 = 1，对数轴）", 12.5, fill=MUTED, anchor="middle"))
    # fitted curve
    d = []
    for i in range(61):
        u = i / 60
        d.append(f"{'M' if i == 0 else 'L'}{ax + aw * u:.1f},{ay + ah * fn(u):.1f}")
    out.append(path(" ".join(d), FAINT, 2.2, dash="7 6"))
    for u in pts_x:
        out.append(circle(ax + aw * u, ay + ah * fn(u), 6.5, "#FFFFFF", MUTED, 2))
    gx, gy = ax + aw, ay + ah * fn(1.0) + gpt_dy
    out.append(circle(gx, gy, 9, ORANGE, ORANGE, 1))
    out.append(text(gx - 14, gy - 16, "GPT-4", 14, weight=800, fill=ORANGE, anchor="end"))
    out.append(text(x0 + 22, y0 + h - 18, note, 13, weight=600))
    return "".join(out)


top = 172
pw = 470
ph = 420
f1 = lambda u: 1 - (0.80 * math.exp(-2.6 * u) + 0.05 * (1 - u)) / 0.85 * 0.85 - 0.12  # loss falls toward floor
f1 = lambda u: 0.10 + 0.72 * (1 - math.exp(-2.4 * u)) / (1 - math.exp(-2.4))
P.append(plot(60, top, pw, ph, "① 最终 loss（Figure 1）", "内部代码库，不在训练集内；y = bits per word",
              "loss（越低越好）", ["100p", "10n", "1µ", "100µ", "0.01", "1"], f1,
              [0.0, 0.12, 0.25, 0.38, 0.5, 0.62, 0.72], 0,
              "小模型计算量 ≤ GPT-4 的 1/10,000；预测高度准确"))
f2 = lambda u: 0.10 + 0.70 * (1 - math.exp(-2.0 * u)) / (1 - math.exp(-2.0))
P.append(plot(60 + pw + 20, top, pw, ph, "② HumanEval 子集（Figure 2）", "第 3 容易桶，23 题；y = −mean log pass rate",
              "−E[log pass rate]（越低越好）", ["1µ", "10µ", "100µ", "0.001", "0.01", "0.1", "1"], f2,
              [0.0, 0.1, 0.2, 0.33, 0.45], 0,
              "小模型计算量 ≤ GPT-4 的 1/1,000；训练完成前注册预测"))

# formulas strip
fy = top + ph + 16
fw = 2 * pw + 20
P.append(rect(60, fy, fw, 236, PANEL, "none", 0, 14))
P.append(text(84, fy + 34, "两条拟合式", 16, weight=700))
P.append(text(84, fy + 76, "loss：  L(C) = a·C^{b} + c", 22, family=MATH, weight=600))
P.append(text(560, fy + 76, "c = 不可约损失，b < 0", 14, fill=MUTED))
P.append(text(84, fy + 120, "能力：  −E_{p∈P}[ log pass_rate_{p}(C) ] = α*·C^{−k}", 22, family=MATH, weight=600))
P.append(text(84, fy + 160, ["取 log 再平均 = 几何平均通过率：一题完全不会（pass rate → 0）就会把整体拉下去，不被算术平均掩盖。",
                             "代价是 log 0 无定义：所以只保留“采样预算够大时，每个模型每题至少通过一次”的题目与模型。",
                             "工程意义：小规模与大规模的数值行为一致，本身就是“训练基础设施可靠”的验收信号。"], 13.5, lh=1.6))

# ---------------- right column ----------------
rx = 60 + fw + 20
rw = W - 60 - rx
P.append(rect(rx, top, rw, 352, ORANGE_LL, ORANGE, 1.5, 14))
P.append(text(rx + 22, top + 32, "HumanEval 预测的完整限定", 17, weight=700, fill=ORANGE))
steps = ["去掉最难的 **15** 道题（通过率无法稳定估计）",
         "其余题按小模型表现分成 **6** 个难度桶",
         "训练**完成前**注册预测，只用训练前可得的信息",
         "Figure 2 展示**第 3 容易**的桶：23 题，预测很准",
         "另外 5 个桶也接近；例外是**最容易**的桶，GPT-4 低于预测"]
for i, s in enumerate(steps):
    y = top + 70 + i * 54
    P.append(step_badge(rx + 38, y, i + 1, ORANGE, 12))
    P.append(text(rx + 60, y + 5, s, 14))
P.append(text(rx + 22, top + 336, "标题式的“用 1/1000 算力预测 HumanEval”少了这些前提", 13, fill=MUTED))

hy = top + 352 + 16
hh = 860 - hy
P.append(rect(rx, hy, rw, hh, "#FFFFFF", LINE, 1.4, 14))
P.append(text(rx + 22, hy + 32, "③ 不是所有能力都平滑（Figure 3）", 17, weight=700))
P.append(text(rx + 22, hy + 54, "Inverse Scaling Prize · Hindsight Neglect；柱高为示意", 12.5, fill=MUTED))
names = ["ada", "babbage", "curie", "gpt-3.5", "gpt-4"]
hs = [0.42, 0.36, 0.30, 0.22, 1.0]
bx0, by0, bh0 = rx + 40, hy + 220, 140
bwid = (rw - 80) / 5
for i, (nm, v) in enumerate(zip(names, hs)):
    col = ORANGE if nm == "gpt-4" else LINE
    x = bx0 + i * bwid + 10
    P.append(rect(x, by0 - bh0 * v, bwid - 20, bh0 * v, col, "none", 0, 4))
    P.append(text(x + (bwid - 20) / 2, by0 + 20, nm, 12.5, anchor="middle", fill=ORANGE if nm == "gpt-4" else MUTED,
                  weight=700 if nm == "gpt-4" else 400))
P.append(line(rx + 30, by0, rx + rw - 30, by0, INK, 1.2))
P.append(text(rx + 22, hy + hh - 44, ["小模型随规模**变差**，GPT-4 **反转**了趋势。", "能力曲线可能下降、反转；部署前要逐项预测、逐项验证。"], 13.5, lh=1.5))

P.append(footer(2))
render("02-predictable-scaling", "".join(P))
