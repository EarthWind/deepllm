"""07 · 关键结果：GLUE（Table 5）、SQuAD（Table 6）、RACE（Table 7）"""
from lib import *

P = []
P.append(header("关键结果：同样的结构和目标，GLUE、SQuAD、RACE 全面追平或超过 XLNet",
                "灰 = BERT_{LARGE}，深灰 = XLNet_{LARGE}，橙 = RoBERTa；全部 24 层结构（Table 5–7，2019 年 7 月 25 日榜单）",
                7, "实验结果"))

y0 = 176
# ---------------- left: GLUE dev dot plot ----------------
lw = 820
P.append(rect(60, y0, lw, 372, "#FFFFFF", LINE, 1.4, 14))
P.append(text(84, y0 + 36, "GLUE 开发集：单任务、单模型（5 次中位数）", 18, weight=700))
leg = [("BERT_{LARGE}", "#FFFFFF", MUTED), ("XLNet_{LARGE}", INK, INK), ("RoBERTa", ORANGE, ORANGE)]
lgx = 84
for nm, f, s_ in leg:
    P.append(circle(lgx + 7, y0 + 60, 7, f, s_, 2))
    P.append(text(lgx + 20, y0 + 65, nm, 12.5))
    lgx += estimate_width(nm, 12.5) + 44
glue = [("MNLI", 86.6, 89.8, 90.2), ("QNLI", 92.3, 93.9, 94.7), ("QQP", 91.3, 91.8, 92.2),
        ("RTE", 70.4, 83.8, 86.6), ("SST-2", 93.2, 95.6, 96.4), ("MRPC", 88.0, 89.2, 90.9),
        ("CoLA", 60.6, 63.6, 68.0), ("STS-B", 90.0, 91.8, 92.4)]
bx0, bw = 190, 520
for i, (nm, b_, x_, r_) in enumerate(glue):
    y = y0 + 98 + i * 33
    lo, hi = min(b_, x_, r_) - 1, max(b_, x_, r_) + 1
    X = lambda v: bx0 + bw * (v - lo) / (hi - lo)
    P.append(text(84, y + 5, nm, 14.5, weight=700))
    P.append(line(bx0, y, bx0 + bw, y, PANEL2, 8))
    P.append(line(X(x_), y, X(r_), y, ORANGE_L, 8))
    for v, (f, s_) in zip([b_, x_, r_], [("#FFFFFF", MUTED), (INK, INK), (ORANGE, ORANGE)]):
        P.append(circle(X(v), y, 7.5, f, s_, 2))
    P.append(text(X(b_), y - 11, f"{b_}", 10.5, anchor="middle", fill=MUTED))
    P.append(text(X(r_), y - 11, f"{r_}", 11.5, anchor="middle", fill=ORANGE, weight=700))
    P.append(text(bx0 + bw + 40, y + 5, f"+{r_ - x_:.1f}", 14, fill=ORANGE, weight=800))
P.append(text(bx0 + bw + 26, y0 + 84, "比 XLNet", 11.5, fill=MUTED))
P.append(text(84, y0 + 358, "每行独立刻度。8 项全部第一（论文另报 WNLI 91.3，共 9 项）；RTE、CoLA 这类小数据任务差距最大。", 12.5))

# ---------------- left bottom: GLUE test leaderboard ----------------
ty = y0 + 386
P.append(rect(60, ty, lw, 282, ORANGE_LL, ORANGE, 1.5, 14))
P.append(text(84, ty + 34, "GLUE 测试集（官方榜，集成）：平均 88.5，当时最高", 17, weight=700, fill=ORANGE))
hdr = ["", "MNLI", "QNLI", "QQP", "RTE", "SST", "MRPC", "CoLA", "STS", "WNLI", "平均"]
cx = [84, 200, 284, 344, 404, 464, 524, 588, 652, 712, 790]
for c, h in zip(cx, hdr):
    P.append(text(c, ty + 68, h, 12, weight=700, fill=MUTED, anchor="start" if c == 84 else "middle"))
test = [("ALICE", ["88.2/87.9", 95.7, 90.7, 83.5, 95.2, 92.6, 68.6, 91.1, 80.8, 86.3]),
        ("MT-DNN", ["87.9/87.4", 96.0, 89.9, 86.3, 96.5, 92.7, 68.4, 91.1, 89.0, 87.6]),
        ("XLNet", ["90.2/89.8", 98.6, 90.3, 86.3, 96.8, 93.0, 67.8, 91.6, 90.4, 88.4]),
        ("RoBERTa", ["90.8/90.2", 98.9, 90.2, 88.2, 96.7, 92.3, 67.8, 92.2, 89.0, 88.5])]
cols_vals = list(zip(*[t[1] for t in test]))
for i, (nm, vals) in enumerate(test):
    y = ty + 80 + i * 40
    me = nm == "RoBERTa"
    P.append(rect(72, y, lw - 24, 34, "#FFFFFF" if me else ORANGE_LL, ORANGE if me else "none", 1.2, 6))
    P.append(text(84, y + 23, nm, 13.5, weight=700, fill=ORANGE if me else INK))
    for j, (c, v) in enumerate(zip(cx[1:], vals)):
        col = cols_vals[j]
        key = (lambda s: float(str(s).split("/")[0]))
        best = key(v) == max(key(z) for z in col)
        P.append(text(c, y + 23, str(v), 12.5, anchor="middle", weight=800 if best else 400,
                      fill=ORANGE if (best and me) else INK))
P.append(text(84, ty + 264, "粗体 = 该列最高。RoBERTa 拿下 MNLI、QNLI、RTE、STS 4 项，且只用单任务微调；其他榜首多依赖多任务微调。", 12, fill=MUTED))

# ---------------- right: SQuAD ----------------
rx = 60 + lw + 20
rw = W - 60 - rx


def bars(x, y, w, title, sub, rows, lo, hi, h_each=34, fill=None):
    hh = 66 + len(rows) * h_each + 10
    p = [rect(x, y, w, hh, fill or "#FFFFFF", LINE, 1.4, 12)]
    p.append(text(x + 20, y + 30, title, 16, weight=700))
    p.append(text(x + 20, y + 52, sub, 11.5, fill=MUTED))
    bx, bwid = x + 230, w - 310
    X = lambda v: bx + bwid * (v - lo) / (hi - lo)
    for i, (nm, v, col) in enumerate(rows):
        yy = y + 64 + i * h_each
        p.append(text(bx - 10, yy + 18, nm, 12.5, anchor="end", weight=700 if col == ORANGE else 400))
        p.append(rect(bx, yy + 5, X(v) - bx, 20, col, "none", 0, 4))
        p.append(text(X(v) + 8, yy + 20, f"{v}", 13, weight=700, fill=ORANGE if col == ORANGE else INK))
    return "".join(p), hh


b1, h1 = bars(rx, y0, rw, "SQuAD 2.0 开发集（Table 6）", "单模型、无数据增强；F1，横轴从 78 开始",
              [("BERT_{LARGE}", 81.8, LINE), ("XLNet_{LARGE}", 88.8, MUTED), ("RoBERTa", 89.4, ORANGE)], 78, 91)
P.append(b1)
P.append(text(rx + 20, y0 + h1 + 20, "SQuAD 1.1 开发 F1：94.6，与 XLNet 的 94.5 持平", 11.5, fill=MUTED))
y2 = y0 + h1 + 36
b2, h2 = bars(rx, y2, rw, "SQuAD 2.0 测试集（Table 6）", "单模型；F1，横轴从 85 开始；† = 用了外部训练数据",
              [("XLNet_{LARGE} †", 89.1, MUTED), ("RoBERTa", 89.8, ORANGE), ("XLNet + SG-Net †", 89.9, MUTED)], 85, 91)
P.append(b2)
y3 = y2 + h2 + 14
b3, h3 = bars(rx, y3, rw, "RACE 测试集（Table 7）", "四选一阅读理解准确率；横轴从 65 开始",
              [("BERT_{LARGE}", 72.0, LINE), ("XLNet_{LARGE}", 81.7, MUTED), ("RoBERTa", 83.2, ORANGE)], 65, 86,
              fill=ORANGE_LL)
P.append(b3)
P.append(text(rx + 20, y3 + h3 + 24, ["初中 86.5 / 高中 81.3，两档都是当时最好；", "不用外部数据的 SQuAD 2.0 提交中排第一。"], 12.5, lh=1.5))

P.append(footer(7))
render("07-key-results", "".join(P))
