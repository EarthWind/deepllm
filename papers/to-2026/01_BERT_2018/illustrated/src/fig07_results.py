"""07 · 关键结果：GLUE 测试集（Table 1）、SQuAD v1.1 / v2.0（Table 2–3）、SWAG（Table 4）"""
from lib import *

P = []
P.append(header("关键结果：GLUE 八项全胜，问答与常识推理大幅领先",
                "测试集，越高越好；每行独立刻度。灰 = 此前系统，浅蓝 = BERT_{BASE}，深蓝 = BERT_{LARGE}（Table 1–4）",
                7, "实验结果"))

# ---------------- left: GLUE dot plot ----------------
lx, ly, lw, lh = 60, 176, 860, 574
P.append(rect(lx, ly, lw, lh, "#FFFFFF", LINE, 1.4, 14))
P.append(text(lx + 22, ly + 36, "GLUE（Table 1）：单模型、单任务", 18, weight=700))
leg = [("此前最好（GPT 之前）", "#FFFFFF", MUTED), ("OpenAI GPT", MUTED, MUTED), ("BERT_{BASE}", BLUE_L, BLUE), ("BERT_{LARGE}", BLUE, BLUE)]
lgx = lx + 22
for nm, f, s_ in leg:
    P.append(circle(lgx + 7, ly + 62, 7, f, s_, 2))
    P.append(text(lgx + 20, ly + 67, nm, 12.5))
    lgx += estimate_width(nm, 12.5) + 48
glue = [("MNLI-m", "39.3 万", 80.6, 82.1, 84.6, 86.7), ("QQP", "36.3 万", 66.1, 70.3, 71.2, 72.1),
        ("QNLI", "10.8 万", 82.3, 87.4, 90.5, 92.7), ("SST-2", "6.7 万", 93.2, 91.3, 93.5, 94.9),
        ("CoLA", "8.5 千", 35.0, 45.4, 52.1, 60.5), ("STS-B", "5.7 千", 81.0, 80.0, 85.8, 86.5),
        ("MRPC", "3.5 千", 86.0, 82.3, 88.9, 89.3), ("RTE", "2.5 千", 61.7, 56.0, 66.4, 70.1),
        ("平均", "不含 WNLI", 74.0, 75.1, 79.6, 82.1)]
bx0, bw = lx + 200, 520
for i, (nm, n_, sota, gpt, base, large) in enumerate(glue):
    y = ly + 106 + i * 48 + (10 if i == 8 else 0)
    if i == 8:
        P.append(line(lx + 22, y - 22, lx + lw - 22, y - 22, LINE, 1.2))
    vals = [sota, gpt, base, large]
    lo, hi = min(vals) - 1.5, max(vals) + 1.5
    X = lambda v: bx0 + bw * (v - lo) / (hi - lo)
    P.append(text(lx + 22, y + 6, nm, 15, weight=700))
    P.append(text(lx + 110, y + 6, n_, 11.5, fill=MUTED))
    P.append(line(bx0, y, bx0 + bw, y, PANEL2, 8))
    P.append(line(X(max(sota, gpt)), y, X(large), y, BLUE_L, 8))
    for v, (f, s_) in zip(vals, [("#FFFFFF", MUTED), (MUTED, MUTED), (BLUE_L, BLUE), (BLUE, BLUE)]):
        P.append(circle(X(v), y, 8, f, s_, 2))
    P.append(text(X(large), y - 13, f"{large}", 12.5, anchor="middle", fill=BLUE, weight=700))
    P.append(text(X(gpt), y + 24, f"{gpt}", 11, anchor="middle", fill=MUTED))
    P.append(text(bx0 + bw + 30, y + 6, f"+{large - max(sota, gpt):.1f}", 15, fill=BLUE, weight=800))
P.append(text(bx0 + bw + 20, ly + 88, "比此前最好", 11.5, fill=MUTED))
P.append(text(lx + 22, ly + 558, "数据越小差距越大：CoLA +15.1、RTE +8.4。GLUE 官方榜（含 WNLI）：LARGE 80.5，GPT 72.8。", 12.5, fill=INK))


# ---------------- right: SQuAD / SWAG bars ----------------
def bar_panel(x, y, w, h, title, sub, rows, lo, hi, human):
    p = [rect(x, y, w, h, BLUE_LL if title.startswith("SQuAD v2") else "#FFFFFF", LINE, 1.4, 12)]
    p.append(text(x + 20, y + 30, title, 16, weight=700))
    p.append(text(x + 20, y + 52, sub, 11.5, fill=MUTED))
    bx, bwid = x + 210, w - 290
    X = lambda v: bx + bwid * (v - lo) / (hi - lo)
    for i, (nm, v, col) in enumerate(rows):
        yy = y + 70 + i * 32
        p.append(text(bx - 10, yy + 17, nm, 12.5, anchor="end", weight=700 if col == BLUE else 400))
        p.append(rect(bx, yy + 4, X(v) - bx, 20, col, "none", 0, 4))
        p.append(text(X(v) + 8, yy + 19, f"{v}", 13, weight=700, fill=INK if col == LINE else BLUE))
    if human is not None:
        hx = X(human)
        p.append(line(hx, y + 66, hx, y + 76 + len(rows) * 32, ORANGE, 1.8, dash="5 4"))
        p.append(text(hx, y + 58, f"人类 {human}", 11.5, anchor="middle", fill=ORANGE, weight=700))
    return "".join(p)


rx, rw = 940, 600
P.append(bar_panel(rx, 176, rw, 214, "SQuAD v1.1（Table 2）", "测试 F1；横轴从 85 开始",
                   [("R.M. Reader（集成）", 88.5, LINE), ("榜首 nlnet（集成）", 91.7, LINE),
                    ("BERT_{LARGE} 单模型*", 91.8, BLUE_L), ("BERT_{LARGE} 集成*", 93.2, BLUE)], 85, 94, 91.2))
P.append(bar_panel(rx, 402, rw, 182, "SQuAD v2.0（Table 3）", "测试 F1；可能无答案；横轴从 70 开始",
                   [("unet（集成）", 74.9, LINE), ("榜首 MIR-MRC（单）", 78.0, LINE),
                    ("BERT_{LARGE} 单模型", 83.1, BLUE)], 70, 91, 89.5))
P.append(bar_panel(rx, 596, rw, 182, "SWAG（Table 4）", "测试准确率；四选一常识续写；横轴从 50 开始",
                   [("ESIM + ELMo", 59.2, LINE), ("OpenAI GPT", 78.0, LINE),
                    ("BERT_{LARGE}", 86.3, BLUE)], 50, 90, 85.0))

P.append(text(rx, 800, "* 先在 TriviaQA 上微调；不用它只低 0.1–0.4 F1。SWAG 人类线为专家水平（5 人标注为 88.0）。", 11.5, fill=MUTED))

# ---------------- bottom ----------------
cy = 766
P.append(rect(60, cy, 860, 88, PANEL, LINE, 1.2, 12))
P.append(text(84, cy + 30, "怎么读这页", 16, weight=700))
P.append(text(84, cy + 58, ["BASE 与 GPT 结构几乎相同，主要差在注意力 mask，平均已高 4.5；", "同一种“加一个输出层”的做法，覆盖分类、句对、问答、多选四类任务。"], 13.5, lh=1.55))

P.append(footer(7))
render("07-key-results", "".join(P))
