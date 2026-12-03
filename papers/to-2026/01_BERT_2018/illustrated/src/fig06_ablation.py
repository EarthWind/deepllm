"""06 · 消融：预训练任务（Table 5）、模型规模（Table 6）、特征式用法（Table 7）"""
from lib import *

P = []
P.append(header("消融：收益主要来自“深层双向”，越大越好，冻结用也行",
                "全部是 Dev 集结果；Table 5 用 BERT_{BASE} 结构、相同数据与微调设置，只换预训练目标（Section 5）",
                6, "消融实验"))

y0, ph = 176, 520
pw = [560, 440, 440]
xs = [60, 60 + pw[0] + 20, 60 + pw[0] + pw[1] + 40]

# ---------------- ① Table 5 ----------------
x = xs[0]
P.append(rect(x, y0, pw[0], ph, "#FFFFFF", LINE, 1.4, 14))
P.append(text(x + 22, y0 + 36, "① 去掉什么会掉分（Table 5）", 19, weight=700))
tasks = ["MNLI-m", "QNLI", "MRPC", "SST-2", "SQuAD"]
rows = [("BERT_{BASE}", "MLM + NSP", [84.4, 88.4, 86.7, 92.7, 88.5]),
        ("No NSP", "只用 MLM", [83.9, 84.9, 86.5, 92.6, 87.9]),
        ("LTR & No NSP", "从左到右 LM，≈ GPT", [82.1, 84.3, 77.5, 92.1, 77.8]),
        ("+ BiLSTM", "LTR 上再加随机初始化 BiLSTM", [82.1, 84.1, 75.7, 91.6, 84.9])]
cx0 = x + 210
cwid = 66
for j, t in enumerate(tasks):
    P.append(text(cx0 + j * cwid + cwid / 2, y0 + 80, t, 12.5, weight=700, anchor="middle"))
for i, (nm, sub, vals) in enumerate(rows):
    y = y0 + 96 + i * 72
    P.append(text(x + 22, y + 28, nm, 15, weight=700, fill=BLUE if i == 0 else INK))
    P.append(text(x + 22, y + 50, sub, 11.5, fill=MUTED))
    for j, v in enumerate(vals):
        d = v - rows[0][2][j]
        if i == 0:
            fill, col = BLUE_L, BLUE
        else:
            t_ = min(1, -d / 11)
            fill, col = mix("#FFFFFF", ORANGE, 0.08 + 0.7 * t_) if d < 0 else "#FFFFFF", INK
        P.append(rect(cx0 + j * cwid + 3, y + 4, cwid - 6, 56, fill, "none", 0, 6))
        P.append(ctext(cx0 + j * cwid + cwid / 2, y + 24, f"{v:.1f}", 15, fill=col, weight=700))
        if i:
            P.append(ctext(cx0 + j * cwid + cwid / 2, y + 46, f"{d:+.1f}", 11.5, fill="#FFFFFF" if t_ > 0.6 else INK))
P.append(text(x + 22, y0 + 410, "颜色越深掉得越多（相对第一行）。", 12, fill=MUTED))
P.append(text(x + 22, y0 + 440, ["去掉 NSP：QNLI 掉 3.5，MNLI、SQuAD 也降。", "再改成单向：MRPC 掉 9.2、SQuAD 掉 10.7，单向的词看不到右边。",
                                  "给单向模型补 BiLSTM：SQuAD 回升，但仍远不如双向，GLUE 反而更差。"], 13, lh=1.6))

# ---------------- ② Table 6 ----------------
x = xs[1]
P.append(rect(x, y0, pw[1], ph, BLUE_LL, BLUE, 1.5, 14))
P.append(text(x + 22, y0 + 36, "② 更大一直更好（Table 6）", 19, weight=700, fill=BLUE))
cfg = ["3/768/12", "6/768/3", "6/768/12", "12/768/12", "12/1024/16", "24/1024/16"]
ppl = [5.84, 5.24, 4.68, 3.99, 3.54, 3.23]
series = [("SST-2", [88.4, 90.7, 91.3, 92.9, 93.3, 93.7], BLUE),
          ("MRPC", [79.8, 82.2, 84.8, 86.7, 86.9, 87.8], ORANGE),
          ("MNLI-m", [77.9, 80.6, 81.9, 84.4, 85.7, 86.6], INK)]
gx, gy, gw, gh = x + 56, y0 + 70, pw[1] - 160, 250
lo, hi = 76, 95
Y = lambda v: gy + gh - gh * (v - lo) / (hi - lo)
X = lambda k: gx + gw * k / 5
for v in (80, 85, 90, 95):
    P.append(line(gx, Y(v), gx + gw, Y(v), "#FFFFFF", 1.5))
    P.append(text(gx - 8, Y(v) + 4, str(v), 11, fill=MUTED, anchor="end"))
for nm, vals, col in series:
    d = " ".join(("M" if k == 0 else "L") + f"{X(k):.1f},{Y(v):.1f}" for k, v in enumerate(vals))
    P.append(path(d, col, 2.4))
    for k, v in enumerate(vals):
        P.append(circle(X(k), Y(v), 4.5, col, col, 1))
    off = {"SST-2": 4, "MRPC": -4, "MNLI-m": 14}[nm]
    P.append(text(X(5) + 10, Y(vals[-1]) + off, f"{nm} {vals[-1]}", 12, fill=col, weight=700))
for k, c in enumerate(cfg):
    L_, H_, A_ = c.split("/")
    P.append(text(X(k), gy + gh + 20, [f"{L_} 层", f"{H_}/{A_}"], 11, anchor="middle", fill=INK, lh=1.25))
P.append(text(gx - 30, gy + gh + 56, "层数 · 隐层/头数；BASE = 12/768/12，LARGE = 24/1024/16", 11, fill=MUTED))
P.append(text(x + 22, y0 + 402, "留出数据上的 MLM 困惑度（越低越好）", 13, weight=700))
for k, p_ in enumerate(ppl):
    P.append(text(X(k), y0 + 426, f"{p_}", 12, anchor="middle", fill=BLUE, weight=600))
P.append(text(x + 22, y0 + 462, ["MRPC 只有 3600 条训练样本，也随规模单调上升。", "论文认为：充分预训练后，只要直接微调，",
                                  "小任务也能吃到大模型的好处。"], 13, lh=1.6))

# ---------------- ③ Table 7 ----------------
x = xs[2]
P.append(rect(x, y0, pw[2], ph, "#FFFFFF", LINE, 1.4, 14))
P.append(text(x + 22, y0 + 36, "③ 不微调、只抽特征也行（Table 7）", 19, weight=700))
P.append(text(x + 22, y0 + 60, "CoNLL-2003 NER，Dev F1；特征接两层 768 维 BiLSTM", 12, fill=MUTED))
bars = [("微调 LARGE", 96.6, ORANGE), ("微调 BASE", 96.4, ORANGE),
        ("只用 embedding 层", 91.0, MUTED), ("倒数第二层", 95.6, BLUE), ("最后一层", 94.9, BLUE),
        ("最后四层加权和", 95.9, BLUE), ("最后四层拼接", 96.1, BLUE), ("全部 12 层加权和", 95.5, BLUE)]
bx, bwid = x + 170, pw[2] - 240
lo2, hi2 = 90, 97
for i, (nm, v, col) in enumerate(bars):
    y = y0 + 84 + i * 38 + (30 if i >= 2 else 0)
    P.append(text(bx - 10, y + 20, nm, 12.5, anchor="end", weight=700 if i in (0, 6) else 400))
    w = bwid * (v - lo2) / (hi2 - lo2)
    P.append(rect(bx, y + 4, w, 24, col if i != 6 else BLUE, "none", 0, 5, opacity=None))
    P.append(text(bx + w + 8, y + 22, f"{v}", 13, weight=700, fill=col))
P.append(text(x + 22, y0 + 84 + 2 * 38 + 16, "特征式（BERT_{BASE} 冻结）", 11.5, fill=MUTED, weight=700))
P.append(text(bx, y0 + 432, f"横轴从 {lo2} 开始", 11, fill=FAINT))
P.append(text(x + 22, y0 + 462, ["拼接最后四层只比整体微调低 0.3。", "需要专门结构、或想把表示算一次反复用时，", "冻结 BERT 当特征提取器也够用。"], 13, lh=1.6))

# ---------------- bottom ----------------
cy = 720
P.append(rect(60, cy, W - 120, 130, PANEL, LINE, 1.2, 12))
P.append(text(84, cy + 36, "为什么不像 ELMo 那样训两个单向模型再拼接？论文给了三条理由（Section 5.1）", 17, weight=700))
P.append(text(84, cy + 72, ["(a) 成本是单个双向模型的两倍；(b) 对问答不自然：从右到左的模型在回答时看不到问题；",
                             "(c) 严格更弱：深层双向模型在每一层都能同时用到左右上下文，拼接只在最后汇合。"], 15, lh=1.6))

P.append(footer(6))
render("06-ablations", "".join(P))
