"""09 · 关键结果（§3.7，Table 14）"""
from lib import *

P = []
P.append(header("关键结果：24 项任务中 18 项刷新纪录，翻译一项也没赢",
                "测试集（SQuAD 为验证集）；“此前最好”截至 2019 年 10 月 24 日；灰 = 此前最好，橙 = T5-11B（§3.7，Table 14）",
                9, "实验结果"))

y0 = 176
# ---------------- left: headline comparison ----------------
lw = 760
P.append(rect(60, y0, lw, 674, "#FFFFFF", LINE, 1.4, 14))
P.append(text(84, y0 + 36, "T5-11B 与此前最好", 17, weight=700))
items = [("GLUE 平均", 89.4, 90.3, None, "ALBERT", 85, 92),
         ("SuperGLUE 平均", 84.6, 88.9, 89.8, "RoBERTa", 80, 92),
         ("SQuAD EM（验证集）", 90.1, 91.26, 82.3, "ALBERT", 80, 93),
         ("CNN/DM ROUGE-2", 20.30, 21.55, None, "UniLM", 18, 22.5),
         ("WMT En-De BLEU", 33.8, 32.1, None, "回译", 28, 35),
         ("WMT En-Fr BLEU", 43.8, 43.4, None, "回译", 38, 45),
         ("WMT En-Ro BLEU", 38.5, 28.1, None, "XLM", 25, 40)]
bx, bwid = 290, 400
for i, (nm, prev, t5, human, src, lo, hi) in enumerate(items):
    y = y0 + 70 + i * 82
    win = t5 > prev
    P.append(rect(72, y, lw - 24, 72, ORANGE_LL if win else PANEL, "none", 0, 8))
    P.append(text(88, y + 28, nm, 14, weight=700))
    P.append(text(88, y + 52, "赢" if win else "未赢", 13, weight=800, fill=ORANGE if win else MUTED))
    X = lambda v: bx + bwid * (v - lo) / (hi - lo)
    P.append(rect(bx, y + 14, X(prev) - bx, 16, LINE, "none", 0, 3))
    P.append(text(X(prev) + 6, y + 27, f"{prev}  {src}", 11.5, fill=MUTED))
    P.append(rect(bx, y + 38, X(t5) - bx, 18, ORANGE if win else FAINT, "none", 0, 3))
    lx = X(t5) + 6 if human is None or abs(X(human) - X(t5)) > 50 else X(human) + 8
    P.append(text(lx, y + 52, f"{t5}", 13, weight=800, fill=ORANGE if win else INK))
    if human is not None:
        hx = X(human)
        P.append(line(hx, y + 8, hx, y + 64, BLUE, 2, dash="4,3"))
        P.append(text(hx + 4, y + 68, f"人类 {human}", 10.5, fill=BLUE, weight=700))
    P.append(text(bx - 6, y + 66, f"横轴 {lo}–{hi}", 9.5, fill=FAINT, anchor="end"))

# ---------------- middle: across sizes ----------------
mx = 60 + lw + 20
mw = 380
P.append(rect(mx, y0, mw, 674, BLUE_LL, BLUE, 1.5, 14))
P.append(text(mx + 22, y0 + 36, "同一配方，五种规模", 17, weight=700, fill=BLUE))
P.append(text(mx + 22, y0 + 58, "GLUE / SGLUE 测试集，SQuAD 验证集；纵轴 60–92", 12.5, fill=MUTED))
series = [("GLUE", [77.4, 82.7, 86.4, 88.5, 90.3], BLUE),
          ("SuperGLUE", [63.3, 76.2, 82.3, 86.4, 88.9], ORANGE),
          ("SQuAD EM", [79.10, 85.44, 86.66, 88.53, 91.26], INK)]
gx, gy, gw, gh = mx + 50, y0 + 90, mw - 90, 330
Y = lambda v: gy + gh * (92 - v) / (92 - 60)
Xk = lambda k: gx + gw * k / 4
for v in (60, 70, 80, 90):
    P.append(line(gx, Y(v), gx + gw, Y(v), "#FFFFFF", 1.5))
    P.append(text(gx - 8, Y(v) + 4, str(v), 11, fill=MUTED, anchor="end"))
for nm, vals, col in series:
    d = " ".join(f"{'M' if k == 0 else 'L'}{Xk(k):.1f},{Y(v):.1f}" for k, v in enumerate(vals))
    P.append(path(d, col, 2.4))
    for k, v in enumerate(vals):
        P.append(circle(Xk(k), Y(v), 4.5, col, col, 1))
    P.append(text(Xk(4) + 8, Y(vals[-1]) + (4 if nm != "SuperGLUE" else 16), f"{vals[-1]}", 11, fill=col, weight=700))
for k, lab in enumerate(["Small", "Base", "Large", "3B", "11B"]):
    P.append(text(Xk(k), gy + gh + 20, lab, 11.5, fill=MUTED, anchor="middle"))
lgy = gy + gh + 46
for i, (nm, _, col) in enumerate(series):
    P.append(rect(mx + 30 + i * 112, lgy, 14, 4, col, "none", 0, 1))
    P.append(text(mx + 50 + i * 112, lgy + 6, nm, 11.5))
P.append(text(mx + 22, y0 + 520, [
    "规模每升一档，三项都上涨；",
    "SuperGLUE 从 Small 的 63.3 涨到 88.9，",
    "涨幅最大。",
    "论文：3B 已在少数任务上超过此前最好，",
    "但 11B 是拿到最好成绩的最关键因素。"], 12.5, lh=1.6))

# ---------------- right: notes ----------------
rx = mx + mw + 20
rw = W - 60 - rx
P.append(rect(rx, y0, rw, 674, "#FFFFFF", LINE, 1.4, 14))
P.append(text(rx + 22, y0 + 36, "逐项看", 17, weight=700))
notes = [("GLUE 90.3", ["MNLI、RTE、WNLI 大幅领先；", "单个 11B 模型，而 ALBERT", "要集成 6–17 个模型。"]),
         ("SuperGLUE 88.9", ["比 84.6 高 4.3，接近人类 89.8；", "MultiRC、ReCoRD 超过人类，", "COPA、WSC 仍明显低于人类的 100%。"]),
         ("SQuAD EM 91.26", ["比 ALBERT 高 1 分以上；已超过", "人类 EM 82.3，进一步提升意义存疑。"]),
         ("CNN/DM", ["只在 ROUGE-2 上显著领先；", "ROUGE 高不等于摘要更连贯。"]),
         ("WMT 全部未赢", ["只用英文预训练；对手用回译、", "跨语言预训练，En-De 还用了", "更大的 WMT 2018 训练集。"])]
yy = y0 + 66
for k, lines in notes:
    win = "未赢" not in k
    P.append(rect(rx + 16, yy, 4, 20 + 19 * len(lines), ORANGE if win else FAINT, "none", 0, 2))
    P.append(text(rx + 30, yy + 16, k, 14, weight=700, fill=ORANGE if win else MUTED))
    P.append(text(rx + 30, yy + 40, lines, 12, lh=1.55))
    yy += 40 + 19 * len(lines) + 20

P.append(footer(9))
render("09-key-results", "".join(P))
