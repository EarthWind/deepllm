"""07 · 关键结果：摘要（Table 3）、对话（Table 4）、长答案（Table 5）与定性分析（§6）"""
from lib import *

P = []
P.append(header("关键结果：越需要改写的生成任务，BART 的优势越大",
                "灰 = 此前方法，橙 = BART（large）；摘要为 ROUGE，越高越好（Table 3–5、§6）",
                7, "实验结果"))

y0 = 176
lw = 900


def sumcard(y, title, sub, rows, lo, hi, note):
    h = 74 + len(rows) * 40 + 30
    out = [rect(60, y, lw, h, "#FFFFFF", LINE, 1.4, 14),
           text(84, y + 32, title, 17, weight=700), text(84, y + 54, sub, 12, fill=MUTED)]
    bx, bw = 300, 380
    out.append(text(bx + bw + 30, y + 54, "R-1 / R-2 / R-L", 12, fill=MUTED, weight=700))
    for i, (nm, r1, r2, rl) in enumerate(rows):
        yy = y + 66 + i * 40
        me = nm == "BART"
        col = ORANGE if me else LINE
        out.append(text(bx - 12, yy + 22, nm, 14, anchor="end", weight=700 if me else 400, fill=ORANGE if me else INK))
        out.append(rect(bx, yy + 6, bw * (r1 - lo) / (hi - lo), 24, col, "none", 0, 4))
        out.append(text(bx + bw + 30, yy + 23, f"{r1:.2f} / {r2:.2f} / {rl:.2f}", 14, weight=800 if me else 400,
                        fill=ORANGE if me else INK, family=FONT))
    out.append(text(84, y + h - 14, note, 13, fill=INK, weight=600))
    return "".join(out), h


s, h1 = sumcard(y0, "CNN/DailyMail 摘要：摘要和原句很像，抽取式就很强",
                "条长 = ROUGE-1，横轴从 35 开始", [("Lead-3", 40.42, 17.62, 36.67), ("BERTSUMEXTABS", 42.13, 19.60, 39.18),
                                                  ("UniLM", 43.33, 20.21, 40.51), ("BART", 44.16, 21.28, 40.90)], 35, 46,
                "比 BERTSUMEXTABS 高 +2.03 / +1.68 / +1.72；比 UniLM 高 +0.83 / +1.07 / +0.39")
P.append(s)
y2 = y0 + h1 + 16
s, h2 = sumcard(y2, "XSum 摘要：一句话高度概括，抽取式几乎无效",
                "条长 = ROUGE-1，横轴从 0 开始", [("Lead-3", 16.30, 1.60, 11.95), ("BERTSUMEXTABS", 38.81, 16.50, 31.27),
                                                 ("BART", 45.14, 22.27, 37.25)], 0, 48,
                "比此前最好的 BERTSUMEXTABS 高 +6.33 / +5.77 / +5.98，即摘要里说的“约 6 个 ROUGE”")
P.append(s)

# ---------------- bottom-left: qualitative ----------------
qy = y2 + h2 + 16
qh = 860 - qy
P.append(rect(60, qy, lw, qh, ORANGE_LL, ORANGE, 1.5, 14))
P.append(text(84, qy + 32, "定性分析（§6、Table 7）：流畅、抽象，但不总是忠实", 16, weight=700, fill=ORANGE))
P.append(text(84, qy + 62, ["用预训练语料之后发表的 WikiNews 文章测试，并去掉首句以防直接抄。输出语法流畅、很少照抄原句，",
                            "还能结合背景知识（如补全人名、推断 PG&E 在加州）。但一例写出“研究发表在 Science 上”，",
                            "原文并不支持：**高 ROUGE ≠ 每个事实都有出处**。",
                            "交叉熵只奖励“像训练分布的下一个词”，不检查实体、数字、出处是否来自输入；",
                            "摘要和长答案上线前，事实一致性需要单独评估。"], 13.5, lh=1.6))

# ---------------- right ----------------
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(rect(rx, y0, rw, 250, "#FFFFFF", LINE, 1.4, 14))
P.append(text(rx + 22, y0 + 32, "ConvAI2 对话回复（Table 4）", 17, weight=700))
P.append(text(rx + 22, y0 + 54, "按上下文和人设生成回复；验证集", 12, fill=MUTED))
hd = [("", 0), ("F1 ↑", 290), ("PPL ↓", 440)]
for nm, dx in hd:
    P.append(text(rx + 22 + dx, y0 + 86, nm, 13, weight=700, fill=MUTED))
conv = [("Seq2Seq + Attention", 16.02, 35.07), ("此前最好", 19.09, 17.51), ("BART", 20.72, 11.85)]
for i, (nm, f1, ppl) in enumerate(conv):
    y = y0 + 98 + i * 44
    me = nm == "BART"
    P.append(rect(rx + 12, y, rw - 24, 38, ORANGE_LL if me else PANEL, "none", 0, 8))
    P.append(text(rx + 22, y + 25, nm, 14, weight=700 if me else 400, fill=ORANGE if me else INK))
    P.append(text(rx + 312, y + 25, f"{f1:.2f}", 15, weight=800 if me else 400, fill=ORANGE if me else INK))
    P.append(text(rx + 462, y + 25, f"{ppl:.2f}", 15, weight=800 if me else 400, fill=ORANGE if me else INK))
P.append(text(rx + 22, y0 + 238, "困惑度按 ConvAI2 官方分词重新归一化", 11.5, fill=MUTED))

ey = y0 + 266
P.append(rect(rx, ey, rw, 250, "#FFFFFF", LINE, 1.4, 14))
P.append(text(rx + 22, ey + 32, "ELI5 长答案问答（Table 5）", 17, weight=700))
P.append(text(rx + 22, ey + 54, "按问题 + 支持文档生成长段落；ROUGE", 12, fill=MUTED))
for nm, dx in [("R-1", 290), ("R-2", 380), ("R-L", 470)]:
    P.append(text(rx + 22 + dx, ey + 86, nm, 13, weight=700, fill=MUTED))
eli = [("Best Extractive", 23.5, 3.1, 17.5), ("Seq2Seq Multitask", 28.9, 5.4, 23.1), ("BART", 30.6, 6.2, 24.3)]
for i, (nm, a, b, c) in enumerate(eli):
    y = ey + 98 + i * 44
    me = nm == "BART"
    P.append(rect(rx + 12, y, rw - 24, 38, ORANGE_LL if me else PANEL, "none", 0, 8))
    P.append(text(rx + 22, y + 25, nm, 14, weight=700 if me else 400, fill=ORANGE if me else INK))
    for v, dx in zip((a, b, c), (290, 380, 470)):
        P.append(text(rx + 22 + dx, y + 25, f"{v}", 15, weight=800 if me else 400, fill=ORANGE if me else INK))
P.append(text(rx + 22, ey + 238, "R-L 比此前最好高 1.2；答案只被问题弱约束，仍然很难", 11.5, fill=MUTED))

ty = ey + 266
P.append(rect(rx, ty, rw, 860 - ty, PANEL, LINE, 1.2, 14))
P.append(text(rx + 22, ty + 32, "怎么读", 16, weight=700))
P.append(text(rx + 22, ty + 62, ["摘要越抽象，提升越大：CNN/DM +2 分，XSum +6 分；",
                                 "预训练学的“依据输入写出完整文本”和摘要最接近。",
                                 "对话：困惑度 17.51 → 11.85，降得最多。",
                                 "ELI5：提升有限，与第 04 页的观察一致。"], 13.5, lh=1.6))

P.append(footer(7))
render("07-key-results", "".join(P))
