"""04 · 预训练目标：从 BERT 式去噪一路简化到 span corruption（§3.1.4、§3.3，Figure 2、5，Table 3–7）"""
from lib import *

P = []
P.append(header("预训练目标：去噪明显胜过语言模型；去噪的各种变体差不多，按算力挑短目标",
                "四步探索：大方向 → 怎样破坏 → 破坏多少 → 连续片段多长；每步只换一个选择（§3.3，Figure 5，Table 3–7）",
                4, "§3.3 预训练目标"))

y0 = 176
# ---------------- top: span corruption example ----------------
P.append(rect(60, y0, W - 120, 204, "#FFFFFF", LINE, 1.4, 14))
P.append(text(84, y0 + 34, "基线目标怎样造样本（Figure 2）", 17, weight=700))
P.append(text(84, y0 + 56, "随机丢掉 15% 的 token；连续被丢的合成一段，换成一个本样本内唯一的 sentinel；目标只写被丢的片段", 12.5, fill=MUTED))
toks = ["Thank", "you", "for", "inviting", "me", "to", "your", "party", "last", "week", "."]
drop = {2, 3, 8}
x = 84
P.append(text(x, y0 + 98, "原文", 13, weight=700, fill=MUTED))
x = 150
for j, t in enumerate(toks):
    w = estimate_width(t, 14) + 22
    d = j in drop
    P.append(rect(x, y0 + 78, w, 30, ORANGE_L if d else PANEL2, ORANGE if d else "none", 1.2, 6))
    P.append(ctext(x + w / 2, y0 + 93, t, 14, fill=ORANGE if d else INK, weight=700 if d else 400))
    x += w + 6
P.append(text(x + 14, y0 + 98, "× = for、inviting、last 被选中", 12.5, fill=ORANGE))


def seq(x, y, items, size=14):
    out = []
    for t, kind in items:
        w = estimate_width(t, size) + 22
        if kind == "s":
            out.append(rect(x, y, w, 30, ORANGE, ORANGE, 1, 6))
            out.append(ctext(x + w / 2, y + 15, t, size, fill="#FFFFFF", weight=700, family=MONO))
        elif kind == "t":
            out.append(rect(x, y, w, 30, ORANGE_LL, ORANGE_L, 1, 6))
            out.append(ctext(x + w / 2, y + 15, t, size, fill=ORANGE, weight=700))
        else:
            out.append(rect(x, y, w, 30, BLUE_LL, BLUE_L, 1, 6))
            out.append(ctext(x + w / 2, y + 15, t, size))
        x += w + 6
    return "".join(out), x


P.append(text(84, y0 + 146, "输入", 13, weight=700, fill=BLUE))
s1, _ = seq(150, y0 + 126, [("Thank", "n"), ("you", "n"), ("<X>", "s"), ("me", "n"), ("to", "n"), ("your", "n"),
                            ("party", "n"), ("<Y>", "s"), ("week", "n"), (".", "n")])
P.append(s1)
P.append(text(84, y0 + 186, "目标", 13, weight=700, fill=ORANGE))
s2, xe = seq(150, y0 + 166, [("<X>", "s"), ("for", "t"), ("inviting", "t"), ("<Y>", "s"), ("last", "t"), ("<Z>", "s")])
P.append(s2)
P.append(text(xe + 14, y0 + 186, "← 只预测被丢的片段，目标短、训练快；<Z> 标记结束", 12.5, fill=MUTED))
P.append(text(720, y0 + 146, "← for inviting 连在一起，只用一个 <X>", 12.5, fill=MUTED))

# ---------------- bottom: four-stage flow ----------------
fy = y0 + 224
P.append(text(60, fy + 18, "探索流程（Figure 5）：每列只比一个选择；数字为 GLUE / SuperGLUE 平均，★ = 当时基线，橙 = 进入下一步", 14, weight=700))
cols = [
    ("① 大方向（Table 4）", [("Prefix LM", "80.69 / 65.27", False),
                         ("BERT 式：<M> / 随机词，还原全文", "82.96 / 69.85", True),
                         ("打乱顺序再还原", "73.17 / 58.47", False)],
     ["去噪（BERT 式）最好，", "Prefix LM 只在翻译上接近；", "打乱顺序最差。"]),
    ("② 怎样破坏（Table 5）", [("MASS 式：只用 <M>，还原全文", "82.32 / 69.28", False),
                          ("★ 片段换 sentinel，只预测片段", "83.28 / 71.36", True),
                          ("直接删掉，只预测被删 token", "84.44 / 68.67", False)],
     ["四种差别都小；后两种目标短。", "删除法 GLUE 高主要靠 CoLA", "（60.04 vs 53.84），SGLUE 反而低。"]),
    ("③ 破坏多少（Table 6）", [("10%", "82.82 / 69.55", False), ("★ 15%", "83.28 / 71.36", True),
                          ("25%", "83.00 / 70.48", False), ("50%", "81.27 / 70.33", False)],
     ["影响有限；50% 时 GLUE、", "SQuAD 明显下降，目标也更长。", "沿用 BERT 的 15%。"]),
    ("④ 片段多长（Table 7）", [("★ i.i.d.（不刻意成段）", "83.28 / 71.36", False), ("平均 2", "83.54 / 72.20", False),
                          ("平均 3", "83.49 / 72.53", True), ("平均 5", "83.40 / 72.23", False),
                          ("平均 10", "82.85 / 70.44", False)],
     ["平均 3 在多数非翻译任务上", "略好且显著，序列也更短", "→ 最终 T5 采用。"]),
]
cw = (W - 120 - 3 * 28) / 4
for k, (title, items, note) in enumerate(cols):
    cx = 60 + k * (cw + 28)
    cy = fy + 36
    P.append(rect(cx, cy, cw, 412, PANEL, LINE, 1.2, 12))
    P.append(text(cx + 16, cy + 30, title, 15, weight=700))
    n = len(items)
    rh = 52 if n <= 4 else 48
    for i, (nm, val, chosen) in enumerate(items):
        y = cy + 50 + i * (rh + 8)
        P.append(rect(cx + 12, y, cw - 24, rh, ORANGE_LL if chosen else "#FFFFFF", ORANGE if chosen else LINE,
                      1.6 if chosen else 1, 8))
        lines = [nm] if estimate_width(nm, 12.5) < cw - 50 else [nm[:len(nm) // 2 + 3], nm[len(nm) // 2 + 3:]]
        if len(lines) == 1:
            P.append(text(cx + 24, y + 21, nm, 12.5, weight=700 if chosen else 400, fill=ORANGE if chosen else INK))
            P.append(text(cx + 24, y + 41, val, 13, weight=700, fill=ORANGE if chosen else MUTED))
        else:
            P.append(text(cx + 24, y + 17, lines, 11.5, weight=700 if chosen else 400,
                          fill=ORANGE if chosen else INK, lh=1.3))
            P.append(text(cx + cw - 24, y + rh - 8, val, 12.5, weight=700, fill=ORANGE if chosen else MUTED,
                          anchor="end"))
    P.append(line(cx + 16, cy + 332, cx + cw - 16, cy + 332, LINE, 1))
    P.append(text(cx + 16, cy + 356, note, 12.5, lh=1.5))
    if k < 3:
        P.append(arrow(cx + cw + 4, cy + 200, cx + cw + 24, cy + 200, ORANGE, 2.2))

P.append(footer(4))
render("04-objectives", "".join(P))
