"""06 · 训练策略：微调方式与多任务学习（§3.5，Table 10–12）"""
from lib import *

P = []
P.append(header("训练策略：全参数微调最好；多任务预训练后再微调，与无监督预训练相当",
                "Text-to-text 下“多任务”就是把各数据集按比例混进同一批次；难点是混合比例（§3.5，Table 10–12）",
                6, "§3.5 训练策略"))

y0 = 176
METRICS = ["GLUE", "SQuAD", "SGLUE", "EnFr"]


def table(x, y, w, rows, colx, hl=None, rh=38, bad=None):
    """rows: (name, [vals], kind) kind in {'base','best','bad',None}."""
    out = []
    for c, h in zip(colx, METRICS):
        out.append(text(x + c, y, h, 12, weight=700, fill=MUTED, anchor="end"))
    base = rows[0][1]
    for i, (nm, vals, kind) in enumerate(rows):
        yy = y + 12 + i * rh
        fill = {"base": BLUE_LL, "best": ORANGE_LL, "bad": PANEL2}.get(kind, "#FFFFFF")
        stroke = ORANGE if kind == "best" else "none"
        out.append(rect(x + 10, yy, w - 20, rh - 6, fill, stroke, 1.2, 6))
        out.append(text(x + 22, yy + (rh - 6) / 2 + 5, nm, 12.5, weight=700 if kind in ("base", "best") else 400,
                        fill=BLUE if kind == "base" else (ORANGE if kind == "best" else INK)))
        for j, (c, v) in enumerate(zip(colx, vals)):
            d = v - base[j]
            col = INK if kind == "base" else (ORANGE if d >= 0 else MUTED)
            out.append(text(x + c, yy + (rh - 6) / 2 + 5, f"{v:.2f}", 12.5, anchor="end",
                            weight=700 if (kind != "base" and d >= 0) else 400, fill=col))
    return "".join(out)


# ---------------- left: fine-tuning methods ----------------
lw = 500
P.append(rect(60, y0, lw, 674, "#FFFFFF", LINE, 1.4, 14))
P.append(text(84, y0 + 36, "只更新一部分参数？（Table 10）", 17, weight=700))
P.append(text(84, y0 + 58, ["Adapter：每个 FFN 后插 dense-ReLU-dense 小块，", "只训练它和 LayerNorm；d = 内部维度。",
                            "逐层解冻：12 个阶段，每 2^{18}/12 步多放开一层。"], 12.5, fill=MUTED, lh=1.5))
cx = [250, 320, 390, 460]
rows10 = [("全参数（基线）", [83.28, 80.88, 71.36, 39.82], "base"),
          ("Adapter d = 32", [80.52, 79.32, 60.40, 17.88], None),
          ("Adapter d = 128", [81.51, 79.47, 63.03, 27.50], None),
          ("Adapter d = 512", [81.54, 79.18, 64.30, 33.98], None),
          ("逐层解冻", [82.50, 79.17, 70.79, 39.02], None)]
P.append(table(60, y0 + 140, lw, rows10, cx, rh=44))
P.append(text(84, y0 + 390, "四种替代方案在这四项上全部低于基线（灰色）", 11.5, fill=MUTED))
P.append(rect(76, y0 + 410, lw - 32, 248, PANEL, "none", 0, 10))
P.append(text(92, y0 + 440, "怎么读", 15, weight=700))
P.append(text(92, y0 + 468, [
    "① 没有一种省参数的方法追上全参数微调。",
    "② Adapter 的维度要跟任务数据量匹配：",
    "    SQuAD 这类小任务 d = 32 就接近；EnFr 这种",
    "    大任务 d = 32 只有 17.88 BLEU。",
    "③ 逐层解冻各项都略低，但微调更快。",
    "④ 原文另有 d = 2048 一行，数值与 d = 128 完全",
    "    相同，疑为排版错误，这里不列。"], 12.5, lh=1.62))

# ---------------- middle: mixing strategies ----------------
mx = 60 + lw + 20
mw = 470
P.append(rect(mx, y0, mw, 674, "#FFFFFF", LINE, 1.4, 14))
P.append(text(mx + 22, y0 + 36, "多任务一起训：怎么定比例（Table 11）", 17, weight=700))
P.append(text(mx + 22, y0 + 58, ["无监督任务也算一个“任务”；总步数 2^{19} + 2^{18}，", "不再单独微调，但每个任务可各挑最好检查点。"],
              12.5, fill=MUTED, lh=1.5))
# formulas
P.append(rect(mx + 16, y0 + 96, mw - 32, 112, PANEL, "none", 0, 10))
P.append(text(mx + 30, y0 + 122, "按样本数比例（上限 K）", 13.5, weight=700))
P.append(text(mx + 30, y0 + 146, "r_{m} = min(e_{m}, K) / Σ_{n} min(e_{n}, K)", 15, family=MATH))
P.append(text(mx + 30, y0 + 176, "温度 T：r_{m} 取 1/T 次方再归一化（K = 2^{21}）", 13))
P.append(text(mx + 30, y0 + 198, "均等：每个任务等概率", 13))
mix = [("基线：预训练 + 微调", 83.28, 71.36, "base"),
       ("均等", 76.13, 63.37, None),
       ("比例 K = 2^{16}", 80.45, 69.95, None),
       ("比例 K = 2^{18}", 81.67, 67.94, None),
       ("比例 K = 2^{19}", 81.42, 67.30, None),
       ("比例 K = 2^{21}", 79.83, 65.10, None),
       ("温度 T = 2", 81.90, 69.92, None),
       ("温度 T = 8", 77.21, 66.07, None)]
lo, hi = 60, 85
bx, bwid = mx + 190, mw - 250
X = lambda v: bx + bwid * (v - lo) / (hi - lo)
P.append(text(bx, y0 + 234, "GLUE（深）/ SGLUE（浅），横轴 60–85", 11.5, fill=MUTED))
for i, (nm, g, sg, kind) in enumerate(mix):
    y = y0 + 246 + i * 40
    P.append(text(mx + 22, y + 20, nm, 12.5, weight=700 if kind else 400, fill=BLUE if kind else INK))
    P.append(rect(bx, y + 4, X(g) - bx, 13, BLUE if kind else ORANGE, "none", 0, 3))
    P.append(text(X(g) + 6, y + 15, f"{g:.2f}", 11, weight=700))
    P.append(rect(bx, y + 20, X(sg) - bx, 11, BLUE_L if kind else ORANGE_L, "none", 0, 3))
    P.append(text(X(sg) + 6, y + 30, f"{sg:.2f}", 10.5, fill=MUTED))
P.append(text(mx + 22, y0 + 584, ["每种混合都不如“预训练 + 微调”。均等最差；按比例混时", "多数任务有个 K 的甜点区，EnFr 则 K 越大越好；",
                                   "温度法 T = 2 在多数任务上最好。表中省略了 K = 2^{17}、2^{20}", "与 T = 4 三行。"],
              12, lh=1.5))

# ---------------- right: combining ----------------
rx = mx + mw + 20
rw = W - 60 - rx
P.append(rect(rx, y0, rw, 674, ORANGE_LL, ORANGE, 1.5, 14))
P.append(text(rx + 22, y0 + 36, "多任务 + 微调（Table 12）", 17, weight=700, fill=ORANGE))
P.append(text(rx + 22, y0 + 58, "多任务混合（K = 2^{19}）预训练 2^{19} 步，再逐任务微调", 12, fill=MUTED))
t12 = [("无监督预训练 + 微调", "基线", 83.28, 71.36, 39.82, BLUE),
       ("多任务训练（不微调）", "", 81.42, 67.30, 36.30, MUTED),
       ("多任务预训练 + 微调", "最终 T5 采用", 83.11, 71.03, 39.80, ORANGE),
       ("留一法多任务", "目标任务不进预训练", 81.98, 71.68, 39.79, INK),
       ("只用有监督任务预训练", "去掉无监督任务", 79.93, 65.36, 40.13, MUTED)]
for i, (nm, sub, g, sg, ef, col) in enumerate(t12):
    y = y0 + 80 + i * 78
    P.append(rect(rx + 14, y, rw - 28, 70, "#FFFFFF", ORANGE if col == ORANGE else "none", 1.6, 10))
    P.append(text(rx + 28, y + 24, nm, 14, weight=700, fill=col if col != MUTED else INK))
    if sub:
        P.append(text(rx + rw - 28, y + 24, sub, 11.5, fill=col if col != INK else MUTED, anchor="end", weight=600))
    P.append(segs(rx + 28, y + 52, [("GLUE ", MUTED, 400), (f"{g:.2f}", INK, 700), ("   SGLUE ", MUTED, 400),
                                    (f"{sg:.2f}", INK, 700), ("   EnFr ", MUTED, 400), (f"{ef:.2f}", INK, 700)], 13))
P.append(text(rx + 22, y0 + 488, "怎么读", 15, weight=700))
P.append(text(rx + 22, y0 + 514, [
    "① 多任务预训练后再微调 ≈ 基线，还能在",
    "    预训练全程监控下游表现 → 最终 T5 采用。",
    "② 留一法只略差：多任务预训练没有严重的",
    "    任务干扰，模型仍能适应没见过的任务。",
    "③ 去掉无监督任务，除翻译外全面变差：",
    "    无监督预训练对非翻译任务很关键。"], 12.5, lh=1.62))

P.append(footer(6))
render("06-training-strategy", "".join(P))
