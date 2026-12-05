"""05 · C4 语料与数据实验（§2.2、§3.4，Table 8–9）"""
from lib import *

P = []
P.append(header("C4：把一个月的 Common Crawl 洗成约 750GB 干净英文；数据要大，不能反复用",
                "过滤规则全部是启发式；领域内小语料能在个别任务上更好，但重复太多次会伤性能（§2.2、§3.4，Table 8–9）",
                5, "§2.2 / §3.4 预训练数据"))

y0 = 176
# ---------------- left: pipeline ----------------
lw = 560
P.append(rect(60, y0, lw, 674, "#FFFFFF", LINE, 1.4, 14))
P.append(text(84, y0 + 36, "C4 的清洗流程（§2.2）", 17, weight=700))
P.append(box(84, y0 + 56, lw - 48, 54, "Common Crawl · 2019 年 4 月", 15, fill=PANEL2, stroke=LINE,
             sub="网页抽取文本，每月约 20TB，大多不是自然语言", sub_size=12))
filters = [("行", "只留以句末标点（. ! ? 或结尾引号）结束的行"),
           ("行", "只留至少 5 个词的行；含 “Javascript” 的行删掉"),
           ("行", "删掉含 terms of use、cookie policy 等政策声明的行"),
           ("页", "少于 3 句的页面整页丢弃"),
           ("页", "含脏词表中任一词的页面丢弃"),
           ("页", "含 “lorem ipsum” 或花括号 “{” 的页面丢弃（排除代码）"),
           ("清", "删掉维基式引用标记 [1]、[citation needed]"),
           ("去重", "任何出现多次的三句片段只留一份"),
           ("语言", "langdetect 判为英文的概率 ≥ 0.99")]
for i, (k, v) in enumerate(filters):
    y = y0 + 130 + i * 44
    P.append(rect(84, y, 52, 34, ORANGE_L, "none", 0, 6))
    P.append(ctext(110, y + 17, k, 13, fill=ORANGE, weight=700))
    P.append(text(148, y + 22, v, 12.5))
P.append(arrow(lw / 2 + 60, y0 + 520, lw / 2 + 60, y0 + 540, ORANGE, 2.2))
P.append(rect(84, y0 + 546, lw - 48, 62, ORANGE, ORANGE, 1, 10))
P.append(ctext(60 + lw / 2, y0 + 566, "C4：Colossal Clean Crawled Corpus", 16, fill="#FFFFFF", weight=700))
P.append(ctext(60 + lw / 2, y0 + 590, "约 750GB（Table 8 记为 745GB）· 随 TensorFlow Datasets 公开", 12.5, fill="#FFFFFF"))
P.append(text(84, y0 + 634, ["比当时多数预训练语料大几个数量级；基线只用其中 34B token，", "从不重复。"], 12, fill=MUTED, lh=1.5))

# ---------------- middle: Table 8 ----------------
mx = 60 + lw + 20
mw = 470
P.append(rect(mx, y0, mw, 674, BLUE_LL, BLUE, 1.5, 14))
P.append(text(mx + 22, y0 + 36, "换语料（Table 8）", 17, weight=700, fill=BLUE))
P.append(text(mx + 22, y0 + 58, "同一基线，只换预训练语料；GLUE / SuperGLUE", 12.5, fill=MUTED))
t8 = [("C4", "745GB", 83.28, 71.36, True), ("C4 未过滤", "6.1TB", 81.46, 68.04, False),
      ("RealNews-like", "35GB", 83.83, 72.38, False), ("WebText-like", "17GB", 84.03, 71.40, False),
      ("Wikipedia", "16GB", 81.85, 68.01, False), ("Wikipedia + TBC", "20GB", 83.65, 73.24, False)]
lo, hi = 66, 86
bx, bwid = mx + 180, mw - 220
X = lambda v: bx + bwid * (v - lo) / (hi - lo)
for i, (nm, sz, g, sg, star) in enumerate(t8):
    y = y0 + 80 + i * 58
    P.append(text(mx + 22, y + 18, ("★ " if star else "") + nm, 13.5, weight=700, fill=BLUE if star else INK))
    P.append(text(mx + 22, y + 38, sz, 12, fill=MUTED))
    P.append(rect(bx, y + 6, X(g) - bx, 14, BLUE if star else (FAINT if i in (1, 4) else BLUE_L), "none", 0, 3))
    P.append(text(X(g) + 6, y + 18, f"{g:.2f}", 11.5, weight=700))
    P.append(rect(bx, y + 26, X(sg) - bx, 14, ORANGE if i == 5 else ORANGE_L, "none", 0, 3))
    P.append(text(X(sg) + 6, y + 38, f"{sg:.2f}", 11.5, weight=700, fill=ORANGE if i == 5 else INK))
P.append(text(bx, y0 + 436, f"横轴从 {lo} 开始；上条 GLUE，下条 SuperGLUE", 11, fill=MUTED))
P.append(line(mx + 22, y0 + 452, mx + mw - 22, y0 + 452, BLUE_L, 2))
P.append(text(mx + 22, y0 + 480, "怎么读", 15, weight=700))
P.append(text(mx + 22, y0 + 506, [
    "① 不过滤的 C4 每项都比 C4 差：清洗有用。",
    "② 领域对口的小语料在个别任务上更好：",
    "    Wiki + TBC → MultiRC EM 25.78 → 50.93",
    "    RealNews-like → ReCoRD EM 68.16 → 73.72",
    "③ 但 WebText-like 要从 12 个月的 Common Crawl",
    "    里筛，最后只有 C4 的约 1/40。"], 12.5, lh=1.62))

# ---------------- right: Table 9 ----------------
rx = mx + mw + 20
rw = W - 60 - rx
P.append(rect(rx, y0, rw, 674, "#FFFFFF", LINE, 1.4, 14))
P.append(text(rx + 22, y0 + 36, "数据太小、反复用（Table 9）", 17, weight=700))
P.append(text(rx + 22, y0 + 58, "只取 C4 前 N 个 token，仍训满 2^{35} token", 12.5, fill=MUTED))
t9 = [("全量", "0", 83.28, 80.88, 71.36), ("2^{29}", "64", 82.87, 80.97, 72.03),
      ("2^{27}", "256", 82.62, 79.78, 69.97), ("2^{25}", "1,024", 79.55, 76.27, 64.76),
      ("2^{23}", "4,096", 76.34, 70.92, 59.29)]
cx = [rx + 22, rx + 102, rx + 190, rx + 260, rx + 330]
for c, h in zip(cx, ["token 数", "重复次数", "GLUE", "SQuAD", "SGLUE"]):
    P.append(text(c, y0 + 92, h, 12, weight=700, fill=MUTED))
for i, (n, rep, g, sq, sg) in enumerate(t9):
    y = y0 + 104 + i * 44
    bad = i >= 3
    P.append(rect(rx + 12, y, rw - 24, 36, ORANGE_LL if bad else (BLUE_LL if i == 0 else "#FFFFFF"), "none", 0, 6))
    P.append(text(cx[0], y + 24, n, 13.5, weight=700))
    P.append(text(cx[1], y + 24, rep, 13.5, weight=700, fill=ORANGE if bad else INK))
    for c, v in zip(cx[2:], (g, sq, sg)):
        P.append(text(c, y + 24, f"{v}", 13, fill=ORANGE if bad else INK, weight=700 if bad else 400))

# small line chart of GLUE vs repeats
gy0 = y0 + 340
P.append(text(rx + 22, gy0, "GLUE 随重复次数下降", 13.5, weight=700))
pts = [(0, 83.28), (1, 82.87), (2, 82.62), (3, 79.55), (4, 76.34)]
gx, gw, gh = rx + 50, rw - 90, 130
Y = lambda v: gy0 + 24 + gh * (84 - v) / (84 - 75)
Xp = lambda k: gx + gw * k / 4
P.append(line(gx, gy0 + 24 + gh, gx + gw, gy0 + 24 + gh, LINE, 1))
d = " ".join(f"{'M' if k == 0 else 'L'}{Xp(k):.1f},{Y(v):.1f}" for k, v in pts)
P.append(path(d, ORANGE, 2.4))
for k, v in pts:
    P.append(circle(Xp(k), Y(v), 5, ORANGE if k >= 3 else "#FFFFFF", ORANGE, 2))
for k, lab in enumerate(["0", "64", "256", "1K", "4K"]):
    P.append(text(Xp(k), gy0 + 24 + gh + 20, lab, 11.5, fill=MUTED, anchor="middle"))
P.append(text(gx + gw / 2, gy0 + 24 + gh + 40, "重复次数（纵轴 75–84）", 11, fill=MUTED, anchor="middle"))
P.append(text(rx + 22, y0 + 568, [
    "重复 64 次影响不大；到 1,024 次明显变差。",
    "训练 loss 随语料变小而明显更低（Figure 6），",
    "作者推测是开始记忆预训练数据。",
    "→ 尽量用大语料；最终 T5 也因此坚持用 C4。"], 12.5, lh=1.6))

P.append(footer(5))
render("05-c4-data", "".join(P))
