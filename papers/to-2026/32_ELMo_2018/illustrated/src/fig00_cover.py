"""00 · 封面：一句话贡献 + “同一个 play，两个向量”的视觉锚点"""
from lib import *

P = []
# ---------------- left: title block ----------------
P.append(text(60, 92, "论文方法图解 · 共 7 张", 17, fill=MUTED, weight=700))
P.append(text(60, 156, ["Deep contextualized", "word representations"], 38, weight=800, lh=1.22))
P.append(text(60, 252, "ELMo：词向量不再查表，而是整句话的函数", 26, weight=600))
P.append(text(60, 284, "Peters, Neumann, Iyyer, Gardner, Clark, Lee, Zettlemoyer · AI2 / UW · NAACL 2018", 14, fill=MUTED))

P.append(rect(60, 310, 640, 150, PANEL, LINE, 1.4, 12))
P.append(text(84, 344, "一句话", 15, weight=700))
P.append(text(84, 380, ["先在 1B Word Benchmark 上预训练一个两层**双向语言模型（biLM）**，",
                        "冻结后为每个词算出 3 层上下文相关的表示；每个任务只学几个标量，",
                        "**把这 3 层按需混合**，拼进原有模型。6 个任务全部刷新最好成绩。"], 17, lh=1.55))

P.append(text(60, 498, "三个组成部分", 15, weight=700, fill=MUTED))
parts = [("字符 CNN", "词形 → 512 维", BLUE, BLUE_LL),
         ("两层 biLM", "正向 + 反向 LSTM", BLUE, BLUE_L),
         ("Scalar Mix", "任务学 s 与 γ", ORANGE, ORANGE_L)]
for i, (a, b_, col, fill) in enumerate(parts):
    x = 60 + i * 216
    P.append(rect(x, 512, 204, 72, fill, col, 1.5, 10))
    P.append(ctext(x + 102, 536, a, 16, fill=col, weight=700))
    P.append(ctext(x + 102, 564, b_, 13, fill=INK))
    if i:
        P.append(arrow(x - 11, 548, x - 1, 548, INK, 2))

P.append(text(60, 622, "目录", 15, weight=700, fill=MUTED))
toc = ["01 方法总览：预训练、冻结、混合", "02 biLM 预训练：字符 CNN + 双向 LSTM",
       "03 Scalar Mix：任务自己选层", "04 接入任务模型：插在哪、怎么调",
       "05 各层学到了什么、少数据时更有用", "06 关键结果：6 个任务"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 330, 648 + row * 25, t, 14))

# ---------------- right: same word, two vectors ----------------
rx, ry, rw, rh = 760, 60, 780, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "同一个 play，出现两次，得到两个向量", 18, weight=700))
P.append(text(rx + 24, ry + 64, "例句取自论文 Table 4：一句是棒球场上的防守，一句是百老汇的一出戏", 14, fill=MUTED))

sents = [("A", "… made a spectacular play on Alusik's grounder", "体育：一次防守"),
         ("B", "… signed to do a Broadway play for Garson", "戏剧：一出戏")]


def strip(x, y, vals, col_hi, col_lo, cell=26):
    return grid(x, y, 1, len(vals), cell, fill_fn=lambda r, c: mix(col_lo, col_hi, vals[c]), stroke="#FFFFFF", sw=2)


# left column: static lookup
lx = rx + 30
P.append(rect(lx, ry + 90, 290, 500, PANEL, LINE, 1.2, 12))
P.append(text(lx + 20, ry + 122, "静态词向量（GloVe）：查表", 16, weight=700, fill=MUTED))
for i, (k, s, gloss) in enumerate(sents):
    y = ry + 150 + i * 92
    P.append(rect(lx + 20, y, 250, 70, "#FFFFFF", LINE, 1.2, 8))
    P.append(text(lx + 34, y + 26, f"句 {k} · {gloss}", 13, weight=700))
    P.append(text(lx + 34, y + 50, s.replace("… ", "")[:26] + "…", 12, fill=MUTED, italic=True))
for yy in (ry + 185, ry + 277):
    P.append(path(f"M{lx + 270},{yy} L{lx + 278},{yy} L{lx + 278},{ry + 340}", MUTED, 1.6))
P.append(poly_arrow([(lx + 278, ry + 340), (lx + 145, ry + 340), (lx + 145, ry + 362)], MUTED, 1.8))
P.append(box(lx + 45, ry + 366, 200, 46, "embedding[ play ]", 15, fill="#FFFFFF", stroke=MUTED, color=INK, weight=600))
P.append(arrow(lx + 145, ry + 412, lx + 145, ry + 436, MUTED, 1.6))
gv = [0.2, 0.7, 0.45, 0.9, 0.3, 0.6, 0.15, 0.8]
P.append(strip(lx + 41, ry + 442, gv, "#4B5563", "#E5E7EB"))
P.append(ctext(lx + 145, ry + 492, "两句拿到同一个向量", 15, fill=INK, weight=700))
P.append(ctext(lx + 145, ry + 520, ["最近邻：playing、game、played、", "players、football……"], 12, fill=MUTED, lh=1.45))

# right column: ELMo
ex = rx + 345
P.append(rect(ex, ry + 90, 405, 500, BLUE_LL, BLUE, 1.4, 12))
P.append(text(ex + 20, ry + 122, "ELMo：整句话的函数", 16, weight=700, fill=BLUE))
va = [0.85, 0.2, 0.6, 0.1, 0.95, 0.35, 0.7, 0.25]
vb = [0.15, 0.75, 0.3, 0.9, 0.2, 0.8, 0.1, 0.65]
for i, (k, s, gloss) in enumerate(sents):
    y = ry + 150 + i * 220
    P.append(rect(ex + 20, y, 365, 44, "#FFFFFF", LINE, 1.2, 8))
    P.append(text(ex + 32, y + 28, f"句 {k}：" + s, 12, fill=INK, italic=True))
    # mini biLM stack
    sx, sy = ex + 40, y + 62
    for li, nm in enumerate(["h₂ biLSTM 第二层", "h₁ biLSTM 第一层", "h₀ 字符层"]):
        P.append(box(sx, sy + li * 34, 150, 28, nm, 12, fill=mix(BLUE_L, "#FFFFFF", li * 0.3), stroke=BLUE,
                     color=BLUE, weight=600, rx=6))
    P.append(arrow(ex + 202, y + 48, ex + 202, y + 58, MUTED, 1.2))
    # mixer
    mx, my = ex + 245, sy + 49
    for li in range(3):
        P.append(path(f"M{sx + 150},{sy + li * 34 + 14} C{mx - 20},{sy + li * 34 + 14} {mx - 30},{my} {mx - 22},{my}",
                      ORANGE, 1.4))
    P.append(circle(mx, my, 22, ORANGE_L, ORANGE, 1.8))
    P.append(ctext(mx, my, "γΣs", 14, fill=ORANGE, weight=700, family=MATH))
    P.append(arrow(mx + 22, my, mx + 40, my, INK, 1.6))
    P.append(strip(ex + 292, my - 13, (va if i == 0 else vb)[:3], BLUE, BLUE_LL, cell=26))
    P.append(text(ex + 292, my + 34, f"ELMo(play | {k})", 12, fill=BLUE, weight=700))
P.append(rect(ex + 20, ry + 528, 365, 48, "#FFFFFF", LINE, 1.2, 8))
P.append(ctext(ex + 202, ry + 552, ["蓝 = 冻结的 biLM 表示；橙 = 每个任务学的 s₀,s₁,s₂ 与 γ"], 12, fill=INK))

# ---------------- bottom stat cards ----------------
cy = 712
stats = [("6 / 6", "任务刷新最好成绩", "问答、蕴含、SRL、指代、NER、情感", BLUE),
         ("24.9%", "SQuAD 相对误差下降", "F1 81.1 → 85.8（CoVe 只 +1.8）", BLUE),
         ("4 个数", "每处插入只学这么多", "3 个层权重 s_{j} + 1 个缩放 γ", ORANGE),
         ("1% ≈ 10%", "SRL 训练数据", "ELMo 用 1% 数据 ≈ 基线用 10%", BLUE)]
cw = (W - 120 - 3 * 20) / 4
for i, (big, lab, sub, col) in enumerate(stats):
    x = 60 + i * (cw + 20)
    P.append(rect(x, cy, cw, 128, "#FFFFFF", LINE, 1.2, 12))
    P.append(text(x + 22, cy + 52, big, 34, weight=800, fill=col))
    P.append(text(x + 22, cy + 84, lab, 15, weight=600))
    P.append(text(x + 22, cy + 110, sub, 13, fill=MUTED))

P.append(text(60, H - 22, SOURCE, 13, fill=FAINT))
P.append(text(W - 60, H - 22, f"00 / {TOTAL_PAGES:02d}", 15, fill=MUTED, weight=600, anchor="end"))
render("00-cover", "".join(P))
