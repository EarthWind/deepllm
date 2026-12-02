"""05 · 各层学到了什么（Table 4–6）与样本效率（Section 5.4，Figure 1）"""
from lib import *

P = []
P.append(header("各层学到了什么：低层偏句法，高层偏词义",
                "直接拿 biLM 某一层的表示做词义消歧和词性标注，不加复杂模型；再看少数据时 ELMo 的作用（Section 5.3–5.4）",
                5, "分析"))

y0, ph = 176, 520
# ================= left: play neighbours =================
lx, lw = 60, 520
P.append(rect(lx, y0, lw, ph, "#FFFFFF", LINE, 1.4, 14))
P.append(text(lx + 22, y0 + 36, "“play” 的最近邻（Table 4）", 19, weight=700))
P.append(text(lx + 22, y0 + 66, "GloVe：一个词只有一个向量", 15, weight=700, fill=MUTED))
nb = ["playing", "game", "games", "played", "players", "plays", "player", "Play", "football", "multiplayer"]
x, y = lx + 22, y0 + 82
for w_ in nb:
    cw_ = estimate_width(w_, 13) + 20
    if x + cw_ > lx + lw - 22:
        x, y = lx + 22, y + 36
    P.append(chip(x, y, cw_, 28, w_, fill=PANEL2, stroke=LINE, size=13, weight=500))
    x += cw_ + 8
P.append(text(lx + 22, y0 + 172, "动词、名词混在一起，几乎全是体育义项", 13, fill=MUTED))
P.append(text(lx + 22, y0 + 214, "biLM：按整句找最近邻句子（SemCor）", 15, weight=700, fill=BLUE))
pairs = [("Chico Ruiz made a spectacular play on Alusik's grounder …",
          "… commended for … his all-round excellent play.", "体育：比赛中的表现"),
         ("Olivia De Havilland signed to do a Broadway play for Garson …",
          "… handed fat roles in a successful play …", "戏剧：一出戏")]
for i, (src, nn, gloss) in enumerate(pairs):
    yy = y0 + 232 + i * 136
    P.append(rect(lx + 22, yy, lw - 44, 120, BLUE_LL, BLUE, 1.2, 10))
    P.append(text(lx + 38, yy + 26, "源句", 12, fill=MUTED, weight=700))
    P.append(text(lx + 80, yy + 26, src, 12, italic=True))
    P.append(arrow(lx + 60, yy + 40, lx + 60, yy + 64, BLUE, 1.4))
    P.append(text(lx + 38, yy + 84, "近邻", 12, fill=MUTED, weight=700))
    P.append(text(lx + 80, yy + 84, nn, 12, italic=True))
    P.append(tag(lx + lw - 44 - estimate_width(gloss, 12) - 18, yy + 94, gloss, fill=BLUE, size=12, h=20, pad=8))
P.append(text(lx + 22, y0 + 506, "词性和词义都被上下文区分开了", 13, fill=BLUE, weight=700))

# ================= middle: probing =================
mx, mw = 610, 520
P.append(rect(mx, y0, mw, ph, "#FFFFFF", LINE, 1.4, 14))
P.append(text(mx + 22, y0 + 36, "单层探测：哪一层更懂什么", 19, weight=700))
P.append(text(mx + 22, y0 + 62, "蓝 = ELMo 的 biLM；灰 = CoVe（翻译编码器）", 12, fill=MUTED))


def probe(y, title, sub, rows, lo, hi, ref, ref_lab, note):
    out = [text(mx + 22, y, title, 15, weight=700), text(mx + 22, y + 22, sub, 12, fill=MUTED)]
    bx0, bw = mx + 150, 300
    xr = bx0 + bw * (ref - lo) / (hi - lo)
    out.append(line(xr, y + 38, xr, y + 40 + len(rows) * 32, INK, 1.2, dash="4 3"))
    out.append(text(xr + 30, y + 52 + len(rows) * 32, ref_lab, 11, fill=INK, anchor="end"))
    for i, (lab, v, col) in enumerate(rows):
        yy = y + 40 + i * 32
        out.append(text(bx0 - 10, yy + 17, lab, 13, anchor="end"))
        w = bw * (v - lo) / (hi - lo)
        out.append(rect(bx0, yy + 4, w, 18, col, "none", 0, 3))
        out.append(rect(bx0 + w + 3, yy + 4, 36, 18, "#FFFFFF", "none", 0, 2))
        out.append(text(bx0 + w + 6, yy + 18, f"{v}", 13, weight=700, fill=BLUE if col == BLUE else MUTED))
    out.append(text(mx + 22, y + 66 + len(rows) * 32 + 6, note, 13, fill=BLUE, weight=700))
    return "".join(out)


P.append(probe(y0 + 96, "词义消歧 WSD（Table 5，F1）", "1-近邻：用该层表示找最像的训练义项",
               [("biLM 第二层", 69.0, BLUE), ("biLM 第一层", 67.4, mix(BLUE, "#FFFFFF", 0.45)),
                ("CoVe 第二层", 64.7, "#9CA3AF"), ("CoVe 第一层", 59.4, "#D1D5DB")],
               55, 72, 65.9, "WordNet 第一义项 65.9", "词义：第二层（高层）更好"))
P.append(probe(y0 + 330, "词性标注 POS（Table 6，准确率）", "只加一个线性分类器",
               [("biLM 第一层", 97.3, BLUE), ("biLM 第二层", 96.8, mix(BLUE, "#FFFFFF", 0.45)),
                ("CoVe 第一层", 93.3, "#9CA3AF")],
               92, 98.5, 97.8, "专用 biLSTM 最佳 97.8", "句法：第一层（低层）更好"))

# ================= right: sample efficiency =================
rx, rw = 1160, 380
P.append(rect(rx, y0, rw, ph, BLUE_LL, BLUE, 1.6, 14))
P.append(text(rx + 22, y0 + 36, "少数据时更有用（§5.4）", 19, weight=700, fill=BLUE))
cards = [("486 → 10", "SRL 达到基线最好成绩所需 epoch", "参数更新次数减少 98%"),
         ("1% ≈ 10%", "SRL：ELMo 用 1% 训练集", "≈ 基线用 10% 训练集的 F1"),
         ("越少越明显", "Figure 1：SNLI、SRL 训练集 0.1%–100%", "数据越少，有无 ELMo 差距越大")]
for i, (big, a, b_) in enumerate(cards):
    y = y0 + 62 + i * 146
    P.append(rect(rx + 22, y, rw - 44, 130, "#FFFFFF", BLUE, 1.2, 10))
    P.append(text(rx + 40, y + 50, big, 32, weight=800, fill=BLUE))
    P.append(text(rx + 40, y + 84, a, 14, weight=600))
    P.append(text(rx + 40, y + 110, b_, 13, fill=MUTED))

# ================= bottom =================
cy = 722
P.append(rect(60, cy, W - 120, 124, PANEL, LINE, 1.2, 12))
P.append(text(84, cy + 36, "这一页解释了上一页的设计", 17, weight=700))
tk = [("不同层存不同信息", "所以不该只取顶层"),
      ("任务需求不同", "所以让每个任务学自己的层权重"),
      ("biLM 比 CoVe 更可迁移", "两项探测都领先，下游也领先")]
cw = (W - 168 - 2 * 20) / 3
for i, (a, b_) in enumerate(tk):
    x = 84 + i * (cw + 20)
    P.append(step_badge(x + 14, cy + 74, i + 1, INK, 13))
    P.append(text(x + 36, cy + 80, a, 15, weight=700))
    P.append(text(x + 36, cy + 106, b_, 13, fill=MUTED))

P.append(footer(5))
render("05-layers-and-efficiency", "".join(P))
