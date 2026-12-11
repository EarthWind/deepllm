"""06 · 向量算术：类比测试（1301 §4、表 1、表 8）、国家—首都结构（1310 图 2）、加法组合（1310 §5、表 5）"""
from lib import *

P = []
P.append(header("向量算术：关系是位移，组合是相加",
                "左：类比题怎么出、怎么判（1301 §4）；中：国家与首都的结构（仿 1310 图 2）；右：两个词向量直接相加（1310 §5）",
                6, "学到了什么 · 1301 §4–5 / 1310 §5"))

ty, th = 172, 470
# ---------- left: analogy procedure ----------
lx, lw = 60, 500
P.append(rect(lx, ty, lw, th, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 22, ty + 34, "类比题：big : biggest :: small : ?", 17, weight=800, fill=BLUE))
steps = [("算", "X = vec(biggest) − vec(big) + vec(small)"),
         ("找", "在全部词向量里找与 X 余弦相似度最高的词"),
         ("排", "三个输入词不算候选"),
         ("判", "必须正好是 smallest；同义词也算错")]
for i, (k, s) in enumerate(steps):
    y = ty + 70 + i * 48
    P.append(step_badge(lx + 36, y, k, BLUE, 15))
    P.append(text(lx + 62, y + 6, s, 14.5, family=FONT))
P.append(line(lx + 22, ty + 262, lx + lw - 22, ty + 262, LINE, 1))
P.append(text(lx + 22, ty + 292, "测试集（1301 表 1）：5 类语义 8869 题 + 9 类句法 10675 题", 14.5, weight=700))
ex = [("语义", "Athens : Greece :: Oslo : Norway"),
      ("语义", "Chicago : Illinois :: Stockton : California"),
      ("语义", "brother : sister :: grandson : granddaughter"),
      ("句法", "great : greater :: tough : tougher"),
      ("句法", "walking : walked :: swimming : swam"),
      ("句法", "mouse : mice :: dollar : dollars")]
for i, (k, s) in enumerate(ex):
    y = ty + 324 + i * 24
    P.append(text(lx + 22, y, k, 13, fill=ORANGE if k == "语义" else BLUE, weight=700))
    P.append(text(lx + 62, y, s, 13.5, family=MONO))

# ---------- middle: country-capital ----------
mx = lx + lw + 18
mw = 520
P.append(rect(mx, ty, mw, th, "#FFFFFF", LINE, 1.2, 12))
P.append(text(mx + 22, ty + 34, "国家 → 首都：每一对的位移几乎平行", 17, weight=800))
P.append(text(mx + 22, ty + 58, "示意，非真实坐标；原图是 1000 维 Skip-gram 向量的 PCA 二维投影（1310 图 2）", 12.5, fill=MUTED))
names = [("China", "Beijing"), ("Russia", "Moscow"), ("Japan", "Tokyo"), ("Turkey", "Ankara"),
         ("Poland", "Warsaw"), ("Germany", "Berlin"), ("France", "Paris"), ("Italy", "Rome"),
         ("Greece", "Athens"), ("Spain", "Madrid"), ("Portugal", "Lisbon")]
pairs = [(c, 1.9 - i * 0.32, k, 1.9 - i * 0.32 - 0.2) for i, (c, k) in enumerate(names)]
cxl, cxr = mx + 140, mx + 380
cy0, cys = ty + 270, 92


def Yv(v):
    return cy0 - v * cys


for c, yc, k, yk in pairs:
    P.append(path(f"M{cxl + 6},{Yv(yc)} L{cxr - 10},{Yv(yk)}", ORANGE, 1.3, arrow=True, opacity=0.85))
for c, yc, k, yk in pairs:
    P.append(circle(cxl, Yv(yc), 4.5, BLUE, BLUE, 1))
    P.append(text(cxl - 10, Yv(yc) + 5, c, 13, anchor="end", family=MONO, weight=600))
    P.append(circle(cxr, Yv(yk), 4.5, BLUE, BLUE, 1))
    P.append(text(cxr + 10, Yv(yk) + 5, k, 13, family=MONO, weight=600))
P.append(text(mx + 22, ty + th - 18, "训练时从没告诉模型“首都”是什么，这个结构是从上下文里自己长出来的", 13, fill=INK))

# ---------- right: additive ----------
rx = mx + mw + 18
rw = W - 60 - rx
P.append(rect(rx, ty, rw, th, BLUE_LL, BLUE, 1.4, 12))
P.append(text(rx + 22, ty + 34, "直接相加也有意义（1310 表 5）", 17, weight=800, fill=BLUE))
P.append(text(rx + 22, ty + 58, "两个向量之和的最近邻（前 2 个，用短语版 Skip-gram）", 12.5, fill=MUTED))
adds = [("Czech + currency", "koruna, Check crown"),
        ("Vietnam + capital", "Hanoi, Ho Chi Minh City"),
        ("German + airlines", "airline Lufthansa, carrier Lufthansa"),
        ("Russian + river", "Moscow, Volga River"),
        ("French + actress", "Juliette Binoche, Vanessa Paradis")]
for i, (a, b) in enumerate(adds):
    y = ty + 84 + i * 50
    P.append(text(rx + 22, y + 14, a, 14.5, weight=700, family=MONO))
    P.append(text(rx + 40, y + 36, "→ " + b, 13.5, fill=BLUE, family=FONT))
P.append(rect(rx + 16, ty + 344, rw - 32, 112, "#FFFFFF", BLUE, 1, 8))
P.append(text(rx + 30, ty + 370, ["为什么能加：词向量 ≈ 它的上下文分布的对数，",
                                  "相加 ≈ 两个上下文分布相乘，相当于“与”：",
                                  "同时和 Russian、river 一起出现的词得分最高，",
                                  "于是落到 Volga River 附近"], 13.5, lh=1.55))

# ---------- bottom: Table 8 ----------
by = 664
P.append(text(60, by, "1301 表 8：用最好的 Skip-gram（300 维，7.83 亿词）做类比的真实输出 —— 按精确匹配算，这张表只有约 60% 对", 16, weight=700))
rows = [("France : Paris", "Italy : Rome", True), ("Einstein : scientist", "Messi : midfielder", True),
        ("Sarkozy : France", "Merkel : Germany", True), ("copper : Cu", "gold : Au", True),
        ("Japan : sushi", "Germany : bratwurst", True), ("Microsoft : Windows", "Google : Android", True),
        ("big : bigger", "small : larger", False), ("copper : Cu", "uranium : plutonium", False)]
cw = (W - 120 - 3 * 14) / 4
for i, (a, b, ok) in enumerate(rows):
    col, row = i % 4, i // 4
    x = 60 + col * (cw + 14)
    y = by + 18 + row * 82
    P.append(rect(x, y, cw, 70, "#FFFFFF" if ok else ORANGE_LL, LINE if ok else ORANGE, 1.2, 8))
    P.append(text(x + 16, y + 28, a, 14, fill=MUTED, family=MONO))
    P.append(text(x + 16, y + 54, "→ " + b, 15, weight=700, fill=INK if ok else ORANGE, family=MONO))
    if not ok:
        P.append(text(x + cw - 14, y + 28, "答错", 13, fill=ORANGE, weight=800, anchor="end"))

P.append(footer(6))
render("06-vector-arithmetic", "".join(P))
