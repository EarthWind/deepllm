"""04 · 负采样：1 个真实上下文词 + k 个噪声词，逻辑回归分开（1310 §2.2 式 4）"""
from lib import *

P = []
P.append(header("负采样：不再算整个词表，只把真词和 k 个噪声词分开",
                "左：一个训练样本怎么变成 k + 1 个二分类（例子中的噪声词是示意）；右：式 4 与噪声分布 U(w)^{3/4}/Z",
                4, "核心机制 C · 1310 §2.2"))

# ---------- left: one training example ----------
lx, ly, lw, lh = 60, 172, 700, 470
P.append(rect(lx, ly, lw, lh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 22, ly + 34, "一个样本：输入词 France，真实上下文词 Paris，k = 5", 17, weight=800))
P.append(text(lx + 22, ly + 60, "每一行都是一次独立的 sigmoid 打分：只更新这 6 个输出向量 v′ 和 1 个输入向量 v", 13.5, fill=MUTED))
ix, iy = lx + 40, ly + 239
P.append(rect(ix, iy - 26, 140, 52, BLUE_LL, BLUE, 1.8, 8))
P.append(ctext(ix + 70, iy - 7, "France", 18, fill=BLUE, weight=800, family=MONO))
P.append(ctext(ix + 70, iy + 12, "v_{wI}", 12.5, fill=BLUE, family=MONO))
rows = [("Paris", True), ("the", False), ("of", False), ("ran", False), ("blue", False), ("piano", False)]
for i, (w, pos_) in enumerate(rows):
    y = ly + 104 + i * 54
    col = ORANGE if pos_ else MUTED
    fl = ORANGE_LL if pos_ else PANEL2
    P.append(path(f"M{ix + 142},{iy} C{ix + 200},{iy} {ix + 220},{y} {ix + 270},{y}", col if pos_ else FAINT, 1.6 if not pos_ else 2.2, arrow=True))
    P.append(rect(ix + 274, y - 21, 120, 42, fl, col, 1.6 if pos_ else 1.1, 8))
    P.append(ctext(ix + 334, y, w, 16, fill=col if pos_ else INK, weight=700, family=MONO))
    tag_ = "正例：σ(v′·v) → 1" if pos_ else "负例：σ(−v′·v) → 1"
    P.append(text(ix + 412, y + 6, tag_, 15, fill=ORANGE if pos_ else INK, weight=700 if pos_ else 400, family=FONT))
P.append(text(ix + 274, ly + 104 + 6 * 54 - 8, "负例从 P_{n}(w) 里随机抽，k = 5", 13.5, fill=MUTED))
P.append(text(lx + 22, ly + lh - 18, "对比：完整 softmax 每个样本要碰全部 W 个输出向量（W 常为 10⁵–10⁷）", 14, fill=INK, weight=600))

# ---------- right top: formula ----------
rx = lx + lw + 20
rw = W - 60 - rx
P.append(rect(rx, ly, rw, 200, ORANGE_LL, ORANGE, 1.4, 12))
P.append(text(rx + 22, ly + 34, "式 4：用它替换 Skip-gram 目标里的每一项 log p(w_{O} | w_{I})", 16, weight=800, fill=ORANGE))
P.append(text(rx + 22, ly + 88, "log σ(v′_{wO}^{⊤} v_{wI})  +  Σ_{i=1}^{k} E_{wi ∼ Pn(w)} [ log σ(−v′_{wi}^{⊤} v_{wI}) ]", 20, family=MATH))
P.append(text(rx + 22, ly + 128, ["· 第一项把真词的分数推高，第二项把 k 个噪声词的分数压低",
                                  "· k 的经验值：小数据 5–20，大数据 2–5 就够"], 14.5, lh=1.6))

# ---------- right middle: noise distribution ----------
ny = ly + 220
P.append(rect(rx, ny, rw, 250, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 22, ny + 34, "噪声分布：一元词频取 3/4 次方再归一化", 16, weight=800))
P.append(text(rx + 22, ny + 58, "论文：U(w)^{3/4}/Z 在所有任务上都明显好于原始一元分布和均匀分布。下图词频为示意（自己算）", 13, fill=MUTED))
words = [("the", 0.60), ("cat", 0.20), ("sat", 0.12), ("zebra", 0.06), ("aardvark", 0.02)]
z = sum(f ** 0.75 for _, f in words)
gx0, gy0, gh = rx + 60, ny + 222, 130
gw = (rw - 140) / len(words)
for i, (w, f) in enumerate(words):
    x = gx0 + i * gw
    q = f ** 0.75 / z
    P.append(rect(x + 8, gy0 - gh * f, 34, gh * f, FAINT, "none", 0, 3))
    P.append(rect(x + 46, gy0 - gh * q, 34, gh * q, ORANGE, "none", 0, 3))
    P.append(ctext(x + 25, gy0 - gh * f - 10, f"{f:.2f}", 11.5, fill=MUTED))
    P.append(ctext(x + 63, gy0 - gh * q - 10, f"{q:.2f}", 11.5, fill=ORANGE, weight=700))
    P.append(ctext(x + 44, gy0 + 14, w, 13, family=MONO))
P.append(line(gx0, gy0, gx0 + gw * len(words), gy0, INK, 1.2))
P.append(rect(rx + rw - 200, ny + 84, 14, 14, FAINT, "none", 0, 2))
P.append(text(rx + rw - 180, ny + 96, "一元分布 U(w)", 13))
P.append(rect(rx + rw - 200, ny + 108, 14, 14, ORANGE, "none", 0, 2))
P.append(text(rx + rw - 180, ny + 120, "U(w)^{3/4}/Z", 13, fill=ORANGE, weight=700))
P.append(text(rx + rw - 200, ny + 146, ["高频词被压一点，", "低频词被抬一点"], 12.5, fill=MUTED))

# ---------- bottom: compare ----------
by = 672
P.append(text(60, by, "三种输出层的区别（1310 §2）与表 1 的结果（Skip-gram 300 维，不降采样，10 亿词新闻数据）", 16, weight=700))
cols = [("层次 softmax（HS）", "要一棵 Huffman 树", "≈ log₂W 次点积 / 样本", "47%　41 分钟", INK, PANEL),
        ("NCE（Gutmann 2012）", "要噪声样本 + 噪声的概率值", "k + 1 次；近似最大化 softmax 对数概率", "NCE-5：53%　38 分钟", INK, PANEL),
        ("负采样 NEG（本文）", "只要噪声样本，不要概率值", "k + 1 次；只管学好向量，不再近似概率", "NEG-5：59%　38 分钟　NEG-15：61%　97 分钟", ORANGE, ORANGE_LL)]
cw = (W - 120 - 2 * 18) / 3
for i, (n, need, cost, res, col, fl) in enumerate(cols):
    x = 60 + i * (cw + 18)
    P.append(rect(x, by + 14, cw, 166, fl, col if col == ORANGE else LINE, 1.5 if col == ORANGE else 1.2, 10))
    P.append(text(x + 20, by + 50, n, 17, weight=800, fill=col))
    P.append(text(x + 20, by + 84, "需要：" + need, 14.5))
    P.append(text(x + 20, by + 114, "代价：" + cost, 14.5))
    P.append(text(x + 20, by + 152, res, 16, weight=700, fill=col))

P.append(footer(4))
render("04-negative-sampling", "".join(P))
