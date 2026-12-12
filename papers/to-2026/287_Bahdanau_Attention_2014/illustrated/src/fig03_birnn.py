"""03 · 编码器：双向 RNN，前向/后向状态拼接成 annotation h_j = [→h_j; ←h_j]（§3.2，附录 A.2.1）"""
from lib import *

P = []
P.append(header("编码器：双向 RNN 给每个源词写一个 annotation",
                "蓝 = 编码器侧。前向 RNN 从左读到右，后向 RNN 从右读到左，同一位置的两个状态拼起来就是 h_{j}",
                3, "编码器 · §3.2 / 附录 A.2.1"))

ty = 172
# ================= left: diagram =================
lx, lw, lh_ = 60, 900, 660
P.append(rect(lx, ty, lw, lh_, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 24, ty + 36, "以 j = 3 为例：h_{3} 同时看到左边和右边", 18, weight=800))
P.append(text(lx + 24, ty + 62, "例词取自论文图 3(a) 的源句片段；高亮表示“这个状态读过哪些词”", 13.5, fill=MUTED))

words = ["on", "the", "European", "Economic", "Area"]
n = len(words)
cx = [lx + 150 + k * 150 for k in range(n)]
J = 2  # index of j=3
y_word, y_emb, y_bwd, y_fwd, y_ann = ty + 600, ty + 530, ty + 440, ty + 350, ty + 200
bw, bh = 96, 42

# shaded spans
P.append(rect(cx[0] - 62, y_fwd - 30, cx[J] - cx[0] + 124, 60, BLUE_LL, BLUE, 1, 12, dash="5 4"))
P.append(rect(cx[J] - 62, y_bwd - 30, cx[n - 1] - cx[J] + 124, 60, BLUE_LL, BLUE, 1, 12, dash="5 4"))

for k in range(n):
    hi = (k == J)
    # word + embedding
    P.append(ctext(cx[k], y_word, f"x_{{{k + 1}}}", 16, family=MATH, weight=700))
    P.append(ctext(cx[k], y_word + 24, words[k], 14, family=MONO, fill=BLUE if hi else INK, weight=700 if hi else 400))
    P.append(arrow(cx[k], y_word - 16, cx[k], y_emb + 18, INK, 1.2))
    P.append(rect(cx[k] - 40, y_emb - 16, 80, 32, PANEL2, FAINT, 1.2, 6))
    P.append(ctext(cx[k], y_emb, "E x_{" + str(k + 1) + "}", 14, family=MATH, weight=600))
    # to backward and forward
    P.append(arrow(cx[k] - 14, y_emb - 18, cx[k] - 14, y_bwd + bh / 2 + 2, INK, 1.1))
    P.append(path(f"M{cx[k] + 14},{y_emb - 18} L{cx[k] + 14},{y_bwd + bh / 2 + 6} "
                  f"M{cx[k] + 14},{y_bwd - bh / 2 - 6} L{cx[k] + 14},{y_fwd + bh / 2 + 2}", INK, 1.1, arrow=True))
    # backward / forward boxes
    for yy, lab in ((y_bwd, f"←h_{{{k + 1}}}"), (y_fwd, f"→h_{{{k + 1}}}")):
        P.append(rect(cx[k] - bw / 2, yy - bh / 2, bw, bh, BLUE if hi else BLUE_L, BLUE, 1.5, 8))
        P.append(ctext(cx[k], yy, lab, 16, family=MATH, weight=700, fill="#FFFFFF" if hi else BLUE))
    if k < n - 1:
        P.append(arrow(cx[k] + bw / 2 + 2, y_fwd, cx[k + 1] - bw / 2 - 4, y_fwd, BLUE, 1.6))
        P.append(arrow(cx[k + 1] - bw / 2 - 2, y_bwd, cx[k] + bw / 2 + 4, y_bwd, BLUE, 1.6))
    # annotation: stacked two halves
    ah = 34
    P.append(rect(cx[k] - 30, y_ann - ah, 60, ah, BLUE if hi else BLUE_L, BLUE, 1.4, 4))
    P.append(rect(cx[k] - 30, y_ann, 60, ah, mix(BLUE, "#FFFFFF", 0.35) if hi else BLUE_LL, BLUE, 1.4, 4))
    P.append(ctext(cx[k], y_ann - ah / 2, "→", 16, fill="#FFFFFF" if hi else BLUE, weight=700))
    P.append(ctext(cx[k], y_ann + ah / 2, "←", 16, fill="#FFFFFF" if hi else BLUE, weight=700))
    P.append(ctext(cx[k], y_ann - ah - 18, f"h_{{{k + 1}}}", 17, family=MATH, weight=800, fill=BLUE))
    # links fwd/bwd -> annotation
    P.append(path(f"M{cx[k] - 22},{y_fwd - bh / 2 - 2} L{cx[k] - 22},{y_ann + ah + 4}", BLUE, 1.1, arrow=True, opacity=0.8))
    P.append(path(f"M{cx[k] + 40},{y_bwd - bh / 2 - 2} C{cx[k] + 66},{y_bwd - 80} {cx[k] + 60},{y_ann + 40} "
                  f"{cx[k] + 32},{y_ann + ah / 2 + 4}", BLUE, 1.1, arrow=True, opacity=0.6, dash="4 3"))

P.append(text(lx + 24, y_fwd - 6, "前向", 14, fill=BLUE, weight=800))
P.append(text(lx + 24, y_fwd + 16, ["→h_{3} 读过", "x_{1} … x_{3}"], 12.5, fill=BLUE, lh=1.3))
P.append(text(lx + 24, y_bwd - 6, "后向", 14, fill=BLUE, weight=800))
P.append(text(lx + 24, y_bwd + 16, ["←h_{3} 读过", "x_{3} … x_{5}"], 12.5, fill=BLUE, lh=1.3))
P.append(text(lx + 24, y_emb + 5, ["共享", "词嵌入 E"], 13, fill=MUTED, weight=700, lh=1.3))
P.append(text(lx + 24, y_ann - 22, ["annotation", "h_{j} ∈ R^{2n}"], 13.5, fill=BLUE, weight=800, lh=1.35))
P.append(text(lx + 24, y_ann + 26, ["上半 →h_{j}", "下半 ←h_{j}", "各 1000 维"], 12, fill=MUTED, lh=1.35))

# recency / focus strip (schematic)
fy = ty + 104
P.append(text(cx[0] - 50, fy - 8, "示意：h_{3} 的“关注重心”（RNN 更偏向最近的输入，越靠近 x_{3} 越重）", 13, fill=MUTED, weight=700))
foc = [0.15, 0.45, 1.0, 0.45, 0.15]
for k in range(n):
    P.append(rect(cx[k] - 50, fy, 100, 22, mix("#FFFFFF", BLUE, 0.1 + 0.75 * foc[k]), "none", 0, 4))

# ================= right: notes =================
rx, rw = 980, 560
cards = []
y = ty
P.append(rect(rx, y, rw, 236, BLUE_LL, BLUE, 1.4, 12))
P.append(text(rx + 22, y + 32, "前向 RNN（门控隐藏单元，附录 A.2.1）", 15.5, weight=800, fill=BLUE))
P.append(text(rx + 22, y + 66, ["→h_{i} = (1 − →z_{i}) ∘ →h_{i−1} + →z_{i} ∘ →h̃_{i}（i > 0），→h_{0} = 0",
                                "→h̃_{i} = tanh(→W E x_{i} + →U [→r_{i} ∘ →h_{i−1}])",
                                "→z_{i} = σ(→W_{z} E x_{i} + →U_{z} →h_{i−1})",
                                "→r_{i} = σ(→W_{r} E x_{i} + →U_{r} →h_{i−1})"], 14.5, family=MATH, lh=1.75))
P.append(text(rx + 22, y + 212, "后向 RNN 同样计算，只是从 x_{Tx} 读到 x_{1}。z 是更新门，r 是重置门", 13, fill=MUTED))

y = ty + 252
P.append(rect(rx, y, rw, 196, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 22, y + 32, "维度（附录 A.2.1 / A.2.3）", 15.5, weight=800))
rows = [("E ∈ R^{m×Kx}", "m = 620 维词嵌入；前后向共用一张 E"),
        ("→W, →W_{z}, →W_{r} ∈ R^{n×m}", "前后向各一套，不共享"),
        ("→U, →U_{z}, →U_{r} ∈ R^{n×n}", "n = 1000；初始化为随机正交矩阵（B.1）"),
        ("h_{j} = [→h_{j}; ←h_{j}]", "2n = 2000 维（自己算）")]
for k, (a, b) in enumerate(rows):
    yy = y + 66 + k * 34
    P.append(text(rx + 22, yy, a, 14.5, family=MATH, weight=700, fill=BLUE))
    P.append(text(rx + 268, yy, b, 13.5))

y = ty + 464
P.append(rect(rx, y, rw, 196, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 22, y + 32, "为什么要双向", 15.5, weight=800))
P.append(text(rx + 22, y + 62, ["· 单向 RNN 的 →h_{j} 只总结了 x_{j} 之前的词；希望 annotation",
                                "　既总结前面的词，也总结后面的词（§3.2）",
                                "· RNN 倾向于更好地表示最近的输入，所以 h_{j} 会聚焦在",
                                "　x_{j} 附近（§3.2）——这正是对齐需要的“位置感”",
                                "· 解码器的初始状态用后向的第一个状态：s_{0} = tanh(W_{s} ←h_{1})"], 14, lh=1.62))

P.append(footer(3))
render("03-birnn-annotations", "".join(P))
