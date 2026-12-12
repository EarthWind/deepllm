"""04 · 对齐模型：e_ij = v_a^T tanh(W_a s_{i-1} + U_a h_j)，α = softmax，c_i = Σ α_ij h_j（§3.1，附录 A.1.2 / A.2.2）"""
from lib import *

P = []
P.append(header("对齐模型：给每个 h_{j} 打分，softmax，再加权求和",
                "橙 = 对齐 / 注意力；蓝 = 编码器的 annotation；黑 = 解码器状态。一个单隐藏层的前馈网络，和整个翻译模型一起训练",
                4, "对齐 · §3.1 / 附录 A.1.2 / A.2.2"))

ty = 172
lx, lw = 60, 940
P.append(rect(lx, ty, lw, 660, "#FFFFFF", LINE, 1.2, 12))

# ---------- ① score one pair ----------
P.append(step_badge(lx + 34, ty + 32, 1, ORANGE))
P.append(text(lx + 56, ty + 38, "打分：对每个源位置 j 算一个标量 e_{ij}", 17, weight=800))
P.append(text(lx + 56, ty + 62, "式中是 s_{i−1}：生成 y_{i} 之前的解码器状态（§3.1）", 13.5, fill=MUTED))


def vbox(x, y, w, h, lab, sub, kind):
    f, s, c = {"ink": ("#FFFFFF", INK, INK), "blue": (BLUE_L, BLUE, BLUE), "orange": (ORANGE_L, ORANGE, ORANGE),
               "solid": (ORANGE, ORANGE, "#FFFFFF")}[kind]
    out = rect(x, y, w, h, f, s, 1.6, 9) + ctext(x + w / 2, y + h / 2 - (8 if sub else 0), lab, 16, fill=c, weight=700, family=MATH)
    if sub:
        out += ctext(x + w / 2, y + h / 2 + 13, sub, 12, fill=MUTED if kind != "solid" else "#FFFFFF")
    return out


r1, r2 = ty + 100, ty + 196
P.append(vbox(lx + 30, r1, 110, 54, "s_{i−1}", "n = 1000", "ink"))
P.append(vbox(lx + 30, r2, 110, 54, "h_{j}", "2n = 2000", "blue"))
P.append(arrow(lx + 142, r1 + 27, lx + 196, r1 + 27, INK, 1.6))
P.append(arrow(lx + 142, r2 + 27, lx + 196, r2 + 27, BLUE, 1.6))
P.append(vbox(lx + 198, r1, 150, 54, "W_{a} s_{i−1}", "n′ = 1000", "ink"))
P.append(vbox(lx + 198, r2, 150, 54, "U_{a} h_{j}", "n′ = 1000", "blue"))
P.append(rect(lx + 186, r2 - 12, 196, 112, "none", BLUE, 1.2, 12, dash="5 4"))
P.append(text(lx + 198, r2 + 84, "与 i 无关：整句算一次缓存", 12.5, fill=BLUE, weight=700))
pxx, pyy = lx + 410, (r1 + r2) / 2 + 27
P.append(plus_node(pxx, pyy, 15, ORANGE))
P.append(poly_arrow([(lx + 350, r1 + 27), (pxx, r1 + 27), (pxx, pyy - 17)], INK, 1.6))
P.append(poly_arrow([(lx + 350, r2 + 27), (pxx, r2 + 27), (pxx, pyy + 17)], BLUE, 1.6))
P.append(arrow(pxx + 17, pyy, pxx + 50, pyy, ORANGE, 1.6))
P.append(vbox(pxx + 52, pyy - 27, 86, 54, "tanh", "n′ 维", "orange"))
P.append(arrow(pxx + 140, pyy, pxx + 178, pyy, ORANGE, 1.6))
P.append(vbox(pxx + 180, pyy - 27, 110, 54, "v_{a}^{T} ( · )", "点积 → 标量", "orange"))
P.append(arrow(pxx + 292, pyy, pxx + 330, pyy, ORANGE, 1.6))
P.append(vbox(pxx + 332, pyy - 27, 88, 54, "e_{ij}", "能量 / 分数", "solid"))
P.append(rect(lx + 470, ty + 92, 450, 32, ORANGE_LL, ORANGE, 1, 8))
P.append(ctext(lx + 695, ty + 108, "e_{ij} = a(s_{i−1}, h_{j}) = v_{a}^{T} tanh(W_{a} s_{i−1} + U_{a} h_{j})", 15, fill=ORANGE,
               weight=700, family=MATH))

# ---------- ② softmax ----------
y2 = ty + 340
P.append(line(lx + 24, y2 - 18, lx + lw - 24, y2 - 18, LINE, 1))
P.append(step_badge(lx + 34, y2 + 14, 2, ORANGE))
P.append(text(lx + 56, y2 + 20, "对 j = 1 … T_{x} 做 softmax：α_{ij} = exp(e_{ij}) / Σ_{k} exp(e_{ik})（式 6）", 17, weight=800))

toks = ["The", "agreement", "on", "the", "European", "Economic", "Area"]
es = [-1.2, -0.6, -1.4, -0.3, 0.4, 1.1, 2.9]
import math as _m
Z = sum(_m.exp(e) for e in es)
al = [_m.exp(e) / Z for e in es]
bx0, bw_, bg = lx + 60, 44, 12
base_e = y2 + 150
P.append(text(lx + 30, y2 + 56, "e_{ij}（示意）", 13, fill=MUTED, weight=700))
P.append(line(bx0 - 8, base_e, bx0 + 7 * (bw_ + bg), base_e, INK, 1))
for k, e in enumerate(es):
    x = bx0 + k * (bw_ + bg)
    h = e * 22
    y0 = base_e - h if h > 0 else base_e
    P.append(rect(x, y0, bw_, abs(h), mix(ORANGE, "#FFFFFF", 0.45), "none", 0, 2))
    P.append(ctext(x + bw_ / 2, base_e + (-h - 10 if h > 0 else -h + 12), f"{e:+.1f}", 11.5, fill=MUTED))
    P.append(ctext(x + bw_ / 2, y2 + 222, toks[k], 11.5, fill=INK))
P.append(arrow(bx0 + 7 * (bw_ + bg) + 4, base_e - 20, bx0 + 7 * (bw_ + bg) + 56, base_e - 20, ORANGE, 2))
P.append(ctext(bx0 + 7 * (bw_ + bg) + 30, base_e - 38, "softmax", 13, fill=ORANGE, weight=700))

ax0 = bx0 + 7 * (bw_ + bg) + 70
base_a = y2 + 210
P.append(text(ax0, y2 + 56, "α_{ij}（自己算：对左边示意分数做 softmax）：都 > 0，和为 1", 13, fill=MUTED, weight=700))
P.append(line(ax0 - 8, base_a, ax0 + 7 * (bw_ + bg), base_a, INK, 1))
for k, a in enumerate(al):
    x = ax0 + k * (bw_ + bg)
    h = a * 160
    P.append(rect(x, base_a - h, bw_, h, ORANGE, "none", 0, 2))
    P.append(ctext(x + bw_ / 2, base_a - h - 10, f"{a:.2f}", 11.5, fill=ORANGE, weight=700))
    P.append(ctext(x + bw_ / 2, y2 + 222, toks[k], 11.5, fill=INK))

# ---------- ③ weighted sum ----------
y3 = ty + 600
P.append(step_badge(lx + 34, y3 + 4, 3, ORANGE))
P.append(segs(lx + 56, y3 + 10, [("加权求和：", INK, 800), ("c_{i} = Σ_{j} α_{ij} h_{j}", ORANGE, 800),
                                 ("（式 5），2n = 2000 维，可看成对齐分布下 annotation 的期望", INK, 400)], 16))
P.append(text(lx + 56, y3 + 36, "所有运算都可微，对齐不是隐变量，翻译误差的梯度直接传回对齐模型（§3.1）", 13.5, fill=MUTED))

# ================= right column =================
rx, rw = 1020, 520
y = ty
P.append(rect(rx, y, rw, 200, ORANGE_LL, ORANGE, 1.4, 12))
P.append(text(rx + 22, y + 32, "参数与维度（附录 A.2.2 / A.2.3）", 15.5, weight=800, fill=ORANGE))
rows = [("W_{a} ∈ R^{n′×n}", "1000 × 1000 = 100 万"),
        ("U_{a} ∈ R^{n′×2n}", "1000 × 2000 = 200 万"),
        ("v_{a} ∈ R^{n′}", "1000")]
for k, (a, b) in enumerate(rows):
    yy = y + 68 + k * 34
    P.append(text(rx + 22, yy, a, 15, family=MATH, weight=700, fill=ORANGE))
    P.append(text(rx + 220, yy, b, 14))
P.append(text(rx + 22, y + 178, "n = n′ = 1000；合计约 300 万参数（个数为自己算，不含偏置）", 13, fill=MUTED))

y = ty + 216
P.append(rect(rx, y, rw, 214, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 22, y + 32, "计算量：每对句子 T_{x} × T_{y} 次（A.1.2）", 15.5, weight=800))
P.append(text(rx + 22, y + 62, ["· 每个目标词都要给源句每个词打一次分；论文因此",
                                "　只用单隐藏层 MLP 来省算力",
                                "· U_{a} h_{j} 不依赖 i，可以预先算好：整句只需 T_{x} 次，",
                                "　而不是 T_{x} × T_{y} 次（次数为自己算）",
                                "· 句长 40 时约 40 × 40 = 1600 次打分（自己算）；",
                                "　论文说翻译里多数句子只有 15–40 词，问题不大（§6.1）"], 13.5, lh=1.6))

y = ty + 446
P.append(rect(rx, y, rw, 214, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 22, y + 32, "细节", 15.5, weight=800))
P.append(text(rx + 22, y + 62, ["· 用 s_{i−1} 而不是 s_{i}：s_{i} 本身要用 c_{i} 来算（第 5 张）",
                                "· 初始化：W_{a}、U_{a} 元素取自 N(0, 0.001²)，v_{a} 全零（B.1）",
                                "　→ 训练开始时所有 e_{ij} = 0，α 是均匀的 1/T_{x}（自己推）",
                                "· 每个目标词一组 α_{ij}，和为 1；它本身就是可视化的",
                                "　软对齐矩阵（第 6 张）"], 13.5, lh=1.6))

P.append(footer(4))
render("04-alignment-model", "".join(P))
