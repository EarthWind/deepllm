"""04 · 多 token 预测 MTP（§2.2 式 21–25，图 3，§4.2，表 4，§5.4.3）"""
from lib import *

P = []
P.append(header("多 token 预测（MTP）：多接一个串行模块，每个位置再学第 2 个 token",
                "蓝 = 主模型与 MTP 模块；虚线 = 与主模型共享的参数；橙 = 推理端的投机解码加速。按论文图 3 重画，取 V3 实际使用的 D = 1",
                4, "核心机制 B · §2.2 · §4.5.1 · §5.4.3 · 图 3"))

# ================= left: diagram =================
lx, ly, lw, lh = 60, 172, 850, 478
P.append(rect(lx, ly, lw, lh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 20, ly + 32, "① 结构（D = 1）：主模型的输出表示 + 下一个 token 的 embedding → 再预测一步", 16, weight=700))

mx0, mw0 = lx + 40, 320          # main column
tx0, tw0 = lx + 430, 360         # MTP column
y_lab = ly + 66
P.append(text(mx0, y_lab, "主模型（预测下一个 token）", 14.5, weight=800))
P.append(text(tx0, y_lab, "MTP 模块 1（预测再下一个 token）", 14.5, weight=800, fill=BLUE))

def toks(x0, w, y, names, color, fill):
    tw, g = 64, 10
    tot = 4 * tw + 3 * g
    x = x0 + (w - tot) / 2
    out = []
    for n in names:
        out.append(rect(x, y, tw, 32, fill, color, 1.3, 6))
        out.append(ctext(x + tw / 2, y + 16, n, 15, weight=700, fill=color, family=MATH))
        x += tw + g
    return "".join(out)

y_tgt = ly + 82
P.append(toks(mx0, mw0, y_tgt, ["t_{2}", "t_{3}", "t_{4}", "t_{5}"], INK, PANEL))
P.append(toks(tx0, tw0, y_tgt, ["t_{3}", "t_{4}", "t_{5}", "t_{6}"], BLUE, BLUE_LL))
P.append(text(mx0 + mw0 + 8, y_tgt + 22, "L_{Main}", 13, fill=MUTED, family=MATH))
P.append(text(tx0 + tw0 + 8, y_tgt + 22, "L^{1}_{MTP}", 13, fill=BLUE, family=MATH))

y_head = ly + 140
P.append(box(mx0, y_head, mw0, 34, "Output Head", 14.5))
P.append(box(tx0, y_head, tw0, 34, "Output Head（共享）", 14.5, stroke=BLUE, color=BLUE, dash="5 4"))
P.append(line(mx0 + mw0, y_head + 17, tx0, y_head + 17, BLUE, 1.3, dash="5 4"))
P.append(text((mx0 + mw0 + tx0) / 2, y_head + 11, "共享", 12, fill=BLUE, anchor="middle"))
for x, w in ((mx0, mw0), (tx0, tw0)):
    P.append(arrow(x + w / 2, y_head, x + w / 2, y_tgt + 34, INK, 1.4))

y_trm = ly + 200
P.append(box(mx0, y_trm, mw0, 150, ["Transformer Block × L", "（61 层主干）"], 15, fill=PANEL))
P.append(arrow(mx0 + mw0 / 2, y_trm, mx0 + mw0 / 2, y_head + 36, INK, 1.4))
# MTP stack
P.append(box(tx0, y_trm, tw0, 34, "Transformer Block TRM_{1}", 14.5, fill=BLUE_LL, stroke=BLUE, color=BLUE))
P.append(arrow(tx0 + tw0 / 2, y_trm, tx0 + tw0 / 2, y_head + 36, BLUE, 1.4))
y_proj = y_trm + 58
P.append(box(tx0, y_proj, tw0, 34, "拼接 → 线性投影 M_{1} ∈ R^{d×2d}", 14.5, fill=BLUE_LL, stroke=BLUE, color=BLUE))
P.append(arrow(tx0 + tw0 / 2, y_proj, tx0 + tw0 / 2, y_trm + 36, BLUE, 1.4))
y_norm = y_proj + 58
nw = (tw0 - 16) / 2
P.append(box(tx0, y_norm, nw, 34, "RMSNorm(h^{0}_{i})", 13.5, fill="#FFFFFF", stroke=BLUE, color=INK))
P.append(box(tx0 + nw + 16, y_norm, nw, 34, "RMSNorm(Emb(t_{i+1}))", 13.5, fill="#FFFFFF", stroke=BLUE, color=INK))
P.append(arrow(tx0 + nw / 2, y_norm, tx0 + nw / 2, y_proj + 36, BLUE, 1.4))
P.append(arrow(tx0 + nw * 1.5 + 16, y_norm, tx0 + nw * 1.5 + 16, y_proj + 36, BLUE, 1.4))
# main hidden -> MTP
P.append(poly_arrow([(mx0 + mw0, y_trm + 24), (mx0 + mw0 + 44, y_trm + 24), (mx0 + mw0 + 44, y_norm + 17),
                     (tx0 - 2, y_norm + 17)], INK, 1.5))
P.append(text(mx0 + mw0 - 12, y_trm + 22, "h^{0}_{i} →", 13, fill=MUTED, anchor="end", family=MATH))
P.append(text(mx0 + mw0 / 2, y_trm + 128, "最后一层表示 h^{0}_{i} 同时送给 MTP 模块", 12, fill=MUTED, anchor="middle"))

y_emb = ly + 372
P.append(box(mx0, y_emb, mw0, 34, "Embedding Layer", 14.5))
P.append(box(tx0, y_emb, tw0, 34, "Embedding Layer（共享）", 14.5, stroke=BLUE, color=BLUE, dash="5 4"))
P.append(line(mx0 + mw0, y_emb + 17, tx0, y_emb + 17, BLUE, 1.3, dash="5 4"))
P.append(text((mx0 + mw0 + tx0) / 2, y_emb + 11, "共享", 12, fill=BLUE, anchor="middle"))
P.append(arrow(mx0 + mw0 / 2, y_emb, mx0 + mw0 / 2, y_trm + 152, INK, 1.4))
P.append(arrow(tx0 + nw * 1.5 + 16, y_emb, tx0 + nw * 1.5 + 16, y_norm + 36, BLUE, 1.4))

y_in = ly + 428
P.append(toks(mx0, mw0, y_in, ["t_{1}", "t_{2}", "t_{3}", "t_{4}"], INK, "#FFFFFF"))
P.append(toks(tx0, tw0, y_in, ["t_{2}", "t_{3}", "t_{4}", "t_{5}"], INK, "#FFFFFF"))
for x, w in ((mx0, mw0), (tx0, tw0)):
    P.append(arrow(x + w / 2, y_in, x + w / 2, y_emb + 36, INK, 1.4))

# ================= left bottom: two cards =================
cy = 666
cw2 = (lw - 20) / 2
P.append(rect(lx, cy, cw2, 186, ORANGE_LL, ORANGE, 1.4, 12))
P.append(text(lx + 20, cy + 32, "② 推理时怎么用（§2.2、§5.4.3）", 15.5, weight=800, fill=ORANGE))
P.append(text(lx + 20, cy + 64, ["**直接丢掉** MTP 模块：主模型照常独立工作；",
                                 "或拿来做**投机解码**：第 2 个 token 的接受率",
                                 "在 **85%–90%**（不同生成主题），",
                                 "解码速度达到 **1.8 倍** TPS。"], 14, lh=1.65))
x2 = lx + cw2 + 20
P.append(rect(x2, cy, cw2, 186, PANEL2, LINE, 1.2, 12))
P.append(text(x2 + 20, cy + 32, "③ 和并行多头 MTP 的区别", 15.5, weight=800, fill=MUTED))
P.append(text(x2 + 20, cy + 64, ["Gloeckle 等（2024）：D 个独立输出头并行预测；",
                                 "V3：模块**串行**，第 k 个模块接第 k−1 层的表示，",
                                 "每个预测深度都保留**完整因果链**。",
                                 "思路近似 EAGLE，但目的是改善训练而非加速。"], 14, lh=1.65))

# ================= right: formulas, lambda, Table 4 =================
rx, rw = 930, W - 60 - 930
P.append(rect(rx, 172, rw, 680, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 20, 204, "④ 公式（第 k 个深度，V3 中 k = 1）", 16, weight=700))
fs = [("h'^{k}_{i} = M_{k} [ RMSNorm(h^{k−1}_{i}) ; RMSNorm(Emb(t_{i+k})) ]", "式 21"),
      ("h^{k}_{1:T−k} = TRM_{k}( h'^{k}_{1:T−k} )", "式 22"),
      ("P^{k}_{i+k+1} = OutHead( h^{k}_{i} )", "式 23"),
      ("L_{MTP} = (λ / D) Σ_{k=1..D} L^{k}_{MTP}", "式 25")]
for j, (f, n) in enumerate(fs):
    y = 240 + j * 34
    P.append(text(rx + 24, y, f, 15, family=MATH, weight=700 if j == 3 else 400))
    P.append(text(rx + rw - 20, y, n, 12, fill=MUTED, anchor="end"))
P.append(text(rx + 24, 378, "总损失 = L_{Main} + L_{MTP}；每个深度都是交叉熵（式 24）", 13, fill=MUTED))

ly2 = 410
P.append(text(rx + 20, ly2, "λ 的设置（§4.2）", 14.5, weight=700))
bw_ = rw - 40
w1 = bw_ * 10 / 14.8
P.append(rect(rx + 20, ly2 + 14, w1, 32, BLUE, BLUE, 1, 6))
P.append(ctext(rx + 20 + w1 / 2, ly2 + 30, "λ = 0.3：前 10T token", 13.5, weight=700, fill="#FFFFFF"))
P.append(rect(rx + 22 + w1, ly2 + 14, bw_ - w1 - 2, 32, BLUE_L, BLUE, 1, 6))
P.append(ctext(rx + 22 + w1 + (bw_ - w1) / 2, ly2 + 30, "0.1：后 4.8T", 13, weight=700, fill=BLUE))

ty = 494
P.append(text(rx + 20, ty, "表 4：加 MTP 前后（推理时丢掉 MTP，推理成本相同）", 14.5, weight=700))
P.append(text(rx + 20, ty + 22, "小：15.7B 总 / 2.4B 激活，1.33T token；大：228.7B / 20.9B，540B token", 12, fill=MUTED))
txs = [rx + 20, rx + 200, rx + 282, rx + 380, rx + 462]
hy = ty + 52
for x, h in zip(txs, ["基准", "小·基线", "小·MTP", "大·基线", "大·MTP"]):
    P.append(text(x, hy, h, 12.5, weight=700, fill=BLUE if "MTP" in h else MUTED))
rows = [("Pile-test BPB ↓", "0.729", "0.729", "0.658", "0.657"), ("BBH", "39.0", "41.4", "70.0", "70.7"),
        ("MMLU", "50.0", "53.3", "67.5", "66.6"), ("HumanEval", "20.7", "26.8", "44.5", "53.7"),
        ("MBPP", "35.8", "36.8", "61.6", "62.2"), ("GSM8K", "25.4", "31.4", "72.3", "74.0"),
        ("MATH", "10.7", "12.6", "38.6", "39.8")]
for j, r in enumerate(rows):
    y = hy + 28 + j * 26
    if j % 2 == 0:
        P.append(rect(rx + 12, y - 18, rw - 24, 26, PANEL, PANEL, 0, 4))
    P.append(text(txs[0], y, r[0], 13))
    for k in (1, 3):
        a, b = float(r[k]), float(r[k + 1])
        better = (b < a) if j == 0 else (b > a)
        P.append(text(txs[k], y, r[k], 13, family=MONO, fill=MUTED))
        P.append(text(txs[k + 1], y, r[k + 1], 13, family=MONO, weight=700 if better else 400, fill=BLUE if better else INK))
P.append(text(rx + 20, hy + 28 + 7 * 26, ["多数指标提升，代码、数学最明显（大模型 HumanEval +9.2，自己算）；", "也有持平或略降（小模型 BPB 持平、大模型 MMLU 略降）"], 12, fill=MUTED, lh=1.5))

P.append(footer(4))
render("04-multi-token-prediction", "".join(P))
