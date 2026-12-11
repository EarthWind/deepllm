"""05 · 解码一步：s_{i-1}, y_{i-1}, c_i → GRU → s_i；deep output + maxout → softmax（附录 A.1.1 / A.2.2）"""
from lib import *

P = []
P.append(header("解码一步：同一组输入，喂给状态更新和输出层",
                "黑 = 解码器状态；橙 = 上下文 c_{i}（来自第 4 张的对齐模型）；蓝 = 词嵌入。式子照附录 A.2.2，省略偏置",
                5, "解码器 · §3.1 / 附录 A.1.1 / A.2.2"))

ty = 172
lx, lw = 60, 1000
P.append(rect(lx, ty, lw, 660, "#FFFFFF", LINE, 1.2, 12))


def ibox(y, lab, sub, kind):
    f, s, c = {"ink": ("#FFFFFF", INK, INK), "blue": (BLUE_L, BLUE, BLUE), "orange": (ORANGE, ORANGE, "#FFFFFF")}[kind]
    return (rect(lx + 24, y, 140, 62, f, s, 1.6, 10) + ctext(lx + 94, y + 22, lab, 18, fill=c, weight=800, family=MATH)
            + ctext(lx + 94, y + 46, sub, 12, fill=MUTED if kind != "orange" else "#FFFFFF"))


P.append(text(lx + 24, ty + 36, "三个输入", 15, weight=800))
iy = [ty + 120, ty + 300, ty + 480]
P.append(ibox(iy[0], "s_{i−1}", "上一步状态，n = 1000", "ink"))
P.append(ibox(iy[1], "E y_{i−1}", "上一个词，m = 620", "blue"))
P.append(ibox(iy[2], "c_{i}", "上下文，2n = 2000", "orange"))
P.append(text(lx + 94, iy[1] + 88, ["E ∈ R^{m×Ky}", "目标语言词嵌入"], 12, fill=MUTED, anchor="middle"))
P.append(text(lx + 94, iy[2] + 88, ["c_{i} 本身由 s_{i−1}", "和全部 h_{j} 算出"], 12, fill=ORANGE, anchor="middle"))

# bus
bx = lx + 196
for y, col in zip(iy, (INK, BLUE, ORANGE)):
    P.append(line(lx + 166, y + 31, bx, y + 31, col, 2))
P.append(line(bx, iy[0] + 31, bx, iy[2] + 31, INK, 2))
gy0, gy1 = ty + 70, ty + 320
oy0, oy1 = ty + 350, ty + 640
P.append(arrow(bx, (gy0 + gy1) / 2, lx + 228, (gy0 + gy1) / 2, INK, 2))
P.append(line(bx, (gy0 + gy1) / 2, bx, iy[0] + 31, INK, 2))
P.append(arrow(bx, (oy0 + oy1) / 2, lx + 228, (oy0 + oy1) / 2, INK, 2))
P.append(line(bx, iy[2] + 31, bx, (oy0 + oy1) / 2, INK, 2))

# ---------- GRU block ----------
gx, gw = lx + 230, 560
P.append(rect(gx, gy0, gw, gy1 - gy0, PANEL, INK, 1.4, 12))
P.append(text(gx + 20, gy0 + 30, "① 状态更新 s_{i} = f(s_{i−1}, y_{i−1}, c_{i})：门控隐藏单元（GRU 式）", 15, weight=800))
rows = [("z_{i} = σ(W_{z} E y_{i−1} + U_{z} s_{i−1} + C_{z} c_{i})", "更新门"),
        ("r_{i} = σ(W_{r} E y_{i−1} + U_{r} s_{i−1} + C_{r} c_{i})", "重置门"),
        ("s̃_{i} = tanh(W E y_{i−1} + U [r_{i} ∘ s_{i−1}] + C c_{i})", "候选状态"),
        ("s_{i} = (1 − z_{i}) ∘ s_{i−1} + z_{i} ∘ s̃_{i}", "新状态")]
for k, (f_, lab) in enumerate(rows):
    yy = gy0 + 72 + k * 40
    P.append(text(gx + 24, yy, f_, 15.5, family=MATH, fill=INK if k < 3 else INK, weight=700 if k == 3 else 400))
    P.append(text(gx + gw - 20, yy, lab, 13, fill=MUTED, anchor="end"))
P.append(text(gx + 24, gy1 - 18, "W, W_{z}, W_{r} ∈ R^{n×m}；U, U_{z}, U_{r} ∈ R^{n×n}；C, C_{z}, C_{r} ∈ R^{n×2n}", 13, fill=MUTED, family=MATH))

# s_i out
sxx = gx + gw + 40
P.append(arrow(gx + gw, (gy0 + gy1) / 2, sxx, (gy0 + gy1) / 2, INK, 2))
P.append(rect(sxx, (gy0 + gy1) / 2 - 30, 110, 60, "#FFFFFF", INK, 1.8, 10))
P.append(ctext(sxx + 55, (gy0 + gy1) / 2 - 8, "s_{i}", 19, weight=800, family=MATH))
P.append(ctext(sxx + 55, (gy0 + gy1) / 2 + 16, "n = 1000", 12, fill=MUTED))
P.append(text(sxx + 55, (gy0 + gy1) / 2 + 52, ["下一步用它", "给 h_{j} 打分"], 12.5, fill=MUTED, anchor="middle"))

# ---------- deep output block ----------
ox, ow = lx + 230, 740
P.append(rect(ox, oy0, ow, oy1 - oy0, PANEL, INK, 1.4, 12))
P.append(text(ox + 20, oy0 + 30, "② 输出 p(y_{i} | …)：deep output，单个 maxout 隐藏层", 15, weight=800))
P.append(text(ox + 24, oy0 + 64, "t̃_{i} = U_{o} s_{i−1} + V_{o} E y_{i−1} + C_{o} c_{i}", 15.5, family=MATH))
P.append(text(ox + 24, oy0 + 94, "t_{i} = [ max(t̃_{i,2j−1}, t̃_{i,2j}) ]_{j=1…l}", 15.5, family=MATH))
P.append(text(ox + 24, oy0 + 124, "p(y_{i} | s_{i}, y_{i−1}, c_{i}) ∝ exp(y_{i}^{T} W_{o} t_{i})", 15.5, family=MATH))

# pipeline: t̃ (2l) -> maxout -> t (l) -> W_o -> softmax
py = oy0 + 160
cell = 18
# t tilde: 10 cells shown
P.append(text(ox + 24, py + 12, "t̃_{i}", 15, family=MATH, weight=700))
tx0 = ox + 70
vals = [0.3, 0.8, 0.6, 0.2, 0.9, 0.4, 0.1, 0.5, 0.7, 0.3]
for k, v in enumerate(vals):
    P.append(rect(tx0 + k * cell, py, cell - 2, 22, mix("#FFFFFF", INK, 0.15 + 0.6 * v), "none", 0, 2))
P.append(text(tx0, py + 44, "2l = 1000 维", 12.5, fill=MUTED))
P.append(arrow(tx0 + 10 * cell + 8, py + 11, tx0 + 10 * cell + 70, py + 11, INK, 1.6))
P.append(ctext(tx0 + 10 * cell + 39, py - 10, "两两取 max", 12, fill=MUTED))
mx0 = tx0 + 10 * cell + 80
for k in range(5):
    v = max(vals[2 * k], vals[2 * k + 1])
    P.append(rect(mx0 + k * cell, py, cell - 2, 22, mix("#FFFFFF", INK, 0.15 + 0.6 * v), "none", 0, 2))
P.append(text(mx0, py + 44, "t_{i}：l = 500 维", 12.5, fill=MUTED))
P.append(arrow(mx0 + 5 * cell + 8, py + 11, mx0 + 5 * cell + 70, py + 11, INK, 1.6))
P.append(ctext(mx0 + 5 * cell + 39, py - 10, "W_{o} t_{i}", 12.5, fill=MUTED, family=MATH))
smx = mx0 + 5 * cell + 80
P.append(rect(smx, py - 8, 150, 40, "#FFFFFF", INK, 1.4, 8))
P.append(ctext(smx + 75, py + 12, "softmax", 15, weight=700))
P.append(text(smx, py + 52, ["K_{y} = 30,000 个词", "（shortlist 之外是 [UNK]）"], 12.5, fill=MUTED))
P.append(arrow(smx + 152, py + 12, smx + 196, py + 12, INK, 1.6))
P.append(ctext(smx + 218, py + 12, "y_{i}", 19, weight=800, family=MATH))
P.append(text(ox + 24, oy1 - 18, "U_{o} ∈ R^{2l×n}；V_{o} ∈ R^{2l×m}；C_{o} ∈ R^{2l×2n}；W_{o} ∈ R^{Ky×l}；l = 500", 13, fill=MUTED, family=MATH))

# ================= right column =================
rx, rw = 1080, 460
y = ty
P.append(rect(rx, y, rw, 214, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 20, y + 32, "一步之内的顺序", 15.5, weight=800))
steps = [("用 s_{i−1} 和所有 h_{j} 算 e_{ij} → α_{ij}", ORANGE),
         ("c_{i} = Σ_{j} α_{ij} h_{j}", ORANGE),
         ("s_{i} = f(s_{i−1}, y_{i−1}, c_{i})", INK),
         ("p(y_{i}) 由 s_{i−1}、y_{i−1}、c_{i} 给出", INK)]
for k, (t_, col) in enumerate(steps):
    yy = y + 70 + k * 36
    P.append(step_badge(rx + 34, yy - 5, k + 1, col, 11))
    P.append(text(rx + 56, yy, t_, 14, fill=INK))

y = ty + 230
P.append(rect(rx, y, rw, 128, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 20, y + 32, "初始状态（附录 A.2.2）", 15.5, weight=800))
P.append(text(rx + 20, y + 66, "s_{0} = tanh(W_{s} ←h_{1})，W_{s} ∈ R^{n×n}", 15.5, family=MATH, fill=INK))
P.append(text(rx + 20, y + 98, "←h_{1} 是后向 RNN 读完整句后的最后一个状态", 13, fill=MUTED))

y = ty + 374
P.append(rect(rx, y, rw, 128, ORANGE_LL, ORANGE, 1.3, 12))
P.append(text(rx + 20, y + 32, "退化成 RNNencdec（附录 A.2.2）", 15.5, weight=800, fill=ORANGE))
P.append(text(rx + 20, y + 64, ["如果把 c_{i} 固定为 →h_{Tx}（前向 RNN 的最后状态），",
                                "每一步的上下文都一样，就回到 RNN Encoder–Decoder"], 13.5, lh=1.6))

y = ty + 518
P.append(rect(rx, y, rw, 142, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 20, y + 32, "两点说明", 15.5, weight=800))
P.append(text(rx + 20, y + 62, ["· 正文式 4 写 g(y_{i−1}, s_{i}, c_{i})，附录 A.2.2 的 t̃_{i}",
                                "　用的是 s_{i−1}；本图照附录画",
                                "· 训练好后用 beam search 找近似概率最大的译文（§4.2）"], 13.5, lh=1.6))

P.append(footer(5))
render("05-decoder-step", "".join(P))
