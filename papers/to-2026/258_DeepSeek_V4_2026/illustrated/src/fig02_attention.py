"""02 · 混合注意力：CSA（§2.3.1，图 3）与 HCA（§2.3.2，图 4）、层排布（§4.2.1）、其他细节（§2.3.3–2.3.4）"""
from lib import *

P = []
P.append(header("混合注意力：CSA 先 4 合 1 再挑 top-k，HCA 128 合 1 后直接 dense",
                "蓝 = V4 的压缩注意力部件；灰 = 原始 token。token 格子数是示意，超参取自 §4.2.1（写作 Pro / Flash）",
                2, "核心机制 A · §2.3 · 图 3 · 图 4"))

# ================= CSA panel =================
cx, cy, cw, ch = 60, 178, 900, 500
P.append(rect(cx, cy, cw, ch, "#FFFFFF", LINE, 1.2, 12))
P.append(text(cx + 22, cy + 34, "① CSA（Compressed Sparse Attention）：压缩 m = 4 + DSA 稀疏选择", 16.5, weight=700, fill=BLUE))

# token strip
tx0, ty0, tw, gap = cx + 36, cy + 150, 26, 4
nb = 5
for b in range(nb):
    for k in range(4):
        x = tx0 + (b * 4 + k) * (tw + gap)
        P.append(rect(x, ty0, tw, 26, PANEL2 if b % 2 == 0 else "#FFFFFF", FAINT, 1, 4))
    P.append(text(tx0 + b * 4 * (tw + gap) + 2 * (tw + gap) - gap / 2, ty0 + 46, f"块 {b}", 11.5, fill=MUTED, anchor="middle"))
P.append(text(tx0, ty0 + 66, "KV token 的隐状态 H（每格 1 个 token）", 12.5, fill=MUTED))
# compressed entries
ey = cy + 60
for b in range(nb):
    xc = tx0 + b * 4 * (tw + gap) + 2 * (tw + gap) - gap / 2
    col = BLUE if b in (2, 3) else BLUE
    P.append(rect(xc - 34, ey, 68, 28, BLUE_L if b not in (2, 3) else BLUE, BLUE, 1.3, 6))
    P.append(ctext(xc, ey + 14, f"C_{{{b}}}^{{Comp}}", 13, fill=BLUE if b not in (2, 3) else "#FFFFFF", weight=700))
# overlap brackets for C2 and C3
def bracket(b0, b1, yb, col, dash=None):
    x0 = tx0 + b0 * 4 * (tw + gap) + 2
    x1 = tx0 + (b1 + 1) * 4 * (tw + gap) - gap - 2
    return path(f"M{x0},{yb + 8} L{x0},{yb} L{x1},{yb} L{x1},{yb + 8}", col, 1.6, dash=dash)
P.append(bracket(1, 2, ty0 - 12, BLUE))
P.append(bracket(2, 3, ty0 - 24, INK, "4 3"))
for b, yb, col in ((2, ty0 - 12, BLUE), (3, ty0 - 24, INK)):
    xc = tx0 + b * 4 * (tw + gap) + 2 * (tw + gap) - gap / 2
    P.append(line(xc, yb, xc, ey + 28, col, 1.3, dash=None if col == BLUE else "4 3"))
P.append(text(tx0 + nb * 4 * (tw + gap) + 10, ey + 18, ["每条压缩条目看 2m = 8 个 token：", "本块（C^{a}）+ 上一块（C^{b}），",
                                                     "2m 个权重一起 softmax 再加权求和", "（另加可学习的位置偏置）。",
                                                     "相邻条目有重叠，但每 m 个 token", "只产出 1 条 → 长度变为 n/m"], 12.5, lh=1.5))

# pipeline row
py = cy + 262
bh = 92
stages = [
    ("Token-level", ["Compressor", "KV 条目 + indexer key", "两套各压一次"], 150, BLUE_LL),
    ("Lightning Indexer", ["I_{t,s} = Σ_{h} w_{t,h}·ReLU(q_{t,h}·K_{s})", "n_{h}^{I} = 64 头 · c^{I} = 128", "QK 用 FP4"], 210, BLUE_LL),
    ("Top-k Selector", ["Pro k = 1024", "Flash k = 512"], 118, BLUE_LL),
    ("拼接滑窗 KV", ["最近 n_{win} = 128 个", "未压缩 token"], 128, BLUE_LL),
    ("Shared-KV MQA", ["条目同时当 K 和 V", "+ 分组输出投影"], 140, BLUE),
]
x = cx + 22
xs = []
for i, (t, sub, w, fl) in enumerate(stages):
    dark = fl == BLUE
    P.append(rect(x, py, w, bh, fl, BLUE, 1.5, 9))
    P.append(text(x + w / 2, py + 24, t, 14, weight=800, fill="#FFFFFF" if dark else BLUE, anchor="middle"))
    for j, s_ in enumerate(sub):
        P.append(text(x + w / 2, py + 48 + j * 19, s_, 11.5 if i == 1 else 12, fill="#FFFFFF" if dark else INK, anchor="middle",
                      family=MATH if (i == 1 and j == 0) else FONT))
    xs.append((x, w))
    if i < len(stages) - 1:
        P.append(arrow(x + w + 2, py + bh / 2, x + w + 14, py + bh / 2, INK, 1.6))
    x += w + 16
# compressed entries -> compressor link (from strip up area down to pipeline)
P.append(arrow(cx + 22 + 75, ty0 + 76, cx + 22 + 75, py - 2, BLUE, 1.5))

# query row
qy = py + bh + 44
P.append(rect(cx + 22, qy, 250, 50, PANEL2, FAINT, 1.2, 8))
P.append(ctext(cx + 147, qy + 16, "query token 的隐状态 h_{t}", 12.5, weight=700))
P.append(ctext(cx + 147, qy + 36, "→ 低秩 c_{t}^{Q}（d_{c} = 1536 / 1024）", 12, fill=MUTED))
ix, iw = xs[1]
mx_, mw_ = xs[4]
P.append(poly_arrow([(cx + 272, qy + 25), (ix + iw / 2, qy + 25), (ix + iw / 2, py + bh + 2)], BLUE, 1.5))
P.append(poly_arrow([(ix + iw / 2 + 20, qy + 25), (mx_ + mw_ / 2, qy + 25), (mx_ + mw_ / 2, py + bh + 2)], BLUE, 1.5))
P.append(text(ix + iw / 2 + 30, qy + 18, "indexer query 与注意力 query 共用 c_{t}^{Q}", 12, fill=BLUE))
P.append(text(cx + 22, qy + 76, "query 头 n_{h} = 128 / 64，头维 c = 512；输出分 g = 16 / 8 组，每组先投到 d_{g} = 1024 再投回 d（Pro / Flash）", 12.5, fill=MUTED))

# ================= HCA panel =================
hx, hy, hw, hh = 980, 178, 560, 500
P.append(rect(hx, hy, hw, hh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(hx + 22, hy + 34, "② HCA（Heavily Compressed Attention）：m′ = 128", 16.5, weight=700, fill=BLUE))
# two long blocks of fine ticks
bx0, by0, bwid = hx + 30, hy + 150, 230
for b in range(2):
    x0 = bx0 + b * (bwid + 14)
    P.append(rect(x0, by0, bwid, 26, PANEL2 if b == 0 else "#FFFFFF", FAINT, 1, 4))
    for k in range(1, 32):
        P.append(line(x0 + bwid * k / 32, by0 + 3, x0 + bwid * k / 32, by0 + 23, "#E2E8F0", 1))
    P.append(text(x0 + bwid / 2, by0 + 46, f"块 {b}：128 个 token", 11.5, fill=MUTED, anchor="middle"))
    P.append(path(f"M{x0 + 2},{by0 - 4} L{x0 + 2},{by0 - 12} L{x0 + bwid - 2},{by0 - 12} L{x0 + bwid - 2},{by0 - 4}", BLUE, 1.6))
    P.append(line(x0 + bwid / 2, by0 - 12, x0 + bwid / 2, hy + 88, BLUE, 1.3))
    P.append(rect(x0 + bwid / 2 - 34, hy + 60, 68, 28, BLUE, BLUE, 1.3, 6))
    P.append(ctext(x0 + bwid / 2, hy + 74, f"C_{{{b}}}^{{Comp}}", 13, fill="#FFFFFF", weight=700))
P.append(text(hx + 22, hy + 228, ["不重叠：每 128 个 token 只用自己的权重 softmax 后加权求和，", "长度变为 n/128；不做稀疏选择，所有压缩条目都参与注意力"], 12.5, lh=1.5))

hp = hy + 290
hst = [("Compressor", ["m′ = 128", "不重叠"], 120, BLUE_LL),
       ("全部条目", ["+ 滑窗 128 个", "未压缩 KV"], 140, BLUE_LL),
       ("Shared-KV MQA", ["dense 注意力", "+ 分组输出投影"], 160, BLUE)]
x = hx + 22
for i, (t, sub, w, fl) in enumerate(hst):
    dark = fl == BLUE
    P.append(rect(x, hp, w, bh, fl, BLUE, 1.5, 9))
    P.append(text(x + w / 2, hp + 26, t, 14, weight=800, fill="#FFFFFF" if dark else BLUE, anchor="middle"))
    for j, s_ in enumerate(sub):
        P.append(text(x + w / 2, hp + 52 + j * 20, s_, 12, fill="#FFFFFF" if dark else INK, anchor="middle"))
    if i < 2:
        P.append(arrow(x + w + 2, hp + bh / 2, x + w + 22, hp + bh / 2, INK, 1.6))
    x += w + 26
P.append(text(hx + 22, hp + bh + 34, ["CSA 与 HCA 的 query、MQA、输出投影完全同构，", "区别只在压缩率、是否重叠、是否用 indexer 稀疏选择。"], 12.5, fill=MUTED, lh=1.55))

# ================= bottom-left: layer layout =================
ly = 698
P.append(rect(60, ly, 900, 152, PANEL, "none", 0, 12))
P.append(text(82, ly + 30, "③ 层排布（§4.2.1）", 15.5, weight=700))
P.append(text(250, ly + 30, "Pro 前两层 HCA，Flash 前两层纯滑窗，此后 CSA / HCA 交替；交替起点按官方推理代码（示意）", 12.5, fill=MUTED))
cols = {"H": BLUE, "C": BLUE_L, "S": "#FFFFFF"}


def layer_row(y, label, n, first):
    out = [text(82, y + 17, label, 13.5, weight=700)]
    x0, cwid = 230, 11.8
    for i in range(n):
        kind = first if i < 2 else ("C" if (i - 2) % 2 == 0 else "H")
        out.append(rect(x0 + i * cwid, y, cwid - 2, 24, cols[kind], BLUE if kind != "S" else INK, 1, 2))
    return "".join(out)


P.append(layer_row(ly + 48, "V4-Pro · 61 层", 61, "H"))
P.append(layer_row(ly + 84, "V4-Flash · 43 层", 43, "S"))
lg = ly + 132
for k, (lab, kind) in enumerate([("HCA（m′ = 128）", "H"), ("CSA（m = 4 + top-k）", "C"), ("纯滑窗注意力（窗口 128）", "S")]):
    x = 82 + k * 240
    P.append(rect(x, lg - 13, 16, 16, cols[kind], BLUE if kind != "S" else INK, 1, 2))
    P.append(text(x + 24, lg, lab, 12.5))

# ================= bottom-right: other details =================
dx = 980
P.append(rect(dx, ly, 560, 152, BLUE_LL, "none", 0, 12))
P.append(text(dx + 22, ly + 30, "④ 其他细节（CSA 与 HCA 都有，§2.3.3）", 15.5, weight=700, fill=BLUE))
det = ["**QK RMSNorm**：每个 query 头和唯一的 KV 头在核心注意力前归一化",
       "**部分 RoPE**：只转最后 64 维；输出 o_{t,i} 再乘位置 −i 的 RoPE",
       "**Attention sink**：分母加 exp(z′_{h})，每个头的注意力总和可小于 1",
       "**因果**：只看此前完整的压缩块，块内信息靠滑窗分支补上"]
for j, d in enumerate(det):
    P.append(text(dx + 22, ly + 60 + j * 25, d, 12.5))

P.append(footer(2))
render("02-hybrid-attention", "".join(P))
