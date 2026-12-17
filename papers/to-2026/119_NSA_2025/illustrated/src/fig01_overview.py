"""01 · 方法总览：一个 query 的三条分支 + 门控（图 2 左），三种注意力模式（图 2 右），式 5 与超参"""
import random
from lib import *

P = []
P.append(header("NSA 的结构：一个 query，三条路，门控合成",
                 "左：论文图 2 左，对第 t 个 query，历史 KV 被处理成压缩、选择、滑窗三组，各算一次注意力；右：图 2 右，三条分支各自要算的区域",
                 1, "01 · 方法总览"))
TOP = 176

# ---------------- left panel ----------------
LW = 940
P.append(rect(60, TOP, LW, 470, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, TOP + 32, "第 t 个 query 的一次前向（示意：块长按比例缩小）", 17, weight=800))

N, cw, gap = 40, 13, 2
x0 = 96
blk = 4                       # 示意：一个选择块 4 个 token
sel = {2, 5}               # 示意：被选中的块（另加最近的块）
n_blk = N // blk
rows = [("压缩", ORANGE, TOP + 96), ("选择", BLUE, TOP + 226), ("滑窗", GREEN, TOP + 336)]


def token_strip(y, color_fn):
    out = []
    for i in range(N):
        out.append(rect(x0 + i * (cw + gap), y, cw, 22, color_fn(i), "none", 0, 2))
    out.append(rect(x0 + N * (cw + gap) + 4, y - 2, 18, 26, INK, INK, 1, 3))
    return "".join(out)


qx = x0 + N * (cw + gap) + 13
P.append(text(qx, TOP + 80, "q_{t}", 14, weight=700, anchor="middle"))

# compression row
y = rows[0][2]
P.append(text(80, y - 10, "① 压缩：每块压成 1 个 token，粗看全局", 14, weight=700, fill=ORANGE))
P.append(token_strip(y, lambda i: "#E5E7EB"))
for b in range(0, N - 2, 2):       # 长度 4、步长 2 的重叠块（对应 l=32, d=16 的一半重叠）
    bx = x0 + b * (cw + gap)
    yy = y + 28 + (b // 2 % 2) * 7
    P.append(line(bx + 1, yy, bx + 4 * (cw + gap) - 3, yy, ORANGE, 2))
cy = y + 58
for i in range(19):
    P.append(rect(x0 + i * 2 * (cw + gap) + 8, cy, 14, 14, ORANGE_L, ORANGE, 1.3, 3))
P.append(text(x0, cy + 34, "每个橙色小方块 = 一个压缩 token；φ：MLP + 块内位置编码", 12, fill=MUTED))

# selection row
y = rows[1][2]
P.append(text(80, y - 10, "② 选择：按压缩分支的分数取 top-n 块，看块里的原始 token", 14, weight=700, fill=BLUE))
pick = sel | {0, n_blk - 1, n_blk - 2}
P.append(token_strip(y, lambda i: BLUE if i // blk in pick else "#E5E7EB"))
for b in range(n_blk):
    if b in pick:
        bx = x0 + b * blk * (cw + gap)
        P.append(rect(bx - 2, y - 3, blk * (cw + gap) + 2, 28, "none", BLUE, 1.6, 4))
P.append(text(x0, y + 44, "固定：开头 1 块 + 最近 2 块；其余按分数挑", 12, fill=MUTED))
P.append(path(f"M {x0 + 430} {rows[0][2] + 76} C {x0 + 450} {rows[0][2] + 100}, {x0 + 450} {y - 40}, {x0 + 470} {y - 30}",
              ORANGE, 1.6, arrow=True, dash="5 4"))
P.append(text(x0 + 480, y - 24, ["压缩分支的注意力分数", "→ 选择块的重要性（式 8–10）"], 12, fill=ORANGE, weight=700))

# sliding row
y = rows[2][2]
P.append(text(80, y - 10, "③ 滑窗：最近 w 个 token，单独处理局部", 14, weight=700, fill=GREEN))
P.append(token_strip(y, lambda i: GREEN if i >= N - 9 else "#E5E7EB"))
P.append(text(x0, y + 44, "三条分支各用一套独立的 K/V，防止互相抄近路（§3.3.3）", 12, fill=MUTED))

# branch outputs, gate, sum
bx = 790
for k, (nm, col, yb) in enumerate(rows):
    yc = yb + 11 if k else yb + 40
    P.append(arrow(qx + 14, yc, bx - 4, yc, col, 1.4))
    P.append(box(bx, yc - 20, 110, 40, f"Attn · g^{{{['cmp', 'slc', 'win'][k]}}}", 13, "#FFFFFF", col, 1.6, 8, col, 700))
ys = [(yb + 11 if k else yb + 40) for k, (_, _, yb) in enumerate(rows)]
sx, sy = bx + 162, ys[1]
P.append(circle(sx, sy, 15, "#FFFFFF", INK, 1.6))
P.append(ctext(sx, sy, "+", 18, weight=700))
for k in range(3):
    col = [ORANGE, BLUE, GREEN][k]
    P.append(path(f"M {bx + 112} {ys[k]} L {sx - 30} {ys[k]} L {sx - 16 * (k == 1)} {sy - 15 if k == 0 else (sy + 15 if k == 2 else sy)}", col, 1.3, arrow=True))
P.append(text(sx, sy + 40, "o_{t}^{*}", 15, weight=700, anchor="middle"))
P.append(text(80, TOP + 452, "门控 g^{c} ∈ [0, 1]：输入特征经 MLP + sigmoid，每个 token、每条分支一个值", 12.5, fill=MUTED))

# ---------------- right panel: attention patterns ----------------
RX = 60 + LW + 20
RW = W - 60 - RX
P.append(rect(RX, TOP, RW, 470, "#FFFFFF", LINE, 1.2, 12))
P.append(text(RX + 20, TOP + 32, "三条分支要算的区域（图 2 右，示意）", 17, weight=800))
P.append(text(RX + 20, TOP + 54, "行 = query 位置，列 = key 位置；上色 = 要算，白 = 跳过", 12.5, fill=MUTED))
n, c = 16, 9
rng = random.Random(3)
pats = []
for kind in ("cmp", "slc", "win"):
    cells = {}
    for r in range(n):
        if kind == "cmp":
            for b in range(0, r - 1, 2):
                cells[(r, b)] = cells[(r, b + 1)] = ORANGE_L
        elif kind == "slc":
            nb = r // 4 + 1
            chosen = {0, nb - 1} | ({rng.randrange(nb)} if nb > 2 else set())
            for b in chosen:
                for cc in range(b * 4, min(b * 4 + 4, r + 1)):
                    cells[(r, cc)] = BLUE_L if (r // 4) != b else mix(BLUE_L, BLUE, 0.35)
        else:
            for cc in range(max(0, r - 3), r + 1):
                cells[(r, cc)] = GREEN_L
    pats.append(cells)
labs = [("压缩", ORANGE, "块级的粗粒度，算得很少"), ("选择", BLUE, "每行挑几个块，块内全算"), ("滑窗", GREEN, "对角线附近的一条带")]
for k, cells in enumerate(pats):
    gx = RX + 24 + k * 166
    gy = TOP + 96
    P.append(text(gx, gy - 12, labs[k][0], 14, weight=800, fill=labs[k][1]))
    P.append(rect(gx - 1, gy - 1, n * c + 2, n * c + 2, "#FFFFFF", LINE, 1, 2))
    for (r, cc), col in cells.items():
        P.append(rect(gx + cc * c, gy + r * c, c - 0.8, c - 0.8, col, "none", 0, 1))
    P.append(text(gx, gy + n * c + 20, wrap(labs[k][2], 150, 12), 12, fill=MUTED))
P.append(text(RX + 20, TOP + 330, "论文超参（§4.1）", 14, weight=800))
hp = [("压缩块长 l / 步长 d", "32 / 16"), ("选择块长 l′", "64"), ("选择块数 n", "16（含开头 1 块 + 最近 2 块）"), ("滑窗 w", "512")]
for i, (a, b) in enumerate(hp):
    P.append(text(RX + 20, TOP + 358 + i * 24, a, 13, fill=MUTED))
    P.append(text(RX + 200, TOP + 358 + i * 24, b, 13, weight=700))

# ---------------- bottom: formula + token budget ----------------
by = TOP + 490
P.append(rect(60, by, W - 120, 170, BLUE_LL, BLUE_L, 1.2, 12))
P.append(text(84, by + 40, "o_{t}^{*} = Σ_{c ∈ {cmp, slc, win}} g_{t}^{c} · Attn(q_{t}, K̃_{t}^{c}, Ṽ_{t}^{c})", 22, weight=700, fill=INK))
P.append(text(84, by + 70, "式 5：把全部历史 k_{:t}, v_{:t} 换成每条分支各自的紧凑集合，只要总数 N_{t} ≪ t 就是稀疏（式 6）", 14, fill=MUTED))
P.append(text(84, by + 108, "64k 上下文，一个 query 最多看：", 15, weight=700))
parts = [("≈ 4094 个压缩 token", ORANGE), ("1024 个选择 token", BLUE), ("512 个滑窗 token", GREEN), ("≈ 5630，是全长的 8.6%", INK)]
xx = 330
for i, (s, col) in enumerate(parts):
    P.append(text(xx, by + 108, s, 15, weight=800, fill=col))
    xx += estimate_width(s, 15) + 16
    if i < 3:
        P.append(text(xx - 4, by + 108, "+" if i < 2 else "=", 15, weight=700, fill=MUTED))
        xx += 18
P.append(text(84, by + 140, "压缩 = (t − l) / d；选择 = n · l′；滑窗 = w（§5.2 的计数方式，三者分开计，有少量重叠）", 13, fill=MUTED))
P.append(footer(1))
render("01-method-overview", "".join(P))
