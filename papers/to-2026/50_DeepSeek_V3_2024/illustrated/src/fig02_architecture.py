"""02 · 架构（§2.1、§4.2、图 2）：61 层 Transformer；MLA（缓存 c^KV 512 + k^R 64）；DeepSeekMoE（1 共享 + 256 路由，选 8，≤ 4 节点）"""
from lib import *

P = []
P.append(header("架构：61 层，注意力用 MLA，FFN 用 DeepSeekMoE（256 个路由专家选 8 个）",
                "蓝 = 模型结构；深蓝实心 = 推理时要缓存的向量 / 本 token 选中的专家；灰 = 前 3 层 dense FFN 与未选中的部分。超参数取自 §4.2",
                2, "架构 · §2.1 · §4.2 · 图 2"))

top, bot = 172, 740
# ================= left: block + layer strip + hyper-params =================
lx, lw = 60, 370
P.append(rect(lx, top, lw, bot - top, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 20, top + 32, "① 一层 Transformer block", 16, weight=700))
bx, bw = lx + 70, 200
blocks = [("FFN：dense 或 MoE", BLUE_LL, BLUE), ("RMSNorm", PANEL2, LINE), ("MLA 注意力", BLUE_LL, BLUE), ("RMSNorm", PANEL2, LINE)]
bh = 34
ys = [top + 60, top + 108, top + 164, top + 212]
for (lab, fl, st), y in zip(blocks, ys):
    P.append(rect(bx, y, bw, bh, fl, st, 1.4, 8))
    P.append(ctext(bx + bw / 2, y + bh / 2, lab, 14.5, weight=700, fill=BLUE if st == BLUE else INK))
cxm = bx + bw / 2
P.append(arrow(cxm, top + 272, cxm, ys[3] + bh + 2, INK, 1.5))
P.append(text(cxm, top + 290, "输入 h_{t}（7168 维）", 13, anchor="middle", fill=MUTED))
for k in range(3):
    P.append(arrow(cxm, ys[k + 1], cxm, ys[k] + bh + 2, INK, 1.5))
P.append(arrow(cxm, ys[0], cxm, top + 42, INK, 1.5))
# residual hints
r1a, r1b = top + 262, ys[2] - 8
r2b = ys[0] - 8
P.append(path(f"M{cxm - 4},{r1a} L{bx - 22},{r1a} L{bx - 22},{r1b} L{cxm - 4},{r1b}", MUTED, 1.3, dash="4 3"))
P.append(path(f"M{bx - 4},{r1b} L{bx - 38},{r1b} L{bx - 38},{r2b} L{cxm - 4},{r2b}", MUTED, 1.3, dash="4 3"))
P.append(text(bx + bw + 12, top + 196, "虚线 = 残差", 12, fill=MUTED))
P.append(text(bx + bw + 12, top + 140, "×61", 20, weight=800, fill=INK))

# layer strip
sy = top + 326
P.append(text(lx + 20, sy, "61 层里 FFN 的分布", 14.5, weight=700))
cell = (lw - 40) / 61
for i in range(61):
    fill = "#CBD5E1" if i < 3 else BLUE
    P.append(f'<rect x="{lx + 20 + i * cell:.1f}" y="{sy + 14}" width="{cell - 1:.1f}" height="24" fill="{fill}"/>')
P.append(text(lx + 20, sy + 58, "前 3 层 dense FFN", 12.5, fill=MUTED))
P.append(text(lx + lw - 20, sy + 58, "其余 58 层换成 MoE", 12.5, fill=BLUE, weight=700, anchor="end"))

hp = sy + 94
P.append(text(lx + 20, hp, "关键超参数（§4.2）", 14.5, weight=700))
rows = [("层数 / hidden", "61 / 7168"), ("注意力头 n_{h} / 每头 d_{h}", "128 / 128"), ("KV 压缩 d_{c}", "512"),
        ("Query 压缩 d_{c}'", "1536"), ("解耦 RoPE 每头 d_{h}^{R}", "64"), ("专家中间维度", "2048")]
for j, (k, v) in enumerate(rows):
    y = hp + 27 + j * 21
    P.append(text(lx + 20, y, k, 13.5, fill=MUTED))
    P.append(text(lx + lw - 20, y, v, 13.5, weight=700, anchor="end"))

# ================= middle: MLA =================
mx, mw = 450, 560
P.append(rect(mx, top, mw, bot - top, "#FFFFFF", LINE, 1.2, 12))
P.append(text(mx + 20, top + 32, "② MLA：K、V 先压进 512 维 latent（继承自 V2）", 16, weight=700))

att_y = top + 60
P.append(rect(mx + 16, att_y, mw - 32, 50, BLUE_LL, BLUE, 1.4, 10))
P.append(ctext(mx + mw / 2, att_y + 25, "多头注意力：128 个头，每头 q、k 拼成 128 + 64 = 192 维", 14.5, weight=700, fill=BLUE))

bw5, g5 = 96, 12
x0 = mx + 16
row_y = top + 160
names = [("q^{C}_{t,i}", "128 × 128"), ("q^{R}_{t,i}", "128 × 64"), ("k^{R}_{t}", "64，各头共享"),
         ("k^{C}_{t,i}", "128 × 128"), ("v^{C}_{t,i}", "128 × 128")]
xs = []
for i, (n, d) in enumerate(names):
    x = x0 + i * (bw5 + g5)
    xs.append(x)
    cached = (i == 2)
    P.append(rect(x, row_y, bw5, 56, BLUE if cached else "#FFFFFF", BLUE, 1.5, 8))
    P.append(ctext(x + bw5 / 2, row_y + 20, n, 16, weight=700, fill="#FFFFFF" if cached else INK, family=MATH))
    P.append(ctext(x + bw5 / 2, row_y + 42, d, 11.5, fill="#FFFFFF" if cached else MUTED))
    P.append(arrow(x + bw5 / 2, row_y, x + bw5 / 2, att_y + 52, BLUE if cached else INK, 1.4))
P.append(text(xs[1] + bw5 / 2 + 6, row_y + 80, "RoPE", 11.5, fill=MUTED))
P.append(text(xs[2] + bw5 / 2 + 6, row_y + 80, "RoPE", 11.5, fill=BLUE))

lat_y = top + 300
cq_x = xs[0]
cq_w = 2 * bw5 + g5
ckv_x = xs[3]
P.append(rect(cq_x, lat_y, cq_w, 62, "#FFFFFF", BLUE, 1.5, 8))
P.append(ctext(cq_x + cq_w / 2, lat_y + 22, "Query latent c^{Q}_{t}", 15, weight=700, family=MATH))
P.append(ctext(cq_x + cq_w / 2, lat_y + 45, "1536 维（省训练激活）", 12, fill=MUTED))
P.append(rect(ckv_x, lat_y, cq_w, 62, BLUE, BLUE, 1.5, 8))
P.append(ctext(ckv_x + cq_w / 2, lat_y + 22, "KV latent c^{KV}_{t}", 15, weight=700, fill="#FFFFFF", family=MATH))
P.append(ctext(ckv_x + cq_w / 2, lat_y + 45, "512 维（推理时缓存）", 12, fill="#FFFFFF"))
for i in (0, 1):
    P.append(arrow(xs[i] + bw5 / 2, lat_y, xs[i] + bw5 / 2, row_y + 58, INK, 1.4))
for i in (3, 4):
    P.append(arrow(xs[i] + bw5 / 2, lat_y, xs[i] + bw5 / 2, row_y + 58, INK, 1.4))
P.append(text(xs[0] + bw5 / 2 - 6, lat_y - 12, "W^{UQ}", 12, fill=MUTED, anchor="end", family=MATH))
P.append(text(xs[1] + bw5 / 2 + 6, lat_y - 12, "W^{QR}", 12, fill=MUTED, family=MATH))
P.append(text(xs[3] + bw5 / 2 - 6, lat_y - 12, "W^{UK}", 12, fill=MUTED, anchor="end", family=MATH))
P.append(text(xs[4] + bw5 / 2 + 6, lat_y - 12, "W^{UV}", 12, fill=MUTED, family=MATH))

h_y = top + 440
hx = xs[2] - 30
hw = bw5 + 60
P.append(rect(hx, h_y, hw, 50, PANEL2, INK, 1.4, 8))
P.append(ctext(hx + hw / 2, h_y + 25, "h_{t}（7168）", 15, weight=700, family=MATH))
P.append(poly_arrow([(hx + 20, h_y), (hx + 20, h_y - 26), (cq_x + cq_w / 2, h_y - 26), (cq_x + cq_w / 2, lat_y + 64)], INK, 1.4))
P.append(poly_arrow([(hx + hw - 20, h_y), (hx + hw - 20, h_y - 26), (ckv_x + cq_w / 2, h_y - 26), (ckv_x + cq_w / 2, lat_y + 64)], INK, 1.4))
P.append(poly_arrow([(hx + hw / 2, h_y), (hx + hw / 2, row_y + 58)], BLUE, 1.4))
P.append(text(cq_x + cq_w / 2 + 8, h_y - 34, "W^{DQ}", 12, fill=MUTED, family=MATH))
P.append(text(ckv_x + cq_w / 2 + 8, h_y - 34, "W^{DKV}", 12, fill=MUTED, family=MATH))
P.append(text(hx + hw / 2 + 6, lat_y + 10, "W^{KR}", 12, fill=BLUE, family=MATH))

cy2 = top + 510
P.append(rect(mx + 16, cy2, mw - 32, 48, BLUE_LL, BLUE, 1.2, 8))
P.append(text(mx + 30, cy2 + 30, "每层每 token 只缓存 c^{KV} + k^{R} = 512 + 64 = **576** 个数", 14.5, fill=BLUE))

# ================= right: DeepSeekMoE =================
rx, rw = 1030, W - 60 - 1030
P.append(rect(rx, top, rw, bot - top, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 20, top + 32, "③ DeepSeekMoE：1 个共享专家 + 256 个路由专家", 16, weight=700))

# input, shared expert, router
P.append(rect(rx + 20, top + 78, 90, 64, PANEL2, INK, 1.4, 8))
P.append(ctext(rx + 65, top + 110, "u_{t}", 20, weight=700, family=MATH))
P.append(rect(rx + 150, top + 52, rw - 170, 44, BLUE, BLUE, 1.4, 8))
P.append(ctext(rx + 150 + (rw - 170) / 2, top + 74, "共享专家 × 1：不经路由，每个 token 都过", 14, weight=800, fill="#FFFFFF"))
P.append(rect(rx + 150, top + 108, rw - 170, 58, BLUE_LL, BLUE, 1.4, 8))
P.append(ctext(rx + 150 + (rw - 170) / 2, top + 128, "Router：s_{i,t} = Sigmoid(u_{t}^{T} e_{i})", 14, weight=700, fill=BLUE))
P.append(ctext(rx + 150 + (rw - 170) / 2, top + 151, "先挑 ≤ 4 个节点，再在其中选 Top-8", 12.5, fill=BLUE))
P.append(poly_arrow([(rx + 110, top + 100), (rx + 128, top + 100), (rx + 128, top + 74), (rx + 148, top + 74)], INK, 1.5))
P.append(poly_arrow([(rx + 110, top + 120), (rx + 128, top + 120), (rx + 128, top + 137), (rx + 148, top + 137)], INK, 1.5))

# expert grid: 8 nodes x 32 experts
gx, gy = rx + 22, top + 196
cs = 12
nodew = 4 * cs
ngap = (rw - 44 - 8 * nodew) / 7
sel = {0: [(1, 2), (5, 0)], 2: [(3, 3), (6, 1)], 5: [(0, 1), (4, 2)], 6: [(2, 0), (7, 3)]}
P.append(arrow(rx + 150 + (rw - 170) / 2, top + 166, rx + 150 + (rw - 170) / 2, gy - 6, BLUE, 1.5))
for n in range(8):
    nx = gx + n * (nodew + ngap)
    active = n in sel
    P.append(rect(nx - 3, gy - 3, nodew + 6, 8 * cs + 6, BLUE_LL if active else "#FFFFFF", BLUE if active else LINE, 1.2, 4))
    for r in range(8):
        for c in range(4):
            f = BLUE if (r, c) in sel.get(n, []) else ("#C7D2FE" if active else "#E5E7EB")
            P.append(f'<rect x="{nx + c * cs}" y="{gy + r * cs}" width="{cs - 1.5}" height="{cs - 1.5}" rx="1.5" fill="{f}"/>')
    P.append(text(nx + nodew / 2, gy + 8 * cs + 20, f"节点{n}", 11.5, anchor="middle", fill=BLUE if active else FAINT, weight=700 if active else 400))

ny = gy + 8 * cs + 52
P.append(text(rx + 20, ny, ["256 个路由专家 = 8 个节点 × 每节点 32 个（训练时 64 路 EP 跨 8 节点）；",
                            "深蓝 = 本 token 选中的 8 个，落在 4 个节点上（示意）"], 13, fill=MUTED, lh=1.55))
P.append(rect(rx + 20, ny + 46, rw - 40, 56, PANEL, LINE, 1.2, 8))
P.append(text(rx + 34, ny + 80, "h'_{t} = u_{t} + FFN^{(s)}(u_{t}) + Σ_{i} g_{i,t} FFN_{i}^{(r)}(u_{t})", 16, weight=700, family=MATH))
P.append(text(rx + 20, ny + 132, ["g_{i,t}：只在选中的 8 个原始 affinity 之间归一化，未选中为 0；",
                                  "每个专家都是 SwiGLU，中间维度 2048"], 13, lh=1.55))

# ================= bottom strip =================
sy2 = 760
cw3 = (W - 120 - 2 * 20) / 3
cards = [
    ("KV 缓存对比（自己算）", BLUE, BLUE_LL,
     ["标准 MHA 每层每 token：2 × 128 × 128 = 32768 个数", "MLA：576 个，约为 MHA 的 **1.8%**"]),
    ("规模：671B 总参数 / 37B 激活", INK, PANEL,
     ["论文原文数字（§4.2）。按公开 config 自己算：", "58 层专家 ≈ 656.5B，每 token 激活 ≈ 37.6B"]),
    ("与 V2 的差别（结构层面）", MUTED, PANEL2,
     ["V2：60 层 / 5120 维，2 共享 + 160 路由选 6", "V3：affinity 改 sigmoid，选中后再归一化"]),
]
for i, (t, col, fl, s) in enumerate(cards):
    x = 60 + i * (cw3 + 20)
    P.append(rect(x, sy2, cw3, 92, fl, col if col != MUTED else LINE, 1.4, 10))
    P.append(text(x + 18, sy2 + 30, t, 15.5, weight=800, fill=col))
    P.append(text(x + 18, sy2 + 56, s, 13, lh=1.5))

P.append(footer(2))
render("02-mla-moe-architecture", "".join(P))
