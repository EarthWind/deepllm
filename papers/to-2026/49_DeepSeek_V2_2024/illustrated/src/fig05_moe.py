"""05 · DeepSeekMoE（§2.2.1，式 20–22）：细粒度专家 + 共享专家，以及 236B / 21B 的参数账"""
from lib import *

P = []
P.append(header("DeepSeekMoE：160 个小专家选 6 个，再加 2 个人人都用的共享专家",
                "橙 = DeepSeekMoE（深橙 = 本 token 实际经过的专家）；右下参数账按公开配置自己算，与论文的 236B / 21B 吻合",
                5, "核心机制 B · §2.2.1"))

# ================= left: one MoE layer =================
lx, ly, lw, lh = 60, 178, 900, 530
P.append(rect(lx, ly, lw, lh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 22, ly + 34, "一个 MoE 层怎样处理 token t（第 2–60 层）", 17, weight=700))

# input
ux, uy = lx + 30, ly + 250
P.append(box(ux, uy, 96, 70, "u_{t}", 22, fill=PANEL2, stroke=LINE, weight=700, sub="5120", sub_size=13))
# shared experts (top)
sx, sy = lx + 210, ly + 70
P.append(text(sx, sy - 6, "共享专家 N_{s} = 2：不经路由，每个 token 都过", 14, weight=700, fill=ORANGE))
for i in range(2):
    P.append(box(sx + i * 92, sy + 6, 80, 56, f"S{i + 1}", 17, fill=ORANGE, stroke=ORANGE, color="#FFFFFF", weight=800))
P.append(poly_arrow([(ux + 96, uy + 20), (ux + 130, uy + 20), (ux + 130, sy + 34), (sx - 4, sy + 34)], ORANGE, 1.8))

# router
rx_, ry_ = lx + 170, ly + 250
P.append(arrow(ux + 96, uy + 35, rx_ - 2, uy + 35, INK, 1.8))
P.append(box(rx_, ry_, 120, 70, "Router", 17, fill=ORANGE_LL, stroke=ORANGE, color=ORANGE, weight=800, sub="s_{i} = softmax(u^{T}e_{i})", sub_size=11.5, sub_color=INK))

# grid of 160 routed experts (16 x 10)
gx, gy, cell = lx + 330, ly + 160, 26
chosen = {(1, 3), (2, 11), (4, 6), (6, 14), (7, 1), (8, 9)}
P.append(text(gx, gy - 12, "路由专家 N_{r} = 160（16 × 10 格，每格一个小专家）", 14, weight=700))
for r in range(10):
    for c in range(16):
        on = (r, c) in chosen
        P.append(rect(gx + c * cell, gy + r * cell, cell - 4, cell - 4,
                      ORANGE if on else "#F1F5F9", ORANGE if on else LINE, 1, 3))
P.append(arrow(rx_ + 120, ry_ + 35, gx - 6, ry_ + 35, ORANGE, 1.8))
P.append(text(rx_ + 124, ry_ + 24, "Top-6", 13, weight=700, fill=ORANGE))

# output sum
ox = gx + 16 * cell + 26
P.append(plus_node(ox + 20, uy + 35, 18, ORANGE))
P.append(arrow(gx + 16 * cell - 2, uy + 35, ox, uy + 35, ORANGE, 1.6))
P.append(poly_arrow([(sx + 172, sy + 34), (ox + 20, sy + 34), (ox + 20, uy + 15)], ORANGE, 1.6))
P.append(text(ox + 44, uy + 42, "h'_{t}", 18, weight=700, family=MATH))
P.append(poly_arrow([(ux + 48, uy + 70), (ux + 48, ly + 470), (ox + 20, ly + 470), (ox + 20, uy + 55)], MUTED, 1.4, dash="5 4"))
P.append(text(ux + 60, ly + 462, "残差 u_{t} 直接加回", 12.5, fill=MUTED))

P.append(rect(lx + 22, ly + 482, lw - 44, 36, ORANGE_LL, "none", 0, 8))
P.append(segs(lx + 40, ly + 506, [("h'_{t} = u_{t} + Σ_{i≤2} FFN_{i}^{(s)}(u_{t}) + Σ_{i≤160} g_{i,t} FFN_{i}^{(r)}(u_{t})", INK, 600),
                                  ("    g_{i,t} = s_{i,t}（若在 Top-6 中），否则 0", MUTED, 400)], 14.5, family=MATH))

# ================= right top: fine vs coarse =================
rx, ry, rw = 980, 178, 560
P.append(rect(rx, ry, rw, 250, PANEL, LINE, 1.2, 12))
P.append(text(rx + 22, ry + 34, "两个设计，各解决一个问题", 17, weight=700))
P.append(text(rx + 22, ry + 66, "① 细粒度切分", 15, weight=800, fill=ORANGE))
P.append(text(rx + 22, ry + 92, ["专家切小、数量变多、一次多选几个。同样的激活计算量，", "组合数从 C(16,2) = 120 变成 C(160,6) ≈ 2.1×10^{10}，", "知识能分得更细，每个专家更专。"], 13.5, lh=1.5))
P.append(text(rx + 22, ry + 176, "② 共享专家隔离", 15, weight=800, fill=ORANGE))
P.append(text(rx + 22, ry + 202, ["通用知识交给共享专家，路由专家不用各自重复学一遍。", "（C(16,2) 是示意的传统设置，不是论文实验）"], 13.5, lh=1.5))

# ================= right bottom: param ledger =================
ry2 = ry + 268
P.append(rect(rx, ry2, rw, 262, ORANGE_LL, ORANGE, 1.4, 12))
P.append(text(rx + 22, ry2 + 32, "参数账（自己算，按公开 config）", 16, weight=700, fill=ORANGE))
rows = [("一个专家：SwiGLU 3 × 5120 × 1536", "23.6M", ""),
        ("MoE 专家：59 层 × 162 个", "225.5B", "激活 59 × 8 个 = 11.1B"),
        ("MLA 注意力：60 层 × 149M", "9.0B", "全部激活"),
        ("第 1 层 dense FFN + 词表 + 路由", "1.3B", "全部激活"),
        ("合计", "235.7B", "激活 21.4B")]
for i, (a, b, c) in enumerate(rows):
    y = ry2 + 70 + i * 38
    bold = i == 4
    if bold:
        P.append(line(rx + 22, y - 24, rx + rw - 22, y - 24, ORANGE, 1.2))
    P.append(text(rx + 22, y, a, 13.5, weight=700 if bold else 400))
    P.append(text(rx + 360, y, b, 15, weight=800 if bold else 700, anchor="end", fill=ORANGE if bold else INK))
    P.append(text(rx + 380, y, c, 13, fill=ORANGE if bold else MUTED, weight=700 if bold else 400))
P.append(text(rx + 22, ry2 + 250, "论文：236B 总参数，每 token 激活 21B ✓", 13.5, weight=700, fill=ORANGE))

# ================= bottom strip =================
by = 726
P.append(rect(60, by, W - 120, 112, PANEL, "none", 0, 12))
P.append(text(84, by + 34, "为什么这能省训练钱", 15.5, weight=700))
P.append(text(84, by + 66, ["每个 token 只走 8 个专家（2 共享 + 6 路由）× 23.6M 参数；FFN 部分的计算量和一个约 11B 的 dense 模型相当，", "却能装下 225B 参数的知识。代价是专家要分布到多张卡上，引出下一页的通信与负载问题。"], 14.5, lh=1.55))

P.append(footer(5))
render("05-deepseekmoe", "".join(P))
