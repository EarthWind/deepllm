"""02 · MLA：低秩 KV 联合压缩（式 9–13）与推理时的矩阵吸收（附录 C）"""
from lib import *

P = []
P.append(header("MLA：K 和 V 共用一个 512 维 latent，只缓存这个 latent",
                "左 = 训练时的显式写法；右 = 推理时把上投影矩阵吸收进 Query 和输出，历史 token 的 K/V 永远不用还原",
                2, "核心机制 A · §2.1.2 + 附录 C"))

# ================= left: explicit path =================
lx, ly, lw, lh = 60, 178, 760, 520
P.append(rect(lx, ly, lw, lh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 22, ly + 34, "① 显式路径（训练时这样算）", 18, weight=700))
P.append(text(lx + 22, ly + 58, "一层、一个 token t；数字是 DeepSeek-V2 的真实维度（省略解耦 RoPE，见第 3 页）", 13, fill=MUTED))

hx, hy = lx + 30, ly + 230
P.append(box(hx, hy, 110, 80, "h_{t}", 22, fill=PANEL2, stroke=LINE, color=INK, weight=700, sub="5120", sub_size=14))

# KV path (bottom)
kvy = ly + 330
P.append(poly_arrow([(hx + 110, hy + 60), (hx + 140, hy + 60), (hx + 140, kvy + 40), (hx + 168, kvy + 40)], BLUE, 1.8))
P.append(box(hx + 170, kvy + 14, 92, 52, "W^{DKV}", 16, fill=BLUE_LL, stroke=BLUE, color=BLUE, weight=700))
P.append(text(hx + 216, kvy + 88, "降维", 13, fill=BLUE, anchor="middle"))
P.append(arrow(hx + 262, kvy + 40, hx + 296, kvy + 40, BLUE, 1.8))
P.append(rect(hx + 298, kvy - 6, 124, 92, BLUE, BLUE, 1, 10))
P.append(ctext(hx + 360, kvy + 26, "c_{t}^{KV}", 21, fill="#FFFFFF", weight=800))
P.append(ctext(hx + 360, kvy + 58, "512 维", 14, fill="#FFFFFF", weight=600))
P.append(tag(hx + 304, kvy + 96, "存进 KV 缓存", fill=BLUE, size=13))
# up-projections to K and V
P.append(poly_arrow([(hx + 422, kvy + 20), (hx + 446, kvy + 20), (hx + 446, kvy - 22), (hx + 470, kvy - 22)], BLUE, 1.6, dash="5 4"))
P.append(poly_arrow([(hx + 422, kvy + 60), (hx + 446, kvy + 60), (hx + 446, kvy + 102), (hx + 470, kvy + 102)], BLUE, 1.6, dash="5 4"))
P.append(box(hx + 472, kvy - 44, 82, 44, "W^{UK}", 15, fill="#FFFFFF", stroke=BLUE, color=BLUE, weight=700, dash="5 4"))
P.append(box(hx + 472, kvy + 80, 82, 44, "W^{UV}", 15, fill="#FFFFFF", stroke=BLUE, color=BLUE, weight=700, dash="5 4"))
P.append(arrow(hx + 554, kvy - 22, hx + 584, kvy - 22, BLUE, 1.6, dash="5 4"))
P.append(arrow(hx + 554, kvy + 102, hx + 584, kvy + 102, BLUE, 1.6, dash="5 4"))
P.append(box(hx + 586, kvy - 48, 110, 52, "k_{t}^{C}", 17, fill=BLUE_LL, stroke=BLUE, color=INK, weight=700, sub="128 头 × 128", sub_size=12))
P.append(box(hx + 586, kvy + 76, 110, 52, "v_{t}^{C}", 17, fill=BLUE_LL, stroke=BLUE, color=INK, weight=700, sub="128 头 × 128", sub_size=12))

# Q path (top)
qy = ly + 110
P.append(poly_arrow([(hx + 110, hy + 20), (hx + 140, hy + 20), (hx + 140, qy + 40), (hx + 168, qy + 40)], INK, 1.8))
P.append(box(hx + 170, qy + 14, 92, 52, "W^{DQ}", 16, fill=PANEL2, stroke=INK, color=INK, weight=700))
P.append(arrow(hx + 262, qy + 40, hx + 296, qy + 40, INK, 1.8))
P.append(box(hx + 298, qy + 4, 124, 72, "c_{t}^{Q}", 20, fill=PANEL2, stroke=INK, color=INK, weight=800, sub="1536 维", sub_size=13))
P.append(arrow(hx + 422, qy + 40, hx + 470, qy + 40, INK, 1.8))
P.append(box(hx + 472, qy + 18, 82, 44, "W^{UQ}", 15, fill="#FFFFFF", stroke=INK, color=INK, weight=700))
P.append(arrow(hx + 554, qy + 40, hx + 584, qy + 40, INK, 1.8))
P.append(box(hx + 586, qy + 14, 110, 52, "q_{t}^{C}", 17, fill=PANEL2, stroke=INK, color=INK, weight=700, sub="128 头 × 128", sub_size=12))
P.append(text(hx + 298, qy - 8, "Query 也压缩：只为省训练激活显存，不影响缓存", 12.5, fill=MUTED))

P.append(text(lx + 22, ly + lh - 46, ["虚线 = 推理时可以省掉的计算。显式写法下，每生成一个新 token，", "都要对全部历史 c^{KV} 乘 W^{UK}、W^{UV} 还原 K/V，又贵又重复。"], 13.5, fill=INK, lh=1.5))

# ================= right: absorbed path =================
rx, ry, rw, rh = 840, 178, 700, 520
P.append(rect(rx, ry, rw, rh, BLUE_LL, BLUE, 1.4, 12))
P.append(text(rx + 22, ry + 34, "② 吸收路径（推理时这样算）", 18, weight=700, fill=BLUE))
P.append(text(rx + 22, ry + 58, "矩阵乘法满足结合律，第 i 个头的打分可以改写（省略缩放因子）：", 13.5, fill=INK))

eq_x = rx + 30
P.append(rect(eq_x - 8, ry + 76, rw - 44, 150, "#FFFFFF", LINE, 1.2, 10))
P.append(text(eq_x + 6, ry + 110, "q_{t,i}^{C T} k_{j,i}^{C}  =  (W_{i}^{UQ} c_{t}^{Q})^{T} (W_{i}^{UK} c_{j}^{KV})", 19, family=MATH))
P.append(segs(eq_x + 172, ry + 152, [("=  ", INK, 400), ("(W_{i}^{UK T} q_{t,i}^{C})", BLUE, 700),
                                     ("^{T} c_{j}^{KV}", INK, 400)], 19, family=MATH))
P.append(text(eq_x + 6, ry + 200, "括号里只和当前 token t 有关：每步算一次，得到 512 维的“吸收后 query”", 14, fill=BLUE, weight=600))

P.append(rect(eq_x - 8, ry + 240, rw - 44, 108, "#FFFFFF", LINE, 1.2, 10))
P.append(text(eq_x + 6, ry + 272, "o_{t,i} = Σ_{j} a_{t,j,i} W_{i}^{UV} c_{j}^{KV} = W_{i}^{UV} ( Σ_{j} a_{t,j,i} c_{j}^{KV} )", 18, family=MATH))
P.append(text(eq_x + 6, ry + 318, "先在 512 维 latent 上加权求和，W^{UV} 再并进输出矩阵 W^{O}", 14, fill=BLUE, weight=600))

P.append(rect(eq_x - 8, ry + 362, rw - 44, 140, BLUE, BLUE, 1, 10))
P.append(text(eq_x + 10, ry + 394, "换个角度看：推理时的 MLA 很像“特殊的 MQA”", 16.5, weight=800, fill="#FFFFFF"))
P.append(text(eq_x + 10, ry + 426, ["128 个头共用同一份缓存 c^{KV}（K 和 V 都是它），", "但每个头用自己的 W_{i}^{UK}、W_{i}^{UV} 去读它，所以各头看到的 K/V 仍然不同；",
                                    "MQA 的共享 K/V 只有 128 维，这里是 512 维，表达力更强。"], 14, fill="#FFFFFF", lh=1.55))

# ================= bottom: shapes =================
by = 718
P.append(rect(60, by, W - 120, 132, PANEL, "none", 0, 12))
P.append(text(84, by + 32, "矩阵形状（d = 5120，n_{h}d_{h} = 128 × 128 = 16384）", 15, weight=700))
mats = [("W^{DKV}", "512 × 5120", BLUE), ("W^{UK}, W^{UV}", "16384 × 512", BLUE),
        ("W^{DQ}", "1536 × 5120", INK), ("W^{UQ}", "16384 × 1536", INK)]
for i, (n, s, col) in enumerate(mats):
    x = 84 + i * 250
    P.append(text(x, by + 72, n, 17, family=MATH, weight=700, fill=col))
    P.append(text(x, by + 100, s, 15, family=MONO, fill=MUTED))
P.append(text(1100, by + 66, ["两个 latent 后面各加一层 RMSNorm，", "并在宽度瓶颈处乘缩放因子，保证训练稳定（§3.1.2）"], 14, fill=INK, lh=1.55))

P.append(footer(2))
render("02-mla-compression", "".join(P))
