"""03 · 共享专家隔离（§3.2，式 9–11，图 2(c)，§4.4 共享比例消融）"""
from lib import *

P = []
P.append(header("共享专家隔离：留 K_{s} 个专家不经路由、每个 token 都过",
                "§3.2。共享专家装通用知识，路由专家各管一摊；为保持计算量，路由激活数相应减 K_{s}。蓝 = 路由专家；橙 = 共享专家",
                3, "策略二 · §3.2"))

ty = 172
# ---------- left: structure diagram ----------
lw = 760
P.append(card(60, ty, lw, 450, "完整的 DeepSeekMoE 层（图 2(c)）", "以 2B 验证模型为例：mN = 64，mK = 8，K_{s} = 1"))
ix, iy = 90, ty + 330
P.append(box(ix, iy, 120, 52, "u_{t}^{l}", 18, fill=PANEL2, sub=None))
# shared path
sx, sy = ix + 190, ty + 100
P.append(box(sx, sy, 150, 64, "共享专家 ×1", 16, fill=ORANGE, stroke=ORANGE, color="#FFFFFF", sub="不经路由，总是激活", sub_size=12, sub_color="#FFFFFF"))
P.append(poly_arrow([(ix + 60, iy), (ix + 60, sy + 32), (sx - 4, sy + 32)], ORANGE, 2))
# router + routed
rx0 = sx
P.append(box(rx0, iy, 110, 52, "Router", 16, fill="#FFFFFF", stroke=BLUE, color=BLUE))
P.append(arrow(ix + 120, iy + 26, rx0 - 4, iy + 26, BLUE, 2))
act = [3, 9, 17, 28, 36, 44, 55]
ex, ew = rx0 + 130, 4.6
for i in range(63):
    a = i in act
    P.append(rect(ex + i * (ew + 0.8), ty + 196, ew, 110, BLUE if a else BLUE_LL, BLUE if a else BLUE_L, 0.8, 2))
P.append(text(ex, ty + 186, "63 个路由专家，Topk 选 mK − K_{s} = 7 个", 13.5, weight=700, fill=BLUE))
P.append(poly_arrow([(rx0 + 110, iy + 26), (ex + 170, iy + 26), (ex + 170, ty + 312)], BLUE, 2))
# sum
px, py = ex + 375, ty + 132
P.append(plus_node(px, py, 16))
P.append(poly_arrow([(sx + 150, sy + 32), (px - 20, sy + 32)], ORANGE, 2))
P.append(poly_arrow([(ex + 345, ty + 250), (px, ty + 250), (px, py + 20)], BLUE, 2))
P.append(text(px, py - 28, "h_{t}^{l}", 17, family=MATH, weight=700, anchor="middle"))
P.append(text(90, ty + 420, "激活 = 1 共享 + 7 路由 = 8 个 0.25 倍专家 = 2 个标准 FFN，与 GShard top-2 相同", 14, weight=600))

# ---------- right: equations ----------
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(card(rx, ty, rw, 450, "式 9–11", None, accent=ORANGE))
ey = ty + 78
P.append(text(rx + 20, ey, "h_{t}^{l} = Σ_{i=1..Kₛ} FFN_{i}(u_{t}^{l})", 17, family=MATH, weight=700, fill=ORANGE))
P.append(text(rx + 54, ey + 34, "+ Σ_{i=Kₛ+1..mN} g_{i,t} FFN_{i}(u_{t}^{l}) + u_{t}^{l}", 17, family=MATH, weight=700, fill=BLUE))
P.append(text(rx + 20, ey + 76, "g_{i,t} = s_{i,t}，若 s_{i,t} ∈ Topk({s_{j,t} | K_{s}+1 ≤ j ≤ mN}, mK − K_{s})", 14.5, family=MATH))
P.append(text(rx + 20, ey + 106, "s_{i,t} = Softmax_{i}( u_{t}^{lT} e_{i}^{l} )", 15, family=MATH))
tbl = [("共享专家数", "K_{s}"), ("路由专家总数", "mN − K_{s}"), ("非零门值（路由激活）", "mK − K_{s}")]
for k, (a, b) in enumerate(tbl):
    y = ey + 146 + k * 38
    P.append(rect(rx + 20, y, rw - 40, 32, PANEL if k % 2 == 0 else "#FFFFFF", LINE, 1, 6))
    P.append(text(rx + 36, y + 22, a, 14.5, weight=600))
    P.append(text(rx + rw - 36, y + 22, b, 15, family=MATH, weight=700, anchor="end"))
P.append(rect(rx + 20, ty + 350, rw - 40, 82, PANEL, LINE, 1.2, 10))
P.append(text(rx + 36, ty + 378, wrap("出处：共享专家的原型可归于 Rajbhandari 等（2022，DeepSpeed-MoE）；论文说区别在于对方从工程角度出发，本文从算法角度（§3.2 末）。", rw - 72, 13.5), 13.5, fill=MUTED, lh=1.45))

# ---------- bottom: ablation on ratio ----------
by = ty + 470
bh = H - 60 - by
half = (W - 120 - 20) / 2
P.append(rect(60, by, half, bh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(84, by + 32, "共享 : 路由 的比例（§4.4）", 16.5, weight=800))
P.append(text(84, by + 56, "64 个专家、激活 8 个都固定，只改其中共享几个；Pile loss 越低越好", 13, fill=MUTED))
rows = [("1 共享 + 7 路由", 1.808, False), ("2 共享 + 6 路由（1:3）", 1.806, True), ("4 共享 + 4 路由", 1.811, False)]
for k, (lab, v, best) in enumerate(rows):
    y = by + 70 + k * 31
    P.append(text(84, y + 19, lab, 14, weight=700 if best else 500))
    frac = (v - 1.79) / 0.03
    P.append(hbar(300, y + 4, 300, 22, frac, ORANGE if best else FAINT, f"{v:.3f}", 14, lcolor=ORANGE if best else MUTED))
P.append(text(84, by + bh - 12, "差别很小；1:3 略好，16B / 145B 都保持共享 : 路由激活 = 1:3", 13.5, weight=600))

x2 = 60 + half + 20
P.append(rect(x2, by, half, bh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(x2 + 24, by + 32, "共享专家能被路由专家替代吗？（§4.5）", 16.5, weight=800))
P.append(text(x2 + 24, by + 56, "2B 模型：关掉共享专家，改为多激活 1 个路由专家，计算量不变", 13, fill=MUTED))
for k, (lab, v, col) in enumerate([("1 共享 + 7 路由（原样）", 1.808, ORANGE), ("0 共享 + 8 路由", 2.414, FAINT)]):
    y = by + 82 + k * 40
    P.append(text(x2 + 24, y + 19, lab, 14, weight=600))
    P.append(hbar(x2 + 240, y + 4, 360, 24, v / 2.6, col, f"{v:.3f}", 14.5, lcolor=col if col != FAINT else MUTED))
P.append(text(x2 + 24, by + bh - 16, "Pile loss 从 1.808 升到 2.414：共享专家装的通用知识，路由专家补不上", 13.5, weight=600))

P.append(footer(3))
render("03-shared-experts", "".join(P))
