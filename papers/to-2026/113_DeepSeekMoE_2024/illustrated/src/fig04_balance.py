"""04 · 负载均衡：专家级与设备级两种辅助损失（§3.3，式 12–17；§4.1.3、§5.1.2、§7.1 的取值）"""
from lib import *

P = []
P.append(header("负载均衡：专家级损失防坍缩，设备级损失管算力",
                "§3.3。路由是学出来的，可能只偏爱少数专家（routing collapse），专家分布到多卡时还会造成瓶颈。蓝 = 专家级；橙 = 设备级",
                4, "训练细节 · §3.3"))

ty = 172
half = (W - 120 - 20) / 2
# ---------- left: expert-level ----------
P.append(card(60, ty, half, 380, "专家级均衡损失（式 12–14）", "目的：防止路由坍缩，即总选少数几个专家、其余训不到", accent=BLUE))
ey = ty + 104
P.append(text(84, ey, "L_{ExpBal} = α_{1} · Σ_{i=1..N′} f_{i} P_{i}", 19, family=MATH, weight=700, fill=BLUE))
P.append(text(84, ey + 44, "f_{i} = N′ / (K′T) · Σ_{t=1..T} 1(token t 选中专家 i)", 16, family=MATH))
P.append(text(84, ey + 80, "P_{i} = 1/T · Σ_{t=1..T} s_{i,t}", 16, family=MATH))
P.append(text(84, ey + 116, "N′ = mN − K_{s}（路由专家数），K′ = mK − K_{s}（路由激活数）", 14, fill=MUTED))
s, _ = bullets(84, ey + 156, ["f_{i}：专家 i 实际分到的 token 比例，乘 N′/K′ 归一化，完全均匀时每个 f_{i} = 1（自己算）",
                              "P_{i}：所有 token 对专家 i 的亲和度 s_{i,t} 的平均",
                              "读法（非原文）：f 与 P 同时偏向同一专家时乘积大，压低它就把负载摊开"], half - 60, 14)
P.append(s)

# ---------- right: device-level ----------
x2 = 60 + half + 20
P.append(card(x2, ty, half, 380, "设备级均衡损失（式 15–17）", "目的：专家分到 D 张卡上时，让每张卡的计算量差不多", accent=ORANGE))
dy = ty + 104
P.append(text(x2 + 24, dy, "L_{DevBal} = α_{2} · Σ_{i=1..D} f′_{i} P′_{i}", 19, family=MATH, weight=700, fill=ORANGE))
P.append(text(x2 + 24, dy + 44, "f′_{i} = 1/|E_{i}| · Σ_{j∈Eᵢ} f_{j}", 16, family=MATH))
P.append(text(x2 + 24, dy + 80, "P′_{i} = Σ_{j∈Eᵢ} P_{j}", 16, family=MATH))
P.append(text(x2 + 24, dy + 116, "路由专家分成 D 组 {E_{1}, …, E_{D}}，每组放一张卡", 14, fill=MUTED))
# devices sketch
for d in range(4):
    gx = x2 + 24 + d * ((half - 48) / 4)
    P.append(rect(gx, dy + 140, (half - 48) / 4 - 12, 86, ORANGE_LL, ORANGE, 1.2, 8))
    P.append(text(gx + 10, dy + 160, f"设备 {d + 1}", 12.5, weight=700, fill=ORANGE))
    for k in range(8):
        P.append(rect(gx + 10 + k * 15, dy + 172, 11, 42, BLUE if (k + d) % 5 == 0 else BLUE_LL, BLUE_L, 0.8, 2))
P.append(text(x2 + 24, dy + 254, wrap("论文的思路：严格的专家级均衡会伤性能；真正要的是各卡计算均衡，所以专家级 α₁ 设小、设备级 α₂ 设大。", half - 48, 14), 14, lh=1.45, weight=500))

# ---------- bottom: settings table ----------
by = ty + 400
bh = H - 60 - by
P.append(rect(60, by, W - 120, bh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(84, by + 34, "三个规模的实际取值：怎么部署专家，决定用不用设备级损失", 16.5, weight=800))
cols = [("模型", 84), ("专家放在哪", 300), ("α₁（专家级）", 760), ("α₂（设备级）", 950), ("丢 token？", 1140), ("出处", 1320)]
hy = by + 70
for name, x in cols:
    P.append(text(x, hy, name, 14, weight=700, fill=MUTED))
P.append(line(84, hy + 10, W - 84, hy + 10, LINE, 1.2))
rows = [("2B（验证）", "模型小，全部参数放一张 GPU", "0.01", "不用", "不丢", "§4.1.3"),
        ("16B", "流水线并行：按层分卡，同层专家在同一设备", "0.001", "不用", "不丢", "§5.1.2"),
        ("145B（初步）", "同层路由专家均匀分到 4 个设备（专家并行）", "0.003", "0.05", "—", "§7.1")]
for k, r in enumerate(rows):
    y = hy + 44 + k * 40
    if k % 2 == 0:
        P.append(rect(76, y - 26, W - 152, 38, PANEL, "none", 0, 6))
    P.append(text(84, y, r[0], 15, weight=800))
    P.append(text(300, y, r[1], 14.5))
    P.append(text(760, y, r[2], 16, weight=800, fill=BLUE, family=MATH))
    P.append(text(950, y, r[3], 16, weight=800, fill=ORANGE if r[3] != "不用" else MUTED, family=MATH if r[3] != "不用" else FONT))
    P.append(text(1140, y, r[4], 14.5, fill=MUTED))
    P.append(text(1320, y, r[5], 14.5, fill=MUTED))
P.append(text(84, by + bh - 16, "16B 特意把 α₁ 降到 0.001：论文发现在其并行方式下，更大的 α₁ 不能提高计算效率，反而损害性能（§5.1.2）。145B 原文未提是否丢 token", 13, fill=MUTED))

P.append(footer(4))
render("04-load-balance", "".join(P))
