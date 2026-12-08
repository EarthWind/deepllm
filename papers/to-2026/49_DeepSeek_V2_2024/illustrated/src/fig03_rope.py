"""03 · 解耦 RoPE（§2.1.3）：为什么 RoPE 不能直接加在压缩后的 K 上，以及怎样把位置信息拆到单独的 64 维通道"""
from lib import *

P = []
P.append(header("解耦 RoPE：位置信息另走一条 64 维小通道",
                "RoPE 的旋转矩阵随位置变化，夹在 W^{UQ} 和 W^{UK} 中间会破坏上一页的吸收；解法是把“内容”和“位置”拆成两段向量拼接",
                3, "核心机制 A′ · §2.1.3"))

# ================= left: the problem =================
lx, ly, lw, lh = 60, 178, 560, 500
P.append(rect(lx, ly, lw, lh, PANEL, LINE, 1.3, 12))
P.append(text(lx + 22, ly + 34, "✗ 直接给 k^{C} 加 RoPE 会怎样", 18, weight=700))
P.append(text(lx + 22, ly + 60, "R_{t} 是位置 t 的旋转矩阵，RoPE 满足 R_{t}^{T} R_{j} = R_{j−t}", 13.5, fill=MUTED))
P.append(rect(lx + 22, ly + 80, lw - 44, 150, "#FFFFFF", LINE, 1.2, 10))
P.append(text(lx + 40, ly + 116, "q_{t}^{T} k_{j} = (R_{t} W^{UQ} c_{t}^{Q})^{T} (R_{j} W^{UK} c_{j}^{KV})", 17, family=MATH))
P.append(segs(lx + 96, ly + 160, [("= c_{t}^{Q T} W^{UQ T} ", INK, 400), ("R_{j−t}", INK, 800), (" W^{UK} c_{j}^{KV}", INK, 400)], 17, family=MATH))
P.append(text(lx + 40, ly + 208, "中间这块随历史位置 j 变化，W^{UQ T} 和 W^{UK} 合不到一起", 13.5, weight=600))

P.append(text(lx + 22, ly + 270, "后果", 15, weight=700))
items = ["W^{UK} 没法提前并进 Query", "每生成一个 token，都要对全部历史 token",
         "重新算出带位置的 K，长度越长越慢", "上一页省下的计算全部还回去"]
for i, s in enumerate(items):
    P.append(text(lx + 40, ly + 304 + i * 32, "· " + s, 15))
P.append(rect(lx + 22, ly + 438, lw - 44, 44, "#FFFFFF", LINE, 1.2, 8))
P.append(ctext(lx + lw / 2, ly + 460, "矩阵乘法不满足交换律，R 挪不出去", 14.5, weight=700, fill=MUTED))

# ================= right: the fix =================
rx, ry, rw, rh = 640, 178, 900, 500
P.append(rect(rx, ry, rw, rh, BLUE_LL, BLUE, 1.4, 12))
P.append(text(rx + 22, ry + 34, "✓ 解法：每个头的 q、k 都拼成两段", 18, weight=700, fill=BLUE))
P.append(text(rx + 22, ry + 60, "浅蓝 = 内容通道（不加 RoPE，可吸收）；深蓝 = 位置通道（加 RoPE）", 13.5, fill=MUTED))

def bar(x, y, segs_, h=44):
    out = []
    for w, lab, fill, col in segs_:
        out.append(rect(x, y, w, h, fill, BLUE, 1.4, 4))
        out.append(ctext(x + w / 2, y + h / 2, lab, 15, fill=col, weight=700))
        x += w
    return "".join(out)

bx = rx + 170
P.append(text(rx + 30, ry + 120, "q_{t,i}", 22, family=MATH, weight=700))
P.append(bar(bx, ry + 94, [(256, "q_{t,i}^{C}  128 维", BLUE_L, INK), (128, "q_{t,i}^{R}  64", BLUE, "#FFFFFF")]))
P.append(text(rx + 30, ry + 194, "k_{j,i}", 22, family=MATH, weight=700))
P.append(bar(bx, ry + 168, [(256, "k_{j,i}^{C}  128 维", BLUE_L, INK), (128, "k_{j}^{R}  64", BLUE, "#FFFFFF")]))
# where they come from
P.append(text(bx + 400, ry + 112, ["q^{R} = RoPE(W^{QR} c_{t}^{Q})", "每个头各有一份"], 14.5, family=MATH, lh=1.45))
P.append(text(bx + 400, ry + 186, ["k^{R} = RoPE(W^{KR} h_{j})", "128 个头**共用一份**"], 14.5, family=MATH, lh=1.45))

# score decomposition
sy = ry + 250
P.append(rect(rx + 22, sy, rw - 44, 110, "#FFFFFF", LINE, 1.2, 10))
P.append(segs(rx + 44, sy + 42, [("打分 = ", INK, 700), ("q^{C T} k^{C}", INK, 700), ("  +  ", INK, 400),
                                  ("q^{R T} k^{R}", BLUE, 800), ("   再除以 √(128 + 64)", MUTED, 400)], 20, family=MATH))
P.append(text(rx + 44, sy + 80, "第一项照旧吸收（第 2 页的写法），第二项很小：每个头只是 64 维点积，k^{R} 直接从缓存取", 14, fill=INK))

# cache strip
cy = sy + 128
P.append(text(rx + 22, cy + 20, "每层每 token 的缓存", 15, weight=700))
P.append(rect(rx + 200, cy, 512, 40, BLUE, BLUE, 1, 4))
P.append(ctext(rx + 200 + 256, cy + 20, "c^{KV}：512", 15, fill="#FFFFFF", weight=700))
P.append(rect(rx + 712, cy, 64, 40, "#1E3A8A", "#1E3A8A", 1, 4))
P.append(ctext(rx + 744, cy + 20, "k^{R}", 14, fill="#FFFFFF", weight=700))
P.append(text(rx + 790, cy + 27, "= 576", 20, weight=800, fill=BLUE))
P.append(text(rx + 200, cy + 64, "条宽按维度比例画；k^{R} 每层只有一份，不是每个头一份", 13, fill=MUTED))

# ================= bottom: knock-on effects =================
by = 700
cards = [("k^{R} 为什么能全头共享", ["每个头的位置项仍各不相同（q^{R} 每头一份），", "k^{R} 共享只让缓存多 64 个数；", "q^{R} 不进缓存，每头一份也不占缓存。"]),
         ("长上下文扩展只动这 64 维", ["§3.1.4 的 YaRN（4K → 128K）只作用在", "承载 RoPE 的共享 key k^{R} 上；", "内容通道不带位置，不需要改。"]),
         ("这套设计被 V3 原样沿用", ["DeepSeek-V3 的 MLA 同样是 512 + 64，", "也就是说 V3 的推理缓存账本", "在 V2 这篇论文里已经定型。"])]
cw3 = (W - 120 - 2 * 20) / 3
for i, (t, lines) in enumerate(cards):
    x = 60 + i * (cw3 + 20)
    P.append(rect(x, by, cw3, 140, "#FFFFFF", LINE, 1.2, 10))
    P.append(text(x + 18, by + 32, t, 16, weight=700, fill=BLUE if i < 2 else INK))
    P.append(text(x + 18, by + 64, lines, 14, lh=1.5))

P.append(footer(3))
render("03-decoupled-rope", "".join(P))
