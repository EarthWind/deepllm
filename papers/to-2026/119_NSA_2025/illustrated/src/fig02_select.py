"""02 · 压缩与选择：式 7 切块、式 9 分数映射（1,2,2,2,1）、式 8–11 打分取 top-n、式 10 GQA 组内共享、按块选的两个理由（图 8）"""
import random
from lib import *

P = []
P.append(header("压缩分支打分，选择分支挑块：选的单位是 64 个 token 的连续块",
                 "§3.3.1–3.3.2：压缩块 l=32、步长 d=16；选择块 l′=64，每个 query 选 n=16 块；GQA 组内 16 个头共用一组块",
                 2, "02 · 压缩与选择"))
TOP = 176

# ---------------- ① 切块与式 9 ----------------
LW = 760
P.append(rect(60, TOP, LW, 330, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, TOP + 32, "① 两种切块，以及压缩分数怎样加到选择块上（式 7、式 9）", 16, weight=800))
ax0, ax1, T = 100, LW + 20, 256
X = lambda t: ax0 + (ax1 - ax0) * t / T
ay = TOP + 90
P.append(line(X(0), ay, X(T), ay, INK, 1.2))
for t in range(0, T + 1, 16):
    P.append(line(X(t), ay - 4, X(t), ay + 4, INK, 1))
    if t % 64 == 0:
        P.append(ctext(X(t), ay - 14, str(t), 11.5, fill=MUTED))
P.append(text(X(T) - 2, ay + 22, "token 位置", 11.5, fill=MUTED, anchor="end"))
# selection blocks
for j in range(4):
    hl = j == 2
    P.append(rect(X(j * 64) + 1, ay + 12, X(64) - X(0) - 2, 26, BLUE_L if hl else PANEL2, BLUE if hl else LINE, 1.6 if hl else 1, 4))
    P.append(ctext(X(j * 64 + 32), ay + 25, f"选择块 j={j}", 12, fill=BLUE if hl else MUTED, weight=700 if hl else 400))
# compression blocks
P.append(text(80, ay + 62, "压缩块（长 32，步长 16，相邻重叠一半）：", 12.5, fill=ORANGE, weight=700))
w = {7: 1, 8: 2, 9: 2, 10: 2, 11: 1}
for i in range(15):
    a, b = i * 16, i * 16 + 32
    yy = ay + 78 + (i % 2) * 22
    on = i in w
    P.append(rect(X(a) + 1, yy, X(b) - X(a) - 2, 16, ORANGE_L if on else "#FFFFFF", ORANGE if on else LINE, 1.4 if on else 1, 3))
    if on:
        P.append(ctext((X(a) + X(b)) / 2, yy + 8, f"×{w[i]}", 11.5, fill=ORANGE, weight=800))
P.append(text(80, ay + 148, ["选择块 j=2 覆盖 [128, 192)，含 4 个长度 16 的小段；每个小段被 2 个压缩块覆盖，",
                             "所以 5 个压缩块按 **1、2、2、2、1** 加权求和，就是这个选择块的分数（式 9；本文代码第 3 部分验证）"],
              13, lh=1.5))
P.append(text(80, ay + 206, "压缩 token 数 ≈ (t − l) / d：64k 时约 4094 个，是原长的 1/16", 12.5, fill=MUTED))

# ---------------- ② 打分取 top-n ----------------
RX = 60 + LW + 20
RW = W - 60 - RX
P.append(rect(RX, TOP, RW, 330, "#FFFFFF", LINE, 1.2, 12))
P.append(text(RX + 20, TOP + 32, "② 打分并取 top-n（式 8、式 11；示意，n 按比例缩小为 8）", 16, weight=800))
rng = random.Random(7)
nb = 40
sc = [rng.random() ** 3 * 0.5 for _ in range(nb)]
for j in (9, 10, 22):
    sc[j] = 0.8 + rng.random() * 0.15
sc[23] = 0.55
forced = {0, nb - 1, nb - 2}
rest = sorted((j for j in range(nb) if j not in forced), key=lambda j: -sc[j])[:5]
bw = (RW - 60) / nb
by0 = TOP + 250
for j, v in enumerate(sc):
    h = 20 + v * 150
    col = GREEN if j in forced else (BLUE if j in rest else "#D1D5DB")
    P.append(rect(RX + 30 + j * bw + 1, by0 - h, bw - 3, h, col, "none", 0, 2))
P.append(line(RX + 26, by0, RX + RW - 26, by0, INK, 1))
P.append(text(RX + 30, by0 + 20, "块 0（开头）", 11.5, fill=GREEN, weight=700))
P.append(text(RX + RW - 30, by0 + 20, "最近 2 块", 11.5, fill=GREEN, weight=700, anchor="end"))
P.append(ctext(RX + RW / 2, by0 + 20, "选择块编号 →", 11.5, fill=MUTED))
P.append(legend(RX + 24, TOP + 60, [(GREEN, GREEN, "固定选中：开头 1 块 + 最近 2 块"), (BLUE, BLUE, "按分数选中"), ("#D1D5DB", "#D1D5DB", "跳过")], 12.5, 18))
P.append(text(RX + 20, TOP + 300, "块分数 = 压缩分支 softmax(q^{T} K̃^{cmp}) 按式 9 加起来；不单独再算一遍打分", 12.5, fill=INK))

# ---------------- ③ GQA 共享 ----------------
y2 = TOP + 350
P.append(rect(60, y2, LW, 324, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, y2 + 32, "③ GQA 组内共享选择（式 10：组内各头的分数相加，再统一取 top-n）", 16, weight=800))
rng = random.Random(1)
heads, nbk, n = 8, 40, 5
common = [rng.random() for _ in range(nbk)]
per = [[0.5 * c + 0.5 * rng.random() for c in common] for _ in range(heads)]
tops = [set(sorted(range(nbk), key=lambda j: -s[j])[:n]) for s in per]
shared = set(sorted(range(nbk), key=lambda j: -sum(s[j] for s in per))[:n])
union = set().union(*tops)
c = 12.5
gx, gy = 196, y2 + 62
P.append(text(80, gy + 10, "各头各选", 13, weight=700))
for h in range(heads):
    for j in range(nbk):
        on = j in tops[h]
        P.append(rect(gx + j * c, gy + h * c, c - 1.5, c - 1.5, ORANGE if on else PANEL2, "none", 0, 1.5))
    P.append(text(gx - 8, gy + h * c + 10, f"头 {h + 1}", 10.5, fill=MUTED, anchor="end"))
uy = gy + heads * c + 10
for j in range(nbk):
    P.append(rect(gx + j * c, uy, c - 1.5, c - 1.5, ORANGE if j in union else PANEL2, "none", 0, 1.5))
P.append(text(gx - 8, uy + 10, "要读的并集", 10.5, fill=ORANGE, weight=700, anchor="end"))
P.append(text(gx + nbk * c + 12, uy + 10, f"{len(union)} 块", 13, fill=ORANGE, weight=800))
sy = uy + 34
P.append(text(80, sy + 10, "统一选（NSA）", 13, weight=700, fill=BLUE))
for j in range(nbk):
    P.append(rect(gx + j * c, sy, c - 1.5, c - 1.5, BLUE if j in shared else PANEL2, "none", 0, 1.5))
P.append(text(gx + nbk * c + 12, sy + 10, f"{len(shared)} 块", 13, fill=BLUE, weight=800))
P.append(text(80, sy + 44, ["示意：8 个头、每头选 5 块。论文一组 16 个头、每头 16 块，本文代码模拟：各选各的要读约 119 块，",
                            "统一选只读 16 块，差 7.4 倍。解码时瓶颈是读 KV，各选各的省了计算却没省访存（§2.1）"], 12.5, lh=1.5, fill=INK))

# ---------------- ④ 为什么按块 ----------------
P.append(rect(RX, y2, RW, 324, PANEL, LINE, 1.2, 12))
P.append(text(RX + 20, y2 + 32, "④ 为什么按块选，不按单个 token 选", 16, weight=800))
svg, yy = bullets(RX + 20, y2 + 64, ["硬件：GPU 读连续内存远快于按随机下标读；按块计算才能用上 Tensor Core，FlashAttention 也是按块设计的",
                                     "注意力本身成块：相邻 key 的重要性往往相近（§6.2、图 8，论文在自己的 27B 全注意力模型上可视化）"],
                 RW - 280, 13, 1.45, 10)
P.append(svg)
# schematic heatmap
hx, hy, hn, hc = RX + RW - 236, y2 + 60, 24, 8.6
rng = random.Random(11)
hot = [(4, 2, 4, 3), (10, 6, 6, 4), (15, 1, 5, 2), (18, 13, 5, 4), (12, 16, 3, 2)]
for r in range(hn):
    for cc in range(r + 1):
        v = 0.08 + 0.1 * rng.random()
        for (r0, c0, h, w_) in hot:
            if r0 <= r < r0 + h and c0 <= cc < c0 + w_:
                v = 0.65 + 0.3 * rng.random()
        if cc == r:
            v = max(v, 0.7)
        P.append(rect(hx + cc * hc, hy + r * hc, hc - 0.6, hc - 0.6, mix("#F1F5F9", BLUE, v), "none", 0, 0.5))
P.append(text(hx, hy + hn * hc + 18, "示意：高分区域成块聚集", 11.5, fill=MUTED))
P.append(text(RX + 20, y2 + 270, ["n=16 里固定含开头 1 块和最近 2 块；开头块的作用类似", "StreamingLLM 的注意力汇点（我的理解，论文没有解释）"], 12.5, fill=MUTED))
P.append(footer(2))
render("02-compress-select", "".join(P))
