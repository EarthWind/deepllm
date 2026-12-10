"""02 · DSA 原型（§2.1，式 1–2，图 2 绿色部分）：lightning indexer 打分 → top-k 选 KV → 在 MLA 的 MQA 模式下做核心注意力"""
from lib import *

P = []
P.append(header("DSA：先用便宜的 indexer 打分，再只对 top-k 个 KV 做注意力",
                "蓝 = DSA 新增部分（indexer、top-k 选择、被选中的 KV）；灰 = 被跳过的 token；黑 = 沿用的 MLA 主注意力",
                2, "核心机制 A · §2.1"))

# ================= left: schematic =================
lx, ly, lw, lh = 60, 178, 960, 660
P.append(rect(lx, ly, lw, lh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 22, ly + 34, "① 一个 query token h_{t} 的一步（对应论文图 2 的绿色部分）", 17, weight=700))
P.append(text(lx + 22, ly + 58, "示意：前文 20 个 token 里选 6 个；V3.2 实际是每个 query 选 k = 2048 个 KV 条目", 13, fill=MUTED))

N = 20
sel = {2, 5, 9, 13, 16, 19}          # toy top-k (includes the query token itself)
scores = [0.22, 0.35, 0.80, 0.18, 0.30, 0.72, 0.12, 0.40, 0.28, 0.86, 0.20, 0.33, 0.15,
          0.68, 0.25, 0.38, 0.75, 0.10, 0.31, 0.90]
cx0, cw_, cg = 190, 30, 6
def cx(i):
    return cx0 + i * (cw_ + cg)
right = cx(N - 1) + cw_

lab_x = lx + 22
# row 1: tokens h_s
r1 = ly + 82
P.append(text(lab_x, r1 + 23, "前文 h_{s}", 14, weight=700))
for i in range(N):
    q = (i == N - 1)
    P.append(rect(cx(i), r1, cw_, 34, INK if q else PANEL2, INK if q else LINE, 1.2, 5))
    P.append(ctext(cx(i) + cw_ / 2, r1 + 17, "t" if q else str(i + 1), 12, fill="#FFFFFF" if q else MUTED, weight=600))
P.append(text(right + 8, r1 + 23, "← 当前 query", 12.5, fill=INK, weight=600))

# row 2: indexer band
r2 = ly + 140
P.append(arrow((cx0 + right) / 2, r1 + 38, (cx0 + right) / 2, r2 - 2, BLUE, 1.6))
P.append(rect(cx0, r2, right - cx0, 54, BLUE_LL, BLUE, 1.8, 10))
P.append(text(cx0 + 16, r2 + 23, "Lightning Indexer", 16, weight=800, fill=BLUE))
P.append(text(cx0 + 16, r2 + 44, "q^{I}_{t,j}、w^{I}_{t,j} 来自 h_{t}；k^{I}_{s} 来自 h_{s}；H^{I} 个头，ReLU，FP8", 13, fill=INK))
P.append(text(right - 16, r2 + 34, "对每个 s 打一个分", 13.5, fill=BLUE, weight=700, anchor="end"))
P.append(text(lab_x, r2 + 32, "打分", 14, weight=700, fill=BLUE))

# row 3: score bars
base = ly + 316
P.append(text(lab_x, base - 28, "I_{t,s}", 15, weight=700, family=MATH, fill=BLUE))
for i in range(N):
    hgt = 90 * scores[i]
    c = BLUE if i in sel else "#CBD5E1"
    P.append(rect(cx(i) + 5, base - hgt, cw_ - 10, hgt, c, c, 1, 2))
P.append(line(cx0 - 4, base, right + 4, base, MUTED, 1.2))
P.append(line(cx0 - 4, base - 90 * 0.66, right + 4, base - 90 * 0.66, BLUE, 1.2, dash="5 4"))
P.append(text(right + 8, base - 90 * 0.66 + 5, "第 k 高", 12.5, fill=BLUE, weight=600))

# row 4: top-k selector
r4 = ly + 340
P.append(f'<path d="M{cx0 - 8},{r4} L{right + 8},{r4} L{right - 22},{r4 + 42} L{cx0 + 22},{r4 + 42} Z" '
         f'fill="{BLUE}" stroke="{BLUE}" stroke-width="1.5"/>')
P.append(ctext((cx0 + right) / 2, r4 + 21, "Top-k Selector：只留分数最高的 k 个位置", 16, fill="#FFFFFF", weight=700))
P.append(text(lab_x, r4 + 27, "选择", 14, weight=700, fill=BLUE))

# row 5: latent KV entries
r5 = ly + 418
P.append(text(lab_x, r5 + 15, "KV 条目 c_{s}", 14, weight=700))
P.append(text(lab_x, r5 + 35, "= [c^{KV}_{s}; k^{R}_{s}]", 12, fill=MUTED, family=MATH))
for i in range(N):
    if i in sel:
        P.append(rect(cx(i), r5, cw_, 40, BLUE_L, BLUE, 1.6, 5))
        P.append(path(f"M{cx(i) + cw_ / 2},{r4 + 44} L{cx(i) + cw_ / 2},{r5 - 2}", BLUE, 1.4, arrow=True))
    else:
        P.append(rect(cx(i), r5, cw_, 40, "#FFFFFF", LINE, 1.2, 5, dash="3 3"))
P.append(text(right + 8, r5 + 25, "虚线 = 跳过", 12.5, fill=MUTED))

# row 6: MQA core attention
r6 = ly + 510
for i in sel:
    P.append(path(f"M{cx(i) + cw_ / 2},{r5 + 42} L{cx(i) + cw_ / 2},{r6 - 2}", BLUE, 1.4, arrow=True))
P.append(rect(cx0, r6, right - cx0, 58, PANEL, INK, 1.6, 10))
P.append(text(cx0 + 16, r6 + 25, "Multi-Query Attention（核心注意力，沿用 MLA）", 16, weight=800))
P.append(text(cx0 + 16, r6 + 47, "h_{t} 的全部 query 头 {[q^{A}_{t,i}; q^{R}_{t,i}]} 共享这 k 个 latent 条目", 13, fill=INK))
P.append(text(lab_x, r6 + 34, "注意力", 14, weight=700))

# row 7: output
r7 = ly + 600
P.append(arrow((cx0 + right) / 2, r6 + 60, (cx0 + right) / 2, r7 - 2, INK, 1.6))
P.append(rect((cx0 + right) / 2 - 140, r7, 280, 40, "#FFFFFF", INK, 1.6, 20))
P.append(ctext((cx0 + right) / 2, r7 + 20, "输出 u_{t}", 16, weight=700))

# ================= right: formulas & reasons =================
rx, rw = 1040, 500
# card A: formulas
P.append(rect(rx, 178, rw, 236, BLUE_LL, BLUE, 1.4, 12))
P.append(text(rx + 22, 212, "② 两个式子", 17, weight=700, fill=BLUE))
P.append(text(rx + 22, 246, "式 (1)  index score", 13.5, fill=MUTED, weight=600))
P.append(text(rx + 22, 276, "I_{t,s} = Σ_{j} w^{I}_{t,j} · ReLU(q^{I}_{t,j} · k^{I}_{s})", 17, family=MATH, weight=700))
P.append(text(rx + 22, 300, "j 遍历 H^{I} 个 indexer 头；w^{I}_{t,j} 是每头的标量权重", 12.5, fill=MUTED))
P.append(text(rx + 22, 330, "式 (2)  只在选中的条目上做注意力", 13.5, fill=MUTED, weight=600))
P.append(text(rx + 22, 358, "u_{t} = Attn( h_{t}, { c_{s} | I_{t,s} ∈ Top-k(I_{t,:}) } )", 17, family=MATH, weight=700))
P.append(text(rx + 22, 390, "indexer 只决定“看谁”，真正的注意力仍由主模型计算", 13.5, fill=INK))

# card B: why indexer is cheap
P.append(rect(rx, 428, rw, 168, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 22, 460, "③ indexer 为什么便宜", 17, weight=700))
for j, it in enumerate(["头数 H^{I} 很少，每头只算一个点积再加权",
                        "激活用 ReLU（论文：出于吞吐考虑）",
                        "可以用 FP8 实现",
                        "它本身仍是 O(L²)，但比 MLA 的计算量小得多（§2.3）"]):
    P.append(text(rx + 22, 492 + j * 26, "· " + it, 14))

# card C: MQA mode
P.append(rect(rx, 610, rw, 228, PANEL, LINE, 1.2, 12))
P.append(text(rx + 22, 642, "④ 为什么放在 MLA 的 MQA 模式下", 17, weight=700))
for j, it in enumerate(["要从 V3.1-Terminus 继续训练，所以基于 MLA 实现；",
                        "kernel 层面，每个 KV 条目必须被多个 query 共享",
                        "  才算得快（引 NSA, Yuan et al. 2025）；",
                        "MQA 模式里，每个 latent 向量（MLA 的 KV 条目）",
                        "  被该 token 的所有 query 头共享，正好满足；",
                        "附录 A：V3.1-Terminus 训练 / prefill 用 MHA 模式，",
                        "  decode 用 MQA 模式。"]):
    P.append(text(rx + 22, 674 + j * 24, it, 13.5))

P.append(footer(2))
render("02-dsa-indexer", "".join(P))
