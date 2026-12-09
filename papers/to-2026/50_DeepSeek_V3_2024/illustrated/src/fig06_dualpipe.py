"""06 · DualPipe 与跨节点通信（§3.1、§3.2，图 4–5，表 2）+ 推理部署（§3.4）"""
from lib import *

P = []
P.append(header("DualPipe 与跨节点通信：把 all-to-all 藏进计算里，训练不用张量并行",
                "橙 = 训练系统与部署；浅橙 = 前向，深橙 = 反向（对输入），中橙 = 反向（对权重），灰 = 通信。中上时间线按论文图 4 重画，块宽是示意",
                6, "系统 B · §3.1 · §3.2 · §3.4 · 图 4 · 表 2"))

# ================= row 1 left: cluster =================
y1, h1 = 172, 300
P.append(rect(60, y1, 400, h1, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, y1 + 32, "① 集群与并行（§3.1、§3.2）", 16, weight=700))
items = [("2048 张 H800", "每节点 8 卡"), ("节点内 NVLink", "160 GB/s"), ("节点间 IB", "50 GB/s（NVLink ≈ 3.2 倍）"),
         ("流水线并行 PP", "16 路"), ("专家并行 EP", "64 路，跨 8 个节点"), ("数据并行", "ZeRO-1"), ("张量并行 TP", "不用（靠省显存）")]
for j, (k, v) in enumerate(items):
    y = y1 + 66 + j * 27
    P.append(text(80, y, k, 13.5, weight=700))
    P.append(text(230, y, v, 13.5, fill=ORANGE if j >= 3 else INK))
P.append(rect(78, y1 + 254, 364, 34, ORANGE_LL, ORANGE, 1.2, 8))
P.append(ctext(260, y1 + 271, "跨节点 EP 让 计算 : 通信 ≈ 1 : 1", 14, weight=800, fill=ORANGE))

# ================= row 1 right: chunk overlap (Fig 4) =================
tx, tw = 480, W - 60 - 480
P.append(rect(tx, y1, tw, h1, "#FFFFFF", LINE, 1.2, 12))
P.append(text(tx + 20, y1 + 32, "② 一对前向 + 反向 chunk 怎样重叠（图 4）", 16, weight=700))
F_ = (ORANGE_LL, ORANGE, ORANGE)
B_ = (ORANGE, ORANGE, "#FFFFFF")
W_ = (mix(ORANGE_L, ORANGE, 0.45), ORANGE, "#FFFFFF")
C_ = (PANEL2, MUTED, INK)
comp = [("MLP(B)▲", 1.3, B_), ("MLP(W)▲", 1.0, W_), ("MLP(F)△", 1.0, F_), ("ATTN(B)▲", 1.3, B_), ("ATTN(W)▲", 1.0, W_), ("ATTN(F)△", 1.0, F_)]
comm = [("DISPATCH(F)△", 1.35, C_), ("DISPATCH(B)▲", 1.35, C_), ("COMBINE(F)△", 1.4, C_), ("PP", 0.6, C_), ("COMBINE(B)▲", 1.9, C_)]
lab_w = 70
x0 = tx + 20 + lab_w
span = tw - 40 - lab_w
for row, (lab, blocks) in enumerate([("计算", comp), ("通信", comm)]):
    y = y1 + 56 + row * 48
    P.append(text(tx + 20, y + 26, lab, 14, weight=700))
    tot = sum(b[1] for b in blocks)
    x = x0
    for name, wr, (fl, st, col) in blocks:
        w = span * wr / tot
        P.append(rect(x + 1, y, w - 2, 38, fl, st, 1.2, 5, dash="4 3" if name == "PP" else None))
        P.append(ctext(x + w / 2, y + 19, name, 12.5, weight=700, fill=col, family=MONO))
        x += w
P.append(arrow(x0, y1 + 160, x0 + span, y1 + 160, MUTED, 1.2))
P.append(text(x0 + span, y1 + 178, "时间", 12, fill=MUTED, anchor="end"))
P.append(text(x0, y1 + 178, "△ 前向 chunk　▲ 反向 chunk（B = 对输入，W = 对权重）", 12, fill=MUTED))
notes = ["每个 chunk 拆成 4 段：attention、all-to-all dispatch、MLP、all-to-all combine；反向的 attention 和 MLP 再拆成",
         "“对输入”“对权重”两部分（同 ZeroBubble）；重排这些段，并手动调节 SM 在通信与计算之间的分配比例，",
         "all-to-all 和 PP 通信都能被完全隐藏。完整调度是**双向**的：micro-batch 同时从流水线两端送入（图 5）。",
         "只要保持计算 : 通信比不变，模型再放大也能继续用跨节点的细粒度专家，all-to-all 开销接近于零。"]
for j, n in enumerate(notes):
    P.append(text(tx + 20, y1 + 206 + j * 24, n, 13.5))

# ================= row 2 =================
y2, h2 = 490, 362
# bubble table
bw = 520
P.append(rect(60, y2, bw, h2, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, y2 + 32, "③ 气泡与显存（表 2）", 16, weight=700))
cols = [80, 190, 420, 500]
hdr = ["方法", "气泡", "参数", "激活"]
for x, h in zip(cols, hdr):
    P.append(text(x, y2 + 66, h, 13.5, weight=700, fill=MUTED))
rows = [("1F1B", "(PP − 1)(F + B)", "1×", "PP"), ("ZB1P", "(PP − 1)(F + B − 2W)", "1×", "PP"),
        ("DualPipe", "(PP/2 − 1)(F&B + B − 3W)", "2×", "PP + 1")]
for j, r in enumerate(rows):
    y = y2 + 100 + j * 36
    ours = j == 2
    if ours:
        P.append(rect(70, y - 24, bw - 20, 36, ORANGE_LL, ORANGE, 1.2, 6))
    for k, v in enumerate(r):
        P.append(text(cols[k], y, v, 13.5 if k == 1 else 14, family=MATH if k == 1 else FONT,
                      weight=700 if (ours or k == 0) else 400, fill=ORANGE if ours else (INK if k == 0 else MUTED)))
P.append(text(80, y2 + 222, ["F / B / W：前向、完整反向、“对权重”反向 chunk 的耗时；", "F&B：一对互相重叠的前向与反向 chunk 的耗时"], 12, fill=MUTED, lh=1.5))
P.append(text(80, y2 + 278, ["气泡更少；峰值激活只多 1/PP。参数要存 2 份，", "但 EP 很大，显存增加不明显。只要求 stage 数和", "micro-batch 数能被 2 整除；两者都不随 micro-batch 增多而增长"], 13, lh=1.5))

# all-to-all kernels
ax, aw = 600, 470
P.append(rect(ax, y2, aw, h2, "#FFFFFF", LINE, 1.2, 12))
P.append(text(ax + 20, y2 + 32, "④ 跨节点 all-to-all 内核（§3.2.2）", 16, weight=700))
def node(x, y, label, hi=()):
    out = [rect(x, y, 170, 70, PANEL, LINE, 1.2, 8), text(x + 10, y + 18, label, 12, weight=700, fill=MUTED)]
    for g in range(8):
        gx = x + 10 + g * 19.5
        f = ORANGE if g in hi else "#FFFFFF"
        out.append(rect(gx, y + 30, 16, 28, f, ORANGE if g in hi else LINE, 1.1, 3))
    return "".join(out)
nA, nB = (ax + 24, y2 + 68), (ax + aw - 194, y2 + 68)
P.append(node(*nA, "源节点", hi=(3,)))
P.append(node(*nB, "目标节点", hi=(3, 6)))
gA = nA[0] + 10 + 3 * 19.5 + 8
gB3 = nB[0] + 10 + 3 * 19.5 + 8
gB6 = nB[0] + 10 + 6 * 19.5 + 8
P.append(path(f"M{gA},{nA[1] + 58} C{gA},{nA[1] + 104} {gB3},{nB[1] + 104} {gB3},{nB[1] + 60}", ORANGE, 2, arrow=True))
P.append(text((gA + gB3) / 2, nA[1] + 106, "① IB：先发到目标节点上同一槽位的 GPU", 12.5, weight=700, fill=ORANGE, anchor="middle"))
P.append(path(f"M{gB3},{nB[1] + 28} C{gB3},{nB[1] + 10} {gB6},{nB[1] + 10} {gB6},{nB[1] + 28}", INK, 1.8, arrow=True))
P.append(text(gB6 + 4, nB[1] - 6, "② NVLink 转发到专家所在 GPU", 12, fill=INK, anchor="end"))
al = ["每个 token 最多发往 **4 个节点**，减少 IB 流量；IB 与 NVLink 完全重叠",
      "每节点平均可选 3.2 个专家而不增加 NVLink 开销 →",
      "同样通信成本下最多可选 13 个专家（4 × 3.2）；实际选 8 个",
      "只用 **20 个 SM**（H800 共 132 个），分成 10 个通信通道",
      "warp 专门化：dispatch 分 IB 发送 / IB→NVLink 转发 / NVLink 接收",
      "定制 PTX 指令 + 自动调 chunk 大小，减少 L2 占用与干扰"]
for j, s in enumerate(al):
    P.append(text(ax + 20, y2 + 204 + j * 25, s, 13))

# deployment
dx, dw = 1090, W - 60 - 1090
P.append(rect(dx, y2, dw, h2, ORANGE_LL, ORANGE, 1.4, 12))
P.append(text(dx + 20, y2 + 32, "⑤ 推理部署：prefill / decode 分开（§3.4）", 16, weight=700, fill=ORANGE))
dep = [("Prefill：最小单元 4 节点 / 32 卡", ["注意力 TP4 + SP + DP8；MoE EP32", "32 个冗余专家：每卡 8 个 + 1 个冗余",
                                           "两个 micro-batch 交替，藏住通信"]),
       ("Decode：最小单元 40 节点 / 320 卡", ["注意力 TP4 + SP + DP80；MoE EP320", "每卡 1 个专家；64 卡放冗余与共享专家",
                                            "IB 点对点直传 + IBGDA，压低延迟"])]
for j, (t, ls) in enumerate(dep):
    y = y2 + 56 + j * 150
    P.append(rect(dx + 16, y, dw - 32, 136, "#FFFFFF", ORANGE, 1.2, 10))
    P.append(text(dx + 32, y + 28, t, 14.5, weight=800))
    for k, l in enumerate(ls):
        P.append(text(dx + 32, y + 60 + k * 26, l, 13))

P.append(footer(6))
render("06-dualpipe-communication", "".join(P))
