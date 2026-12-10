"""03 · 层次 softmax：Huffman 树，路径上的二分类连乘（1301 §2.1；1310 §2.1 式 3）"""
import heapq
from lib import *

P = []
P.append(header("层次 softmax：把“在 W 个词里选一个”拆成 log W 次左右二选一",
                "左：用 7 个词、示意词频建出的 Huffman 树（自己算）；橙色是到目标词 cat 的路径。右：式 3 与它为什么省",
                3, "核心机制 B · 1310 §2.1"))

# ---------- build a Huffman tree from toy counts ----------
counts = [("the", 32), ("of", 20), ("cat", 13), ("sat", 11), ("on", 9), ("mat", 6), ("zebra", 3)]
heap = [(c, i, {"w": w, "c": c}) for i, (w, c) in enumerate(counts)]
heapq.heapify(heap)
k = len(heap)
while len(heap) > 1:
    c1, _, a = heapq.heappop(heap)
    c2, _, b = heapq.heappop(heap)
    k += 1
    # put the heavier child on the left so frequent words sit to the left
    heapq.heappush(heap, (c1 + c2, k, {"c": c1 + c2, "l": b, "r": a}))
root = heap[0][2]

leaves = []


def walk(n, depth, code):
    n["d"] = depth
    n["code"] = code
    if "w" in n:
        n["xi"] = len(leaves)
        leaves.append(n)
        return
    walk(n["l"], depth + 1, code + "L")
    walk(n["r"], depth + 1, code + "R")
    n["xi"] = (n["l"]["xi"] + n["r"]["xi"]) / 2


walk(root, 0, "")
maxd = max(l["d"] for l in leaves)

tx, ty, tw, th = 60, 172, 860, 520
P.append(rect(tx, ty, tw, th, "#FFFFFF", LINE, 1.2, 12))
P.append(text(tx + 22, ty + 34, "Huffman 树：高频词离根近，低频词离根远（示意词频）", 17, weight=800))
X0, XS = tx + 80, (tw - 160) / (len(leaves) - 1)
Y0, YS = ty + 86, (th - 190) / maxd
target = "cat"
tcode = next(l["code"] for l in leaves if l["w"] == target)


def pos(n):
    return X0 + n["xi"] * XS, Y0 + n["d"] * YS


inner_on_path = []


def draw(n):
    x, y = pos(n)
    if "w" in n:
        return
    for side, ch in (("L", n["l"]), ("R", n["r"])):
        cx, cy = pos(ch)
        on = tcode.startswith(n["code"] + side)
        P.append(line(x, y + 16, cx, cy - (20 if "w" in ch else 16), ORANGE if on else FAINT, 3 if on else 1.5))
        if on:
            mx, my = (x + cx) / 2, (y + cy) / 2
            lab = "+1" if side == "L" else "−1"
            P.append(text(mx + (-30 if side == "L" else 12), my, lab, 14, fill=ORANGE, weight=800))
        draw(ch)


draw(root)


def nodes(n):
    x, y = pos(n)
    if "w" in n:
        on = n["w"] == target
        w_ = 78
        P.append(rect(x - w_ / 2, y - 20, w_, 40, ORANGE_LL if on else BLUE_LL, ORANGE if on else BLUE, 1.8 if on else 1.2, 8))
        P.append(ctext(x, y, n["w"], 16, fill=ORANGE if on else BLUE, weight=700, family=MONO))
        P.append(ctext(x, y + 36, f"频次 {n['c']}", 12, fill=MUTED))
        P.append(ctext(x, y + 54, f"{len(n['code'])} 步", 12.5, fill=INK, weight=700))
        return
    on = tcode.startswith(n["code"])
    P.append(circle(x, y, 16, ORANGE_L if on else PANEL2, ORANGE if on else INK, 1.8 if on else 1.2))
    if on:
        inner_on_path.append(n)
        P.append(ctext(x, y, f"n{len(inner_on_path)}", 12.5, fill=ORANGE, weight=800))
    nodes(n["l"])
    nodes(n["r"])


nodes(root)
avg = sum(l["c"] * len(l["code"]) for l in leaves) / sum(l["c"] for l in leaves)
P.append(text(tx + 22, ty + th - 22,
              f"每个内部节点 n 有一个向量 v′_{{n}}；按词频加权的平均路径长 {avg:.2f} 步，平衡二叉树要 log₂7 ≈ 2.81 步（自己算）",
              13.5, fill=MUTED))

# ---------- right: formula ----------
rx = tx + tw + 20
rw = W - 60 - rx
P.append(rect(rx, ty, rw, 250, ORANGE_LL, ORANGE, 1.4, 12))
P.append(text(rx + 22, ty + 34, "式 3：路径上每个节点做一次 sigmoid 二分类", 16, weight=800, fill=ORANGE))
P.append(text(rx + 22, ty + 84, "p(w | w_{I}) = ∏_{j=1}^{L(w)−1} σ( [[n(w,j+1) = ch(n(w,j))]] · v′_{n(w,j)}^{⊤} v_{wI} )", 17, family=MATH))
P.append(text(rx + 22, ty + 124, ["· [[·]] 往指定孩子 ch(n) 走取 +1，往另一边走取 −1",
                                  "· σ(x) + σ(−x) = 1，所以两边概率自动相加为 1，",
                                  "　 全部叶子的概率之和也是 1，不需要再归一化",
                                  f"· 例：p(cat | w_{{I}}) = " + " · ".join(
                                      f"σ({'+' if tcode[i] == 'L' else '−'}v′_{{n{i+1}}}·v_{{wI}})" for i in range(len(tcode)))],
                         14.5, lh=1.6))

y2 = ty + 270
P.append(rect(rx, y2, rw, 250, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 22, y2 + 34, "省在哪里", 16, weight=800))
facts = [("代价", "正比于路径长 L(w_{O})，平均不超过 log W；W = 100 万时约 20 次点积"),
         ("Huffman", "高频词编码短，平均约 log₂(unigram perplexity) 次；百万词表约快 2 倍"),
         ("参数", "每个词只有一个向量 v_{w}，每个内部节点一个 v′_{n}；没有逐词的输出向量"),
         ("效果", "1310 表 1：不降采样 47%，低于 NEG-5 的 59%；加 10⁻⁵ 降采样后升到 55%")]
for i, (a, b) in enumerate(facts):
    P.append(text(rx + 22, y2 + 74 + i * 44, a, 14.5, weight=700, fill=ORANGE))
    P.append(text(rx + 110, y2 + 74 + i * 44, b, 14))

# ---------- bottom: compare ----------
by = 726
P.append(text(60, by, "每个训练样本、每个输出词要算多少次点积（W = 10⁶ 的数量级对比）", 16, weight=700))
bars = [("完整 softmax", 1e6, "W = 1,000,000 次", MUTED),
        ("平衡二叉树", 20, "log₂W ≈ 20 次", BLUE),
        ("Huffman 树", 10, "约 10 次（1301 §2.1：百万词表比平衡树约快 2 倍）", ORANGE)]
import math as _m
for i, (n, v, lab, col) in enumerate(bars):
    y = by + 16 + i * 38
    P.append(text(60, y + 22, n, 15, weight=700))
    wbar = (W - 120 - 170 - 420) * _m.log10(v) / 6
    P.append(rect(230, y + 6, max(wbar, 6), 24, col, "none", 0, 4))
    P.append(text(230 + max(wbar, 6) + 12, y + 24, lab, 14, fill=col if col != MUTED else INK, weight=600))
P.append(text(W - 60, by, "横轴为对数刻度", 12.5, fill=FAINT, anchor="end"))

P.append(footer(3))
render("03-hierarchical-softmax", "".join(P))
