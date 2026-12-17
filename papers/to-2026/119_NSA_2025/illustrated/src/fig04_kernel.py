"""04 · Kernel：算术强度（§3.1）、FlashAttention 与 NSA 的 query 分组对比、图 3 的三层循环"""
import random
from lib import *

P = []
P.append(header("Kernel：按 GQA 组读 query，一次读进的 KV 块让 16 个头一起用",
                 "§3.1、§3.4、图 3：压缩和滑窗直接用 FlashAttention-2；选择分支要专门的 Triton kernel，难点在“谁和谁一起算”",
                 4, "04 · 硬件对齐的 kernel"))
TOP = 176

# ---------------- ① arithmetic intensity ----------------
AW = 480
P.append(rect(60, TOP, AW, 300, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, TOP + 32, "① 算术强度 = 计算量 / 访存量（§3.1）", 16, weight=800))
P.append(text(80, TOP + 58, "每块 GPU 有个临界值（峰值算力 / 显存带宽）", 12.5, fill=MUTED))
ax, ay, aw = 100, TOP + 210, AW - 90
P.append(line(ax, ay, ax + aw, ay, INK, 1.2))
cx = ax + aw * 0.55
P.append(line(cx, ay - 120, cx, ay + 6, ORANGE, 1.6, dash="5 4"))
P.append(ctext(cx, ay - 130, "临界算术强度", 12, fill=ORANGE, weight=700))
P.append(ctext(ax + aw * 0.27, ay + 22, "访存受限", 12.5, fill=MUTED))
P.append(ctext(ax + aw * 0.8, ay + 22, "计算受限", 12.5, fill=MUTED))
P.append(text(ax + aw, ay + 40, "算术强度 →", 11.5, fill=MUTED, anchor="end"))
P.append(circle(ax + aw * 0.12, ay - 30, 8, BLUE, BLUE, 1))
P.append(text(ax - 6, ay - 98, ["解码：一步一个 token，", "却要读完整 KV cache"], 12, weight=700, lh=1.35))
P.append(circle(ax + aw * 0.86, ay - 70, 8, BLUE, BLUE, 1))
P.append(ctext(ax + aw * 0.86, ay - 104, ["训练 / 预填充", "批量矩阵乘法"], 12, weight=700, lh=1.35))
P.append(text(80, TOP + 270, ["解码要省**读取量**，训练和预填充要省**计算量**；", "NSA 两头都要省，所以三个阶段都要有 kernel"], 12.5, lh=1.45))

# ---------------- ② grouping comparison ----------------
GX = 60 + AW + 18
GW = W - 60 - GX
P.append(rect(GX, TOP, GW, 300, "#FFFFFF", LINE, 1.2, 12))
P.append(text(GX + 20, TOP + 32, "② query 怎样分组（示意：每格一个 KV 块，橙 = 这一行要读的块）", 16, weight=800))
nb, c = 22, 15
rng = random.Random(5)


def grid(x, y, rows, labels, title, union_label, col):
    out = [text(x, y - 14, title, 14, weight=800, fill=col)]
    union = set()
    for r, sel in enumerate(rows):
        for j in range(nb):
            on = j in sel
            out.append(rect(x + 70 + j * c, y + r * c, c - 2, c - 2, ORANGE if on else PANEL2, "none", 0, 2))
        out.append(text(x + 62, y + r * c + 11, labels[r], 11, fill=MUTED, anchor="end"))
        union |= sel
    uy = y + len(rows) * c + 8
    for j in range(nb):
        out.append(rect(x + 70 + j * c, uy, c - 2, c - 2, col if j in union else PANEL2, "none", 0, 2))
    out.append(text(x + 62, uy + 11, "读进 SRAM", 11, fill=col, weight=700, anchor="end"))
    out.append(text(x + 70 + nb * c + 8, uy + 11, union_label.format(len(union)), 12.5, fill=col, weight=800))
    return "".join(out)


fa_rows = [set(rng.sample(range(nb), 4)) for _ in range(6)]
nsa_rows = [set([2, 7, 8, 15])] * 6
P.append(grid(GX + 24, TOP + 84, fa_rows, [f"q_{{t+{i}}}" for i in range(6)], "FlashAttention 式：连续位置的 query 一组", "{} 块", INK))
P.append(grid(GX + 24 + GW / 2, TOP + 84, nsa_rows, [f"头 {i + 1}" for i in range(6)], "NSA：同一位置、同一 GQA 组的头一组", "{} 块", BLUE))
P.append(text(GX + 24, TOP + 232, wrap("稀疏选择下，相邻位置的 query 选的块各不相同，按连续位置分组要读的块是并集，访存零散；同一位置、同一 GQA 组的头按式 10 共用一组块，一个块读进来，16 个头一起算。", GW - 48, 12.5), 12.5, lh=1.5))

# ---------------- ③ figure 3 loops ----------------
y2 = TOP + 318
LW = 1000
P.append(rect(60, y2, LW, 356, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, y2 + 32, "③ 选择注意力的 kernel（图 3；绿 = SRAM，蓝 = HBM，沿用论文配色）", 16, weight=800))
hx, hy = 90, y2 + 70
P.append(rect(hx, hy, 200, 250, BLUE_LL, BLUE, 1.4, 10))
P.append(ctext(hx + 100, hy + 20, "HBM（显存）", 13.5, fill=BLUE, weight=800))
P.append(box(hx + 20, hy + 40, 160, 40, "Q：[t, 64 头, d_{k}]", 12.5, "#FFFFFF", BLUE, 1.2, 6, INK, 600))
P.append(box(hx + 20, hy + 92, 160, 40, "K / V：按 64 token 分块", 12.5, "#FFFFFF", BLUE, 1.2, 6, INK, 600))
P.append(box(hx + 20, hy + 144, 160, 40, "块下标 I_{t}（组内共享）", 12.5, "#FFFFFF", BLUE, 1.2, 6, INK, 600))
P.append(box(hx + 20, hy + 196, 160, 40, "输出 O", 12.5, "#FFFFFF", BLUE, 1.2, 6, INK, 600))
sx = hx + 300
P.append(rect(sx, hy, 360, 250, GREEN_LL, GREEN, 1.4, 10))
P.append(ctext(sx + 180, hy + 20, "SRAM（片上）", 13.5, fill=GREEN, weight=800))
P.append(box(sx + 20, hy + 40, 320, 40, "Q 块：[h = 16, d_{k}]，一个 GQA 组的全部头", 12.5, "#FFFFFF", GREEN, 1.2, 6, INK, 600))
P.append(box(sx + 20, hy + 104, 150, 54, "K：[B_{k}, d_{k}]", 12.5, "#FFFFFF", GREEN, 1.2, 6, INK, 600, sub="B_{k} 整除 l′", sub_size=11))
P.append(box(sx + 190, hy + 104, 150, 54, "V：[B_{k}, d_{v}]", 12.5, "#FFFFFF", GREEN, 1.2, 6, INK, 600, sub="连续读取", sub_size=11))
P.append(box(sx + 20, hy + 176, 320, 54, "在 SRAM 上算 softmax(QK^{T})V，在线累加", 12.5, "#FFFFFF", GREEN, 1.2, 6, INK, 600, sub="内循环：依次读 I_{t} 指向的 n 个块", sub_size=11))
P.append(arrow(hx + 182, hy + 60, sx + 18, hy + 60, INK, 1.4))
P.append(arrow(hx + 182, hy + 112, sx + 18, hy + 128, INK, 1.4))
P.append(arrow(hx + 182, hy + 164, sx + 18, hy + 150, INK, 1.4, dash="4 3"))
P.append(arrow(sx + 18, hy + 214, hx + 182, hy + 216, INK, 1.4))
lx = sx + 390
items = [("外循环（Triton grid）", "每个 (位置 t, GQA 组) 一个程序；各程序内循环长度都正比于 n，负载均衡，直接交给 grid 调度"),
         ("组为中心加载", "把这一组 16 个头的 query 和共享的块下标 I_{t} 读进 SRAM"),
         ("共享读取 KV", "内循环按 I_{t} 读连续的 KV 块；一个块读一次，16 个头都用")]
yy = hy + 10
for a, b in items:
    P.append(text(lx, yy + 14, a, 13.5, weight=800, fill=INK))
    lines = wrap(b, LW - (lx - 60) - 30, 12.5)
    P.append(text(lx, yy + 36, lines, 12.5, fill=MUTED, lh=1.4))
    yy += 30 + 17.5 * len(lines) + 18

# ---------------- ④ notes ----------------
NX = 60 + LW + 18
NW = W - 60 - NX
P.append(rect(NX, y2, NW, 356, PANEL, LINE, 1.2, 12))
P.append(text(NX + 20, y2 + 32, "几点说明", 16, weight=800))
svg, _ = bullets(NX + 20, y2 + 64, [
    "论文只为 GQA / MQA 设计 kernel：MHA 解码本来就慢，论文不考虑",
    "压缩分支和滑窗分支是规整的注意力，直接用 FlashAttention-2",
    "论文配置 64 头 / 4 组 = 每组 16 头。社区实现 fla-org 要求组内头数是 16 的倍数；我的理解是 Tensor Core 的矩阵乘法有一维至少要 16，组内的头正好填满这一维",
    "论文说这样设计达到了“接近最优的算术强度”，但没有给出具体的利用率数字",
], NW - 40, 12.5, 1.45, 10)
P.append(svg)
P.append(footer(4))
render("04-kernel", "".join(P))
