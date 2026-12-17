"""07 · 效率（图 6、表 4）、前后脉络与局限"""
from lib import *

P = []
P.append(header("效率：序列越长越快；64k 时前向 9.0×、反向 6.0×，解码按读取量估计 11.6×",
                 "左：图 6（8 卡 A100，NSA Triton kernel 对比 Triton 版 FlashAttention-2，只测注意力）与表 4（解码每步读的 token 数）；右：脉络与局限",
                 7, "07 · 效率、脉络与局限"))
TOP = 176
LW = 900
L = ["8k", "16k", "32k", "64k"]

# ---------------- figure 6 ----------------
P.append(rect(60, TOP, LW, 330, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, TOP + 32, "训练 kernel 的加速（图 6，相对 FlashAttention-2）", 16, weight=800))
P.append(legend(80, TOP + 58, [(BLUE, BLUE, "前向（实测）"), (BLUE_L, BLUE, "反向（实测）"), ("#FFFFFF", ORANGE, "按 token 数算的理论上限（本文代码第 2 部分）")], 12.5, 18))
fwd, bwd, theo = [2.1, 3.8, 6.3, 9.0], [1.1, 2.0, 3.4, 6.0], [2.4, 4.1, 6.5, 9.2]
bx0, by0, ch = 140, TOP + 268, 176
Y = lambda v: by0 - v / 10 * ch
for v in (0, 3, 6, 9):
    P.append(line(bx0 - 10, Y(v), bx0 + 700, Y(v), LINE, 0.8, dash="2 3" if v else None))
    P.append(text(bx0 - 16, Y(v) + 4, f"{v}×", 11.5, fill=FAINT, anchor="end"))
gw = 170
for i in range(4):
    x = bx0 + 20 + i * gw
    for k, (vals, fill) in enumerate([(fwd, BLUE), (bwd, BLUE_L)]):
        v = vals[i]
        P.append(rect(x + k * 54, Y(v), 48, by0 - Y(v), fill, BLUE, 1.2, 3))
        if k == 0:
            P.append(ctext(x + 24, Y(v) + 16, f"{v}×", 12.5, fill="#FFFFFF", weight=800))
        else:
            P.append(ctext(x + 54 + 24, Y(v) - 10, f"{v}×", 12.5, fill=BLUE, weight=700))
    P.append(line(x - 6, Y(theo[i]), x + 108, Y(theo[i]), ORANGE, 2, dash="5 3"))
    P.append(text(x + 112, Y(theo[i]) + 4, f"{theo[i]}×", 11.5, fill=ORANGE, weight=700))
    P.append(ctext(x + 51, by0 + 18, L[i], 13, weight=700))
P.append(text(80, TOP + 318, "前向已接近理论上限，反向明显低于它（论文没有拆开讲原因）；8k 时反向几乎不快", 12.5, fill=INK))

# ---------------- table 4 ----------------
y2 = TOP + 348
P.append(rect(60, y2, LW, 326, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, y2 + 32, "解码每步要读的 KV token 数（表 4）", 16, weight=800))
P.append(text(80, y2 + 54, "NSA = (s − l) / d 个压缩 + n·l′ = 1024 个选择 + w = 512 个滑窗；解码访存受限，加速约等于读取量之比", 12.5, fill=MUTED))
rows = [(8192, 2048, "4×"), (16384, 2560, "6.4×"), (32768, 3584, "9.1×"), (65536, 5632, "11.6×")]
bw = 560
for i, (full, nsa, sp) in enumerate(rows):
    y = y2 + 76 + i * 60
    P.append(text(80, y + 26, f"{full // 1024}k", 14, weight=800))
    P.append(rect(140, y + 4, bw * full / 65536, 18, "#D1D5DB", "none", 0, 3))
    P.append(text(140 + bw * full / 65536 + 8, y + 18, f"全注意力 {full}", 12, fill=MUTED))
    P.append(rect(140, y + 26, max(bw * nsa / 65536, 2), 18, BLUE, "none", 0, 3))
    P.append(text(140 + bw * nsa / 65536 + 8, y + 40, f"NSA {nsa}", 12, fill=BLUE, weight=700))
    P.append(text(LW + 30, y + 32, sp, 22, weight=800, fill=BLUE, anchor="end"))
P.append(text(LW + 30, y2 + 70, "预期加速", 12, fill=MUTED, anchor="end"))
P.append(text(80, y2 + 316, "注意：这是按读取量估计的“Expected Speedup”，论文没有给实测解码延迟；KV cache 的存储量也没有减少", 12, fill=ORANGE, weight=700))

# ---------------- timeline ----------------
RX = 60 + LW + 18
RW = W - 60 - RX
P.append(rect(RX, TOP, RW, 330, "#FFFFFF", LINE, 1.2, 12))
P.append(text(RX + 20, TOP + 32, "前后脉络（括号内为本仓库编号）", 16, weight=800))
tl = [("2019", "MQA（94）", "所有头共享一份 KV", False),
      ("2022", "FlashAttention（14）", "按块读写 SRAM", False),
      ("2023", "GQA（44）", "分组共享 KV", False),
      ("2024", "Quest / InfLLM", "推理时按块选", False),
      ("2025-02", "NSA（119）", "压缩 + 选择 + 滑窗，预训练即稀疏", True),
      ("2025-09", "DeepSeek-V3.2 DSA（256）", "token 级选择，继续训练引入", False),
      ("2026", "DeepSeek-V4 / V4.1-Flash", "压缩注意力 + 滑窗（258、201）", False)]
yy = TOP + 66
P.append(line(RX + 96, yy - 6, RX + 96, yy + 6 * 38 + 6, LINE, 1.6))
for d, nm, desc, hl in tl:
    P.append(text(RX + 20, yy + 5, d, 12, fill=MUTED, family=MONO))
    P.append(circle(RX + 96, yy, 6, BLUE if hl else "#FFFFFF", BLUE if hl else FAINT, 1.6))
    P.append(text(RX + 112, yy + 5, nm, 13.5, fill=BLUE if hl else INK, weight=800))
    P.append(text(RX + 112, yy + 23, desc, 11.5, fill=MUTED))
    yy += 38

# ---------------- limits ----------------
P.append(rect(RX, y2, RW, 326, PANEL, LINE, 1.2, 12))
P.append(text(RX + 20, y2 + 32, "局限", 16, weight=800))
lims = [("论文显示", "只有一个模型规模（27B MoE / 3B 激活）、各训一次；l、d、l′、n、w、门控、独立 K/V 都没有单独消融"),
        ("论文显示", "效率只测了 A100 上的注意力 kernel；预训练 token 数前后不一致（260B / 270B）"),
        ("我的判断", "没有公开代码和模型；社区实现在压缩方式、K/V 共享上和论文不同，难以一一复现"),
        ("我的判断", "每个 query 固定 16 块，需要同时关注很多分散位置时预算可能不够；短序列收益很小")]
yy = y2 + 54
for t_, s in lims:
    P.append(chip(RX + 20, yy, 76, 26, t_, "#FFFFFF", LINE, MUTED, 11.5, 700))
    lines = wrap(s, RW - 130, 12.5)
    P.append(text(RX + 106, yy + 17, lines, 12.5, lh=1.35))
    yy += max(42, 17 * len(lines) + 18)
P.append(footer(7))
render("07-efficiency-and-legacy", "".join(P))
