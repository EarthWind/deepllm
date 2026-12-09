"""05 · FP8 混合精度训练（§3.3，图 6、图 7，附录 B）"""
from lib import *

P = []
P.append(header("FP8 混合精度训练：GEMM 走 FP8，细粒度缩放 + 定期提升到 FP32 累加",
                "橙 = FP8 计算 / 存储 / 通信；灰 = 保持 BF16 / FP32 的部分。左图按论文图 6 简化（只画 Linear 算子），中右按图 7 重画",
                5, "系统 A · §3.3 · 图 6 · 图 7 · 附录 B"))

top, bot = 172, 604
# ================= left: framework (Fig 6) =================
lx, lw = 60, 600
P.append(rect(lx, top, lw, bot - top, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 20, top + 32, "① 一个 Linear 的三个 GEMM 都用 FP8（图 6）", 16, weight=700))

def chip2(x, y, w, s, kind):
    if kind == "fp8":
        return chip(x, y, w, 30, s, ORANGE_LL, ORANGE, ORANGE, 13, 600)
    return chip(x, y, w, 30, s, PANEL2, LINE, MUTED, 13, 600)

rows = [("Fprop", "前向", [("输入 BF16 → FP8", "fp8"), ("权重 FP8", "fp8")], ("输出 → BF16", "hi")),
        ("Dgrad", "算激活梯度", [("输出梯度 BF16 → FP8", "fp8"), ("权重 FP8", "fp8")], ("输入梯度 → BF16", "hi")),
        ("Wgrad", "算权重梯度", [("输入（缓存即 FP8）", "fp8"), ("输出梯度 FP8", "fp8")], ("权重梯度 FP32", "hi"))]
for j, (g, d, ins, out) in enumerate(rows):
    y = top + 58 + j * 86
    P.append(chip2(lx + 20, y, 176, ins[0][0], ins[0][1]))
    P.append(chip2(lx + 20, y + 36, 176, ins[1][0], ins[1][1]))
    P.append(arrow(lx + 200, y + 33, lx + 226, y + 33, ORANGE, 1.5))
    P.append(rect(lx + 230, y + 4, 170, 58, ORANGE, ORANGE, 1, 8))
    P.append(ctext(lx + 315, y + 24, f"{g}（{d}）", 14, weight=800, fill="#FFFFFF"))
    P.append(ctext(lx + 315, y + 46, "FP8 GEMM · Σ 用 FP32", 12, fill="#FFFFFF"))
    P.append(arrow(lx + 404, y + 33, lx + 430, y + 33, INK, 1.5))
    P.append(chip2(lx + 434, y + 18, 146, out[0], out[1]))
oy = top + 58 + 3 * 86 + 4
P.append(text(lx + 20, oy, "权重梯度 FP32 → AdamW（一、二阶矩存 BF16）→ 主权重 FP32 → 转 FP8 参与 GEMM", 12.5, fill=MUTED))
P.append(text(lx + 20, oy + 30, "保持原精度（BF16 / FP32）的部分：", 13.5, weight=700))
keep = ["Embedding", "输出头", "MoE 门控", "归一化", "注意力算子"]
kx = lx + 20
for k in keep:
    w = estimate_width(k, 13) + 22
    P.append(chip(kx, oy + 42, w, 28, k, PANEL2, LINE, MUTED, 13, 600))
    kx += w + 10

# ================= middle: fine-grained quantization =================
mx, mw = 680, 420
P.append(rect(mx, top, mw, bot - top, "#FFFFFF", LINE, 1.2, 12))
P.append(text(mx + 20, top + 32, "② 细粒度量化：一小块一个 scale（图 7a）", 16, weight=700))
# activation: rows = tokens, cols = channels, 1x128 tiles
ax, ay = mx + 24, top + 66
P.append(text(ax, ay - 8, "激活：1 × 128 tile", 13.5, weight=700, fill=ORANGE))
tw_, th_ = 36, 14
import random
random.seed(7)
for r in range(7):
    for c in range(4):
        t = random.random()
        if (r, c) in ((2, 1), (5, 3)):
            t = 1.0
        P.append(f'<rect x="{ax + c * (tw_ + 3)}" y="{ay + r * (th_ + 3)}" width="{tw_}" height="{th_}" rx="2" '
                 f'fill="{mix(ORANGE_LL, ORANGE, 0.15 + 0.6 * t)}"/>')
P.append(text(ax, ay + 7 * (th_ + 3) + 18, ["每 token 每 128 通道一个 scale，", "离群值只影响自己那一段"], 12, fill=MUTED, lh=1.45))
# weight blocks
wx, wy = mx + 236, top + 66
P.append(text(wx, wy - 8, "权重：128 × 128 block", 13.5, weight=700, fill=ORANGE))
bs = 38
for r in range(3):
    for c in range(4):
        t = random.random()
        P.append(f'<rect x="{wx + c * (bs + 3)}" y="{wy + r * (bs + 3)}" width="{bs}" height="{bs}" rx="3" '
                 f'fill="{mix(ORANGE_LL, ORANGE, 0.15 + 0.5 * t)}"/>')
P.append(text(wx, wy + 3 * (bs + 3) + 18, ["每 128 输入通道 × 128 输出", "通道一个 scale"], 12, fill=MUTED, lh=1.45))
ny = top + 268
for j, ln in enumerate(["**在线缩放**：按当前 tile / block 的最大绝对值算 scale，",
                        "不用历史值推断（delayed scaling）",
                        "**全部用 E4M3**：以往做法 Fprop 用 E4M3、梯度用 E5M2；",
                        "分块缩放相当于组内共享指数位，所以都能用 E4M3",
                        "激活梯度若也按 128×128 block 量化，16B 模型约 300B",
                        "token 时发散（附录 B.2），所以激活必须按 tile"]):
    P.append(text(mx + 20, ny + j * 23, ln, 12.5, fill=INK if j % 2 == 0 else MUTED))

# ================= right: accumulation (Fig 7b) =================
rx, rw = 1120, W - 60 - 1120
P.append(rect(rx, top, rw, bot - top, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 20, top + 32, "③ 提升累加精度（图 7b）", 16, weight=700))
P.append(text(rx + 20, top + 58, ["H800 的 FP8 GEMM 在 Tensor Core 内累加只保留约 14 位；", "K = 4096 的随机矩阵乘，最大相对误差接近 2%"], 12.5, fill=MUTED, lh=1.5))
gy = top + 112
P.append(rect(rx + 20, gy, rw - 40, 64, ORANGE_LL, ORANGE, 1.3, 8))
P.append(text(rx + 32, gy + 20, "Tensor Core：低精度累加", 12.5, weight=700, fill=ORANGE))
ww = (rw - 64 - 3 * 6) / 4
for k in range(4):
    x = rx + 32 + k * (ww + 6)
    P.append(chip(x, gy + 28, ww, 28, f"WGMMA {k + 1}", "#FFFFFF", ORANGE, ORANGE, 12.5, 700))
P.append(arrow(rx + 70, gy + 66, rx + 70, gy + 110, INK, 1.6))
P.append(text(rx + 84, gy + 84, ["每 N_{C} = 128 个元素（= 4 个 WGMMA）", "把部分和拷到 CUDA Core"], 12.5, weight=700, lh=1.4))
cy_ = gy + 114
P.append(rect(rx + 20, cy_, rw - 40, 56, PANEL2, INK, 1.3, 8))
P.append(ctext(rx + rw / 2, cy_ + 19, "CUDA Core：FP32 寄存器里全精度累加", 13.5, weight=800))
P.append(ctext(rx + rw / 2, cy_ + 40, "顺便乘上 tile / block 的 scale 完成反量化", 12, fill=MUTED))
P.append(text(rx + 20, cy_ + 84, ["两个 warpgroup 交替：一个在做提升，另一个继续 MMA，", "Tensor Core 利用率仍然很高；128 是在显著提高精度", "又没有明显开销下的最小间隔"], 12.5, lh=1.5))

# ================= bottom: storage / communication / result =================
by = 622
cw4 = (W - 120 - 3 * 16) / 4
cards = [
    ("④ 激活缓存", ORANGE, ORANGE_LL,
     ["Linear 的输入按 FP8 缓存给反向用", "注意力后那个 Linear 的输入：定制 E5M6", "SwiGLU 输入存 FP8，反向时重算输出",
      "部分 scale 取 2 的整数次幂"]),
    ("⑤ 优化器与主权重", MUTED, PANEL2,
     ["AdamW 一、二阶矩：BF16（代替 FP32）", "主权重：FP32", "梯度（batch 累加用）：FP32",
      "高精度部分在 DP 各 rank 间分片存"]),
    ("⑥ 通信", ORANGE, ORANGE_LL,
     ["MoE up-proj 前的激活先量化成 FP8", "再做 dispatch（与 FP8 Fprop 兼容）", "down-proj 前的激活梯度同理",
      "combine 的前向、反向都保留 BF16"]),
    ("⑦ 效果（§3.3、附录 B.1）", INK, "#FFFFFF",
     ["与 BF16 训练相比，loss 相对误差", "始终 **< 0.25%**", "验证规模：≈16B / 1.33T token，",
      "≈230B / ≈0.9T token；GEMM 理论 2 倍速"]),
]
for i, (t, col, fl, ls) in enumerate(cards):
    x = 60 + i * (cw4 + 16)
    P.append(rect(x, by, cw4, 230, fl, col if col != MUTED else LINE, 1.4, 12))
    P.append(text(x + 18, by + 32, t, 15.5, weight=800, fill=col))
    for j, ln in enumerate(ls):
        P.append(text(x + 18, by + 66 + j * 30, ln, 13.5))
P.append(text(60 + 3 * (cw4 + 16) + 18, by + 66 + 4 * 30 + 2, ["“理论 2 倍”指 GEMM 本身，", "不等于端到端训练快 2 倍"], 12, fill=MUTED, lh=1.5))

P.append(footer(5))
render("05-fp8-training", "".join(P))
