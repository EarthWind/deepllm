"""02 · 架构（表 2、§2.2）与 multi-step 学习率（§2.3、图 1）。
学习率曲线按论文规则计算；cosine 曲线为对照示意。"""
import math
from lib import *

P = []
P.append(header("架构照搬 LLaMA，调度换成 multi-step：效果持平，但能续训",
                "左：表 2 两个模型的规格；右：按 §2.3 规则计算的学习率曲线（灰色 cosine 为对照示意）",
                2, "预训练配方"))

# ---------------- left: spec table ----------------
lx, ly, lw = 60, 182, 640
P.append(text(lx, ly + 8, "表 2 · 模型规格", 17, weight=700))
hdr = ["", "7B", "67B"]
rows = [("层数 n_{layers}", "30", "**95**"), ("宽度 d_{model}", "4096", "8192"),
        ("注意力头", "32", "64"), ("KV 头", "32（MHA）", "**8（GQA）**"),
        ("上下文", "4096", "4096"), ("Batch（序列）", "2304", "4608"),
        ("峰值学习率", "4.2e-4", "3.2e-4"), ("训练 token", "2.0T", "2.0T")]
cwid = [250, 190, 200]
ty = ly + 30
P.append(rect(lx, ty, lw, 40, PANEL2, "none", 0, 6))
xx = lx
for k, h in enumerate(hdr):
    P.append(text(xx + 16, ty + 27, h, 15, weight=700, fill=BLUE if k else INK))
    xx += cwid[k]
for r, row in enumerate(rows):
    y = ty + 40 + r * 38
    P.append(line(lx, y + 38, lx + lw, y + 38, LINE, 1))
    xx = lx
    for k, v in enumerate(row):
        P.append(text(xx + 16, y + 26, v, 15, family=FONT, fill=INK if k else MUTED))
        xx += cwid[k]

ny = ty + 40 + 8 * 38 + 20
P.append(rect(lx, ny, lw, 222, BLUE_LL, BLUE, 1.3, 12))
P.append(text(lx + 20, ny + 30, "与 LLaMA 相同（微观）", 15.5, weight=700, fill=BLUE))
P.append(text(lx + 20, ny + 56, "Pre-Norm + RMSNorm · SwiGLU，中间维 8/3·d · RoPE", 14))
P.append(text(lx + 20, ny + 96, "与 LLaMA-2 不同（宏观）", 15.5, weight=700, fill=ORANGE))
P.append(text(lx + 20, ny + 124, ["7B：30 层（LLaMA-2 为 32）；67B：**95 层**（LLaMA-2 70B 为 80）",
                                  "GQA 省下的参数补到**深度**上，而不是加宽 FFN",
                                  "理由：效果更好、便于流水线切分（论文未给对照实验）"], 14, lh=1.55))

# ---------------- right: LR curve ----------------
rx, ry, rw, rh = 740, 182, 800, 440
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.4, 14))
P.append(text(rx + 22, ry + 32, "§2.3 学习率：warmup 2000 步 → 100% → 31.6% → 10%", 17, weight=700))
ax, ay, aw, ah = rx + 80, ry + 70, rw - 120, rh - 175
P.append(line(ax, ay + ah, ax + aw, ay + ah, INK, 1.4))
P.append(line(ax, ay, ax, ay + ah, INK, 1.4))
for frac in (0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0):
    xx = ax + aw * frac
    P.append(line(xx, ay + ah, xx, ay + ah + 5, INK, 1.2))
    P.append(text(xx, ay + ah + 22, f"{int(frac*100)}%", 12.5, fill=MUTED, anchor="middle"))
P.append(text(ax + aw / 2, ay + ah + 44, "已训练 token 比例", 13, fill=MUTED, anchor="middle"))
for v, lab in ((1.0, "100%"), (0.316, "31.6%"), (0.1, "10%")):
    yy = ay + ah * (1 - v)
    P.append(line(ax - 5, yy, ax, yy, INK, 1.2))
    P.append(text(ax - 10, yy + 4, lab, 12.5, fill=MUTED, anchor="end"))
# cosine reference
d = []
for i in range(201):
    u = i / 200
    v = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * u)) if u > 0.01 else u / 0.01
    d.append(f"{'M' if i == 0 else 'L'}{ax + aw * u:.1f},{ay + ah * (1 - v):.1f}")
P.append(path(" ".join(d), FAINT, 2.2, dash="7 6"))
P.append(text(ax + aw * 0.55, ay + ah * (1 - 0.48), "cosine（对照）", 13, fill=MUTED))


def ms(u):
    if u < 0.01:
        return u / 0.01
    return 1.0 if u < 0.8 else (0.316 if u < 0.9 else 0.1)


pts = [(0, 0), (0.01, 1), (0.8, 1), (0.8, 0.316), (0.9, 0.316), (0.9, 0.1), (1.0, 0.1)]
d = " ".join(f"{'M' if i == 0 else 'L'}{ax + aw * u:.1f},{ay + ah * (1 - v):.1f}" for i, (u, v) in enumerate(pts))
P.append(path(d, BLUE, 3.2))
P.append(rect(ax + 30, ay + 14, aw * 0.8 - 60, 30, ORANGE_LL, "none", 0, 6))
P.append(text(ax + aw * 0.4, ay + 35, "第一阶段：常数学习率，与总训练长度无关 → 可复用", 14, weight=700,
              fill=ORANGE, anchor="middle"))
P.append(text(rx + 22, ry + rh - 16, "31.6% = 1/√10：两次下降在对数刻度上等距，每次 ÷√10", 13.5, fill=MUTED))

# ---------------- right bottom: why ----------------
by = ry + rh + 18
bw = (rw - 20) / 2
P.append(rect(rx, by, bw, 214, PANEL, "none", 0, 12))
P.append(text(rx + 20, by + 32, "图 1(a)：最终效果持平", 15.5, weight=700))
P.append(text(rx + 20, by + 62, ["1.6B 模型、100B token 实验：", "训练中途 loss 形状不同，",
                                 "**最终 loss 与 cosine 基本一致**。", "图 1(b)：调整阶段比例可略好，",
                                 "为兼顾复用率取 80/10/10。"], 14, lh=1.5))
P.append(rect(rx + bw + 20, by, bw, 214, ORANGE_LL, ORANGE, 1.4, 12))
P.append(text(rx + bw + 40, by + 32, "为什么选它：续训", 15.5, weight=700, fill=ORANGE))
P.append(text(rx + bw + 40, by + 62, ["cosine 每一步都依赖总步数，", "想从 2T 续到 3T 只能重来。",
                                      "multi-step：取 2T 第一阶段末的", "checkpoint 接着跑，再降两次。",
                                      "§3 的缩放律实验也靠它省算力。"], 14, lh=1.5))

P.append(text(lx + 20, ny + 200, "AdamW β₁ 0.9 / β₂ 0.95 · wd 0.1 · 梯度裁剪 1.0 · 初始化 std 0.006", 13.5, fill=MUTED))
P.append(footer(2))
render("02-multistep-lr", "".join(P))
