"""01 · 问题与目标：自注意力不知道顺序（式 1–2）；加法式家族（式 3–10）；RoPE 的目标（式 11）"""
from lib import *

GRAY = "#64748B"
P = []
P.append(header("问题与目标：以前都在“加”位置，RoPE 改成“乘”一个旋转",
                "灰 = 加法式位置编码（式 3–10）；蓝 = RoPE 的目标与做法（式 11、14）。论文把位置编码问题归结为：怎样选式 1 里的 f",
                1, "全流程 · §2–3.1"))

# ---------- top band: the problem ----------
ty = 172
P.append(rect(60, ty, W - 120, 112, PANEL, "none", 0, 12))
P.append(text(84, ty + 32, "问题：自注意力本身不看顺序（§2.1）", 15.5, weight=700))
P.append(text(84, ty + 64, "式 1　q_{m} = f_{q}(x_{m}, m)　k_{n} = f_{k}(x_{n}, n)　v_{n} = f_{v}(x_{n}, n)", 16, family=MATH))
P.append(text(84, ty + 94, "式 2　a_{m,n} = softmax_{n}( q_{m}^{T}k_{n} / √d )　o_{m} = Σ_{n} a_{m,n} v_{n}", 16, family=MATH))
P.append(text(820, ty + 64, ["若 f 不含位置 m、n，把输入 token 打乱，输出只会跟着同样重排：", "模型知道“有哪些词”，不知道“谁在前、谁在后”。位置只能从 f 进来。"], 14.5, lh=1.6, fill=INK))

# ---------- left: additive family ----------
lx, ly, lw, lh = 60, 302, 900, 412
P.append(rect(lx, ly, lw, lh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 22, ly + 34, "已有做法：位置作为“加数”进入（§2.2–2.3）", 17, weight=700))
rows = [
    ("式 3–4", "绝对位置", "f_{t}(x_{i}, i) = W_{t}(x_{i} + p_{i})", "p_{i} 可训练（BERT、GPT 等）或正弦函数生成（Vaswani 等）"),
    ("式 5", "Shaw 等", "f_{k}(x_{n}, n) = W_{k}(x_{n} + p̃^{k}_{r})", "r = clip(m − n, r_{min}, r_{max})：太远的距离截断"),
    ("式 6–7", "Transformer-XL", "q^{T}k 展开成 4 项，再换项", "p_{n} → 正弦相对 p̃_{m−n}；p_{m} → 可训练 u、v"),
    ("式 8", "T5", "x_{m}^{T}W_{q}^{T}W_{k}x_{n} + b_{i,j}", "只留内容项，相对位置变成一个可训练偏置"),
    ("式 9", "词 / 位置分投影", "… + p_{m}^{T}U_{q}^{T}U_{k}p_{n} + b_{i,j}", "词与位置各用一套投影矩阵"),
    ("式 10", "DeBERTa 式", "内容–内容 + 内容–位置 + 位置–内容", "中间两项里的 p_{m}、p_{n} 换成 p̃_{m−n}"),
]
for i, (eq, name, f, note) in enumerate(rows):
    y = ly + 76 + i * 56
    if i:
        P.append(line(lx + 22, y - 24, lx + lw - 22, y - 24, LINE, 1))
    P.append(text(lx + 22, y, eq, 13.5, weight=700, fill=MUTED))
    P.append(text(lx + 102, y, name, 15, weight=800, fill=GRAY))
    P.append(text(lx + 262, y, f, 15, family=MATH))
    P.append(text(lx + 262, y + 19, note, 12.5, fill=MUTED))
P.append(text(lx + 22, ly + lh - 14, "共同点：都在式 3 的“相加”基础上，改写式 6 的展开项（论文 §2.3 末段）", 13, fill=MUTED, weight=600))

# ---------- right: RoPE's goal ----------
rx, ry, rw, rh = 980, 302, 560, 412
P.append(rect(rx, ry, rw, rh, BLUE_LL, BLUE, 1.4, 12))
P.append(text(rx + 22, ry + 34, "RoPE 的目标：先定性质，再解出 f（§3.1）", 17, weight=700, fill=BLUE))
P.append(rect(rx + 22, ry + 56, rw - 44, 64, "#FFFFFF", BLUE, 1.2, 8))
P.append(ctext(rx + rw / 2, ry + 88, "⟨f_{q}(x_{m}, m), f_{k}(x_{n}, n)⟩ = g(x_{m}, x_{n}, m − n)", 18, family=MATH, weight=600))
P.append(text(rx + rw - 30, ry + 140, "式 11", 13, fill=BLUE, anchor="end", weight=700))
P.append(text(rx + 22, ry + 150, ["要求 q、k 各自只按**自己的绝对位置**编码，", "但两者的内积只能看到**相对位置 m − n**。"], 15, lh=1.6))
P.append(text(rx + 22, ry + 222, "解（§3.2，第 2–3 页）：", 15, weight=700))
P.append(rect(rx + 22, ry + 238, rw - 44, 50, "#FFFFFF", BLUE, 1.2, 8))
P.append(ctext(rx + rw / 2, ry + 263, "f_{q,k}(x_{m}, m) = R^{d}_{Θ,m} W_{q,k} x_{m}", 18, family=MATH, weight=600, fill=BLUE))
P.append(text(rx + rw - 30, ry + 308, "式 14", 13, fill=BLUE, anchor="end", weight=700))
P.append(text(rx + 22, ry + 334, ["R 是按位置 m 旋转的正交矩阵；不改投影 W，", "也不碰 v。RoPE 只作用在 q、k 上。"], 15, lh=1.6))

# ---------- bottom: additive vs multiplicative ----------
by = 732
P.append(rect(60, by, W - 120, 112, PANEL, "none", 0, 12))
cols = [("加法式（灰）", ["位置向量与内容相加，或在注意力分数上加偏置项", "相对位置要靠改展开式里的某几项才出现"], GRAY),
        ("乘法式（蓝）", ["用 R_{m} 乘 q、用 R_{n} 乘 k：R_{m}^{T}R_{n} = R_{n−m}", "相对位置在点积里自然出现，不需要改任何展开项"], BLUE),
        ("一个后果（§1、§3.3）", ["加法式要改 N×N 分数矩阵，论文认为与线性注意力不兼容；", "RoPE 只改 q、k 本身，能放进线性注意力（第 5 页）"], ORANGE)]
for i, (t, ls, col) in enumerate(cols):
    x = 84 + i * 492
    P.append(text(x, by + 34, t, 15, weight=800, fill=col))
    P.append(text(x, by + 62, ls, 13.5, lh=1.55))
P.append(footer(1))
render("01-method-overview", "".join(P))
