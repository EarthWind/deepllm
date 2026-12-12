"""04 · KV 账本：890 字节/token 的拆解（自己算，与摘要吻合）、共享与 FP4 各省多少、FP4 主 KV 的取值范围（§2.4.4）"""
from lib import *

P = []
P.append(header("KV 账本：4 个 Full 层的 FP4 缓存，正好拼出每 token 890 字节",
                "论文只给了 890 这个结果；下面的拆解按 §4.2.1 配置与官方推理代码的量化格式自己算，与论文数字完全吻合",
                4, "核心机制 B · §2.4.4 · §4.2.1 · 图 1(b) · 自己算"))

# ---------------- left: one entry in bytes ----------------
P.append(rect(60, 172, 700, 300, "#FFFFFF", LINE, 1.2, 12))
P.append(text(82, 204, "① 一个缓存条目有多大", 16, weight=800))
bx, scale = 82, 2.0  # px per byte
# main KV
y = 238
P.append(text(bx, y, "主 KV 条目：512 维，E2M1（FP4）+ 每 16 通道一个 E4M3 缩放", 13.5, weight=700, fill=BLUE))
P.append(rect(bx, y + 12, 256 * scale, 38, BLUE_L, BLUE, 1.3, 4))
P.append(ctext(bx + 128 * scale, y + 31, "512 × 4 bit = 256 B", 13, weight=700))
P.append(rect(bx + 256 * scale, y + 12, 32 * scale, 38, ORANGE_LL, ORANGE, 1.3, 4))
P.append(ctext(bx + 272 * scale, y + 31, "32 B", 12, weight=700, fill=ORANGE))
P.append(text(bx + 288 * scale + 12, y + 37, "= 288 B", 18, weight=800, fill=BLUE))
# indexer K
y = 318
P.append(text(bx, y, "indexer K 条目：128 维，MXFP4（E2M1 + 每 32 个一个 E8M0 缩放）", 13.5, weight=700, fill=BLUE))
P.append(rect(bx, y + 12, 64 * scale, 38, BLUE_L, BLUE, 1.3, 4))
P.append(ctext(bx + 32 * scale, y + 31, "64 B", 13, weight=700))
P.append(rect(bx + 64 * scale, y + 12, 4 * scale, 38, ORANGE_LL, ORANGE, 1.3, 2))
P.append(text(bx + 68 * scale + 10, y + 37, "+ 4 B = 68 B", 18, weight=800, fill=BLUE))
P.append(text(bx, 404, "每个 Full 层每个条目：288 + 68 = 356 B。V4 的主 KV 是 448 维 FP8 + 64 维 BF16 = 576 B（不计缩放）", 12.5, fill=MUTED))
P.append(text(bx, 430, "格式依据：§2.4.4（主 KV）与官方 inference/model.py（主 KV 每 16 个 E4M3，indexer 每 32 个 E8M0）", 12.5, fill=MUTED))
P.append(text(bx, 456, "滑窗（SWA）KV 仍用 FP8：对量化更敏感；它也不算进“全局 KV”", 12.5, fill=MUTED))

# ---------------- left bottom: the sum ----------------
P.append(rect(60, 488, 700, 250, BLUE_LL, BLUE, 1.4, 12))
P.append(text(82, 520, "② 只有 Full 层存缓存：每 token 加起来", 16, weight=800, fill=BLUE))
rows = [("编码器", "层 2 / 8 / 14", "3 个 Full 层 × 356 B ÷ 压缩率 2", "534 B"),
        ("解码器", "层 20", "1 个 Full 层 × 356 B ÷ 压缩率 1", "356 B")]
for j, (a, b, c, d) in enumerate(rows):
    y = 562 + j * 44
    P.append(text(82, y, a, 15, weight=800))
    P.append(text(150, y, b, 13, fill=MUTED))
    P.append(text(270, y, c, 14))
    P.append(text(738, y, d, 20, weight=800, fill=BLUE, anchor="end"))
P.append(line(82, 638, 738, 638, BLUE, 1.2))
P.append(text(82, 680, "合计（常驻 HBM 的全局 KV）", 16, weight=800))
P.append(text(738, 686, "890 B / token", 32, weight=800, fill=BLUE, anchor="end"))
P.append(tag(82, 700, "自己算，与论文摘要的 890 完全吻合", BLUE, "#FFFFFF", 12.5, 10, 24))

# ---------------- middle: what each lever buys ----------------
mx = 780
P.append(rect(mx, 172, 400, 566, "#FFFFFF", LINE, 1.2, 12))
P.append(text(mx + 22, 204, "③ 两根杠杆各省多少（自己算）", 16, weight=800))
P.append(text(mx + 22, 228, "每 token 全局 KV，字节；条形按线性比例", 12.5, fill=MUTED))
bars = [("不共享：38 个 CSA2 层各存一份", 10324, GRAY, "10,324"),
        ("V4-Flash（论文图 1(b)）", 3514, GRAY, "3,514"),
        ("共享，但主 KV 用 V4 的 FP8/BF16", 1610, "#60A5FA", "1,610"),
        ("V4.1-Flash：共享 + FP4", 890, BLUE, "890")]
for j, (lab, v, col, s_) in enumerate(bars):
    y = 266 + j * 92
    P.append(text(mx + 22, y, lab, 13.5, weight=700, fill=INK))
    w = 250 * v / 10324
    P.append(rect(mx + 22, y + 12, max(w, 4), 34, BLUE_L if col == BLUE else (PANEL2 if col == GRAY else BLUE_LL), col, 1.5, 5))
    P.append(text(mx + 22 + max(w, 4) + 10, y + 36, s_, 18, weight=800, fill=col if col != GRAY else INK))
P.append(rect(mx + 22, 630, 356, 92, BLUE_LL, "none", 0, 8))
P.append(text(mx + 38, 658, ["跨层共享：10,324 → 1,610，省 6.4×", "FP4 主 KV：1,610 → 890，省 1.81×",
                             "两者合计 11.6×；相对 V4-Flash 约 3.9×"], 13, weight=700, fill=BLUE, lh=1.5))

# ---------------- right: FP4 range ----------------
rx, rw = 1200, 340
P.append(rect(rx, 172, rw, 566, PANEL, LINE, 1.2, 12))
P.append(text(rx + 22, 204, "④ FP4 主 KV 为什么够用", 16, weight=800))
P.append(text(rx + 22, 238, "格式：E2M1 + 每 16 通道一个 E4M3", 13.5, weight=700, fill=BLUE))
P.append(text(rx + 22, 262, ["参考 NVFP4，但去掉第二级全局缩放"], 12.5, fill=MUTED))
# range bar (log)
ly = 330
lo, hi = math.log10(0.5), math.log10(4000)
X = lambda v: rx + 30 + (rw - 60) * (math.log10(v) - lo) / (hi - lo)
P.append(line(rx + 30, ly, rx + rw - 30, ly, MUTED, 1.4))
marks = [(10, "训练中观测到的最大值 ≈ 10", ORANGE, -40), (22.6, "上界 √512 ≈ 22.6", BLUE, 28),
         (2688, "可表示上限 448 × 6 = 2688", INK, -16)]
for v, lab, col, dy in marks:
    P.append(line(X(v), ly - 8, X(v), ly + 8, col, 2.4))
    anc = "end" if v > 1000 else "start"
    P.append(text(X(v) + (-8 if anc == "start" else 0), ly + dy, lab, 11.5, fill=col, weight=700, anchor=anc))
P.append(text(rx + 30, ly + 52, "对数刻度", 11, fill=FAINT))
pts = ["RMSNorm 权重最大约 1 → 512 维 latent 的", "  L2 范数至多约 √512",
       "RoPE 是旋转，不改范数 → 每个通道", "  绝对值也不超过约 22.6",
       "离上限还差两个数量级，去掉全局缩放", "  没有可测的精度损失，缓存布局更简单",
       "在 RoPE 之后量化：先量化再 RoPE", "  只好一点点，decode 还多开销",
       "RoPE 与非 RoPE 部分用同一格式", "在后训练里加 QAT 适配 FP4 主 KV",
       "选 OCP 标准格式是为了兼容更多硬件；", "  存储为主，attention 前反量化"]
for j, s_ in enumerate(pts):
    P.append(text(rx + 22, 412 + j * 26, s_, 12.5, fill=MUTED if s_.startswith("  ") else INK))

# ---------------- bottom ----------------
by = 754
P.append(rect(60, by, 1480, 96, "#FFFFFF", LINE, 1.2, 12))
P.append(text(82, by + 32, "落到一个 1M token 的请求上（自己算：字节/token × 2²⁰）", 14.5, weight=800))
P.append(segs(82, by + 66, [("V4.1-Flash 全局 KV ≈ ", INK, 400), ("0.87 GiB", BLUE, 800),
                             ("    |    V4-Flash ≈ ", INK, 400), ("3.43 GiB", MUTED, 800),
                             ("    |    持久化：V4 还要存几乎同样多的 SWA KV；V4.1 只存全局 KV → 约 1/8（§3.2.1）", INK, 400)], 13.5))

P.append(footer(4))
render("04-kv-ledger", "".join(P))
