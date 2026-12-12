"""05 · CED 省掉一半 prefill；SWA Bounded Replay 让滑窗 KV 不必落盘；持久化缓存管理；图 2 的 decode FLOPs 曲线"""
from lib import *

P = []
P.append(header("CED + SWA Bounded Replay：prompt 只过编码器，滑窗状态只重放最近 128 个 token",
                "§2.2、§3.2.1–3.2.2 与图 2。蓝 = V4.1 的做法；灰 = DeepSeek-V4 与更早的模型。曲线数值为图中读数（≈）",
                5, "核心机制 C · §2.2 · §3.2 · 图 2"))

# ---------------- ① CED prefill ----------------
P.append(rect(60, 172, 500, 330, "#FFFFFF", LINE, 1.2, 12))
P.append(text(82, 204, "① CED：prefill 只算一半层（§2.2）", 16, weight=800, fill=BLUE))
gx, gy, gw = 100, 226, 400
# decoder band
P.append(text(82, gy + 16, "解码器", 12.5, weight=700, fill=MUTED))
P.append(rect(gx + 40, gy, gw - 40, 52, PANEL2, LINE, 1, 6))
P.append(rect(gx + gw - 46, gy, 46, 52, BLUE_L, BLUE, 1.4, 6))
P.append(ctext(gx + 40 + (gw - 86) / 2, gy + 26, "prompt 的大部分 token 不进解码器", 12.5, fill=MUTED))
P.append(text(gx + gw - 23, gy + 70, "最后 n_{win}", 11.5, fill=BLUE, weight=700, anchor="middle"))
# encoder band
ey = gy + 86
P.append(text(82, ey + 16, "编码器", 12.5, weight=700, fill=MUTED))
P.append(rect(gx + 40, ey, gw - 40, 52, BLUE_L, BLUE, 1.4, 6))
P.append(ctext(gx + 40 + (gw - 40) / 2, ey + 26, "全部 N 个 token 过 20 层", 13, weight=700, fill=BLUE))
P.append(text(gx + 40, ey + 76, "解码器全局 KV = 编码器输出 H_{L/2} 的线性投影（式 1）", 12.5, fill=INK))
P.append(text(gx + 40, ey + 100, "→ 解码器不必逐 token 前向就拿到全局 KV", 12.5, fill=INK))
P.append(rect(82, 440, 456, 48, BLUE_LL, "none", 0, 8))
P.append(text(98, 461, "O(NL) → O(NL/2 + n_{win}·L/2) ≈ O(NL/2)", 15, weight=800, fill=BLUE, family=MATH))
P.append(text(98, 481, "灵感来自 YOCO；prefill 激活 8B，decode 激活 16B", 12, fill=MUTED))

# ---------------- ② bounded replay ----------------
P.append(rect(580, 172, 500, 330, "#FFFFFF", LINE, 1.2, 12))
P.append(text(602, 204, "② SWA 层层相叠，精确重建要回溯 L × n_{win}", 16, weight=800))
# stacked receptive field: 5 layers
cx0, cy0, cell, L5 = 612, 236, 11.5, 5
W5 = 4
ncol = 36
for l in range(L5):
    y = cy0 + (L5 - 1 - l) * 26
    P.append(text(602, y + 14, f"L{l + 1}", 10.5, fill=MUTED))
    for c in range(ncol):
        x = cx0 + 18 + c * cell
        need = c >= ncol - (L5 - l) * (W5 - 1) - 1  # exact receptive field for top-layer last position
        bounded = c >= ncol - W5
        f = BLUE_L if bounded else ("#E2E8F0" if need else "#FFFFFF")
        st = BLUE if bounded else LINE
        P.append(rect(x, y, cell - 2, 18, f, st, 0.8, 2))
P.append(text(612, cy0 + L5 * 26 + 18, ["灰 = 精确重建最后一个位置需要的状态（每层往前多 n_{win}−1）",
                                         "蓝 = Bounded Replay 只重放最近 n_{win} 个 token（示意：n_{win} = 4）"], 12, fill=MUTED, lh=1.5))
P.append(rect(602, 418, 456, 70, BLUE_LL, "none", 0, 8))
P.append(text(618, 444, "位置 i 只看 [max(s, i − W + 1), i]，s 为重放起点", 13.5, weight=700, fill=BLUE))
P.append(text(618, 470, "得到的是近似状态；论文实验：对回答质量几乎无影响", 12.5, fill=INK))

# ---------------- ③ Fig 2 curves ----------------
P.append(rect(1100, 172, 440, 330, "#FFFFFF", LINE, 1.2, 12))
P.append(text(1120, 204, "③ 单 token decode FLOPs（图 2，图中读数）", 15.5, weight=800))
px, py, pw, ph = 1160, 228, 270, 208
ys = [10, 30, 100, 300, 1000, 3000]
ylo, yhi = math.log10(8), math.log10(4000)
Y = lambda v: py + ph - ph * (math.log10(v) - ylo) / (yhi - ylo)
X = lambda k: px + pw * (math.log2(k) - 2) / 8  # 4K .. 1024K
for t in ys:
    P.append(line(px, Y(t), px + pw, Y(t), "#EEF2F7", 1))
    P.append(text(px - 6, Y(t) + 4, f"{t:,}", 10.5, fill=MUTED, anchor="end"))
for k in (4, 16, 64, 256, 1024):
    P.append(text(X(k), py + ph + 16, f"{k}K" if k < 1024 else "1M", 10.5, fill=MUTED, anchor="middle"))
P.append(line(px, py + ph, px + pw, py + ph, MUTED, 1.1))
P.append(line(px, py, px, py + ph, MUTED, 1.1))
curves = [("V1", GRAY, "6 4", [(4, 140), (16, 180), (64, 320), (256, 950), (1024, 3000)]),
          ("V3.2", GRAY, "2 3", [(4, 75), (16, 82), (64, 110), (256, 220), (1024, 600)]),
          ("V4-Flash", "#93C5FD", None, [(4, 18), (16, 19), (64, 22), (256, 30), (1024, 60)]),
          ("V4.1-Flash", BLUE, None, [(4, 22), (16, 22), (64, 23), (256, 24), (1024, 27)])]
for name, col, dash, pts in curves:
    d = "M" + " L".join(f"{X(k):.1f},{Y(v):.1f}" for k, v in pts)
    P.append(path(d, col, 2.6 if name == "V4.1-Flash" else 2.0, dash=dash))
    ex, ey_ = X(1024), Y(pts[-1][1])
    P.append(text(ex + 6, ey_ + 4 + (6 if name == "V4.1-Flash" else (-6 if name == "V4-Flash" else 0)),
                  f"{name} ≈{pts[-1][1]:,}", 10.5, weight=700, fill=col if col != GRAY else MUTED))
P.append(text(1120, 474, ["GFLOPs；BF16 / FP8 / FP4 运算按 1 / 0.5 / 0.25 加权", "论文：上下文从 4K 到 1M 长 256 倍，V4.1 的 FLOPs 只增 1/4"], 11.5, fill=MUTED))

# ---------------- ④ persistent cache ----------------
by = 520
P.append(rect(60, by, 1480, 330, PANEL, LINE, 1.2, 12))
P.append(text(82, by + 32, "④ 持久化 KV cache 怎么管（§3.2.1）：两个相乘的因子 → V4 的 1/8", 16, weight=800))


def store(x, title, col, items, w=700):
    out = [rect(x, by + 52, w, 196, "#FFFFFF", col, 1.4, 10), text(x + 20, by + 82, title, 15, weight=800, fill=col)]
    for j, (k, v, f, s_) in enumerate(items):
        y = by + 100 + j * 70
        out.append(rect(x + 20, y, 180, 56, f, s_, 1.3, 8))
        out.append(ctext(x + 110, y + 28, k, 13.5, weight=800, fill=s_ if s_ != LINE else INK))
        out.append(text(x + 216, y + 22, v[0], 13, fill=INK))
        out.append(text(x + 216, y + 44, v[1], 12.5, fill=MUTED))
    return "".join(out)


P.append(store(82, "DeepSeek-V4：全局 KV 与 SWA KV 都落 SSD", MUTED, [
    ("全局 KV（SSD）", ("整段前缀都存；命中就整段复用", "LRU 淘汰，典型负载下驻留 72 小时以上"), PANEL2, LINE),
    ("SWA KV（SSD）", ("只在 prompt 末尾、输出末尾各存 n_{win} 条", "仍占持久化容量的近一半；会话结束就没用了"), PANEL2, LINE)]))
P.append(store(806, "DeepSeek-V4.1：SWA KV 不再落盘", BLUE, [
    ("全局 KV（SSD）", ("体积是 V4 的 1/4（CSA2 + FP4）", "保证至少保留 72 小时"), BLUE_L, BLUE),
    ("SWA KV（主存池）", ("每台机器拿 10% 主存组分布式池，TTL 只有几分钟", "未命中时 Encoder SWA Bounded Replay 只重算 n_{win} 个 token"), BLUE_LL, BLUE)], w=712))
P.append(segs(82, by + 290, [("持久化缓存 ≈ ", INK, 700), ("1/2", BLUE, 800), ("（不再存 SWA KV）× ", INK, 700),
                             ("1/4", BLUE, 800), ("（全局 KV 更小）= ", INK, 700), ("1/8", BLUE, 800),
                             ("。V4 报告里的 Zero SWA Caching 要重算 L × n_{win} 个 token，生产中太贵；Bounded Replay 把“灾难性未命中”变成小代价", MUTED, 400)], 13.5))
P.append(text(82, by + 316, "Decoder SWA Bounded Replay：每次 prefill 把最后 n_{win} 个 token 的编码器输出过一遍解码器，只供 decode 用、不进前缀缓存；后训练里也模拟同样的重放", 12.5, fill=MUTED))

P.append(footer(5))
render("05-ced-bounded-replay", "".join(P))
