"""03 · 效率：图 1 右侧两条曲线（单 token FLOPs、累计 KV cache）、§1 与 §2.3.4 的比例、§3.5 KV cache 管理、§3.1 MegaMoE"""
from lib import *

P = []
P.append(header("效率：1M 上下文时，V4-Pro 的单 token FLOPs 是 V3.2 的 27%，KV cache 是 10%",
                "灰 = DeepSeek-V3.2；深蓝 = V4-Pro；浅蓝 = V4-Flash。曲线按论文图 1 右侧重画，端点数值为图中读数（≈），倍数标签是原图标注",
                3, "核心机制 A · §1 · §2.3.4 · §3.5 · 图 1"))

LBLUE = "#60A5FA"


def chart(x, y, w, h, title, ymax, ticks, series, ends, ratios, xlab):
    out = [rect(x, y, w, h, "#FFFFFF", LINE, 1.2, 12), text(x + 20, y + 32, title, 16, weight=700)]
    px, py, pw, ph = x + 60, y + 56, w - 150, h - 112
    for t in ticks:
        yy = py + ph - ph * t / ymax
        out.append(line(px, yy, px + pw, yy, "#EEF2F7", 1))
        out.append(text(px - 8, yy + 4, f"{t:g}", 11.5, fill=MUTED, anchor="end"))
    for k in (0, 256, 512, 768, 1024):
        out.append(text(px + pw * k / 1024, py + ph + 18, str(k), 11.5, fill=MUTED, anchor="middle"))
    out.append(line(px, py + ph, px + pw, py + ph, MUTED, 1.2))
    out.append(line(px, py, px, py + ph, MUTED, 1.2))
    out.append(text(px + pw / 2, py + ph + 38, xlab, 12, fill=MUTED, anchor="middle"))
    pos = lambda k, v: (px + pw * k / 1024, py + ph - ph * v / ymax)
    # shaded gap between V3.2 and Pro
    g, b = series[0][2], series[1][2]
    poly = [pos(*p_) for p_ in g] + [pos(*p_) for p_ in reversed(b)]
    out.append('<path d="M' + " L".join(f"{a:.1f},{c:.1f}" for a, c in poly) + f' Z" fill="{BLUE_LL}" stroke="none"/>')
    for name, col, pts, dash, sw in series:
        d = "M" + " L".join(f"{pos(*p_)[0]:.1f},{pos(*p_)[1]:.1f}" for p_ in pts)
        out.append(path(d, col, sw, dash=dash))
        ex, ey = pos(*pts[-1])
        out.append(circle(ex, ey, 4.2, col, col))
    for (lab, col, v), dy in zip(ends, (0, -6, 10)):
        ex, ey = pos(1024, v)
        out.append(text(ex + 10, ey + 5 + dy, lab, 13.5, weight=800, fill=col))
    # ratio tags (as in the original figure)
    for k, (lab, col, yv) in enumerate(ratios):
        tx, ty = pos(900, yv)
        out.append(tag(tx - 175, ty - 12, lab, col, "#FFFFFF", 12.5, 9, 24))
    return "".join(out)


fl_series = [("V3.2", GRAY, [(0, 0.15), (1024, 1.2)], "6 4", 2.4),
             ("Pro", BLUE, [(0, 0.12), (1024, 0.32)], None, 2.8),
             ("Flash", LBLUE, [(0, 0.03), (1024, 0.12)], None, 2.4)]
P.append(chart(60, 178, 490, 420, "(a) 单 token 推理 FLOPs（T，按等效 FP8 计）", 1.2, [0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2],
               fl_series, [("≈1.2", MUTED, 1.2), ("≈0.32", BLUE, 0.32), ("≈0.12", LBLUE, 0.12)],
               [("Pro：3.7× lower", BLUE, 0.78), ("Flash：9.8× lower", LBLUE, 0.55)], "token 位置（K）"))
kv_series = [("V3.2", GRAY, [(0, 0), (1024, 49)], "6 4", 2.4),
             ("Pro", BLUE, [(0, 0), (1024, 5.2)], None, 2.8),
             ("Flash", LBLUE, [(0, 0), (1024, 3.6)], None, 2.4)]
P.append(chart(570, 178, 490, 420, "(b) 累计 KV cache（GB）", 50, [0, 10, 20, 30, 40, 50],
               kv_series, [("≈49", MUTED, 49), ("≈5.2", BLUE, 5.2), ("≈3.6", LBLUE, 3.6)],
               [("Pro：9.5× smaller", BLUE, 30), ("Flash：13.7× smaller", LBLUE, 21)], "序列长度（K）"))
lg = 618
for k, (lab, col, dash) in enumerate([("DeepSeek-V3.2", GRAY, "6 4"), ("DeepSeek-V4-Pro", BLUE, None), ("DeepSeek-V4-Flash", LBLUE, None)]):
    x = 60 + k * 172
    P.append(path(f"M{x},{lg} L{x + 30},{lg}", col, 2.6, dash=dash))
    P.append(text(x + 38, lg + 5, lab, 13, fill=INK if col != GRAY else MUTED, weight=600))
P.append(text(600, lg + 5, "1/3.7 ≈ 27%，1/9.8 ≈ 10%，1/9.5 ≈ 10%，1/13.7 ≈ 7%（自己算）", 12, fill=MUTED))

# ================= right column =================
rx, rw = 1080, 460
P.append(rect(rx, 178, rw, 196, BLUE_LL, BLUE, 1.4, 12))
P.append(text(rx + 22, 210, "① 1M 上下文时，相对 DeepSeek-V3.2（§1）", 15.5, weight=700, fill=BLUE))
P.append(text(rx + 190, 246, "单 token FLOPs", 13, weight=700, fill=MUTED, anchor="middle"))
P.append(text(rx + 350, 246, "KV cache", 13, weight=700, fill=MUTED, anchor="middle"))
for i, (n, a, b, col) in enumerate([("V4-Pro", "27%", "10%", BLUE), ("V4-Flash", "10%", "7%", LBLUE)]):
    y = 290 + i * 46
    P.append(text(rx + 22, y, n, 16, weight=800, fill=INK))
    P.append(text(rx + 190, y + 2, a, 28, weight=800, fill=col, anchor="middle"))
    P.append(text(rx + 350, y + 2, b, 28, weight=800, fill=col, anchor="middle"))
P.append(text(rx + 22, 362, "Pro 的激活参数（49B）比 V3.2（37B）还多，长序列上照样更省", 12, fill=MUTED))

P.append(rect(rx, 390, rw, 92, "#FFFFFF", BLUE, 1.4, 12))
P.append(text(rx + 22, 422, "② 对照常见配置（§2.3.4）", 15.5, weight=700, fill=BLUE))
P.append(segs(rx + 22, 458, [("以 BF16 GQA8、head dim 128 为基线，1M 时 KV cache 约 ", INK, 400), ("2%", BLUE, 800)], 14))

P.append(rect(rx, 498, rw, 352, PANEL, LINE, 1.2, 12))
P.append(text(rx + 22, 530, "③ 省在哪里（§2.3.4、§1）", 15.5, weight=700))
items = [("压缩 + 混合注意力", "最主要的来源：CSA 长度 1/4 再取 top-k，HCA 长度 1/128"),
         ("KV 混合精度存储", "RoPE 维用 BF16，其余维用 FP8，比纯 BF16 小近一半"),
         ("indexer 用 FP4", "lightning indexer 内的注意力计算用 FP4"),
         ("更小的 top-k", "比 V3.2 小，短、中等长度文本上也更快"),
         ("路由专家权重 FP4", "目前 FP4×FP8 峰值与 FP8×FP8 相同；未来硬件上理论可再快 1/3")]
for j, (k, v) in enumerate(items):
    y = 566 + j * 56
    P.append(text(rx + 22, y, k, 14, weight=800, fill=BLUE if j < 4 else INK))
    P.append(text(rx + 22, y + 24, v, 12.5, fill=INK))

# ================= bottom: KV cache layout + infra =================
by = 640
P.append(rect(60, by, 560, 210, "#FFFFFF", LINE, 1.2, 12))
P.append(text(82, by + 32, "④ 异构 KV cache 怎么存（§3.5.1，图 6）", 15.5, weight=700))
# state cache
P.append(rect(82, by + 50, 200, 120, BLUE_LL, BLUE, 1.3, 8))
P.append(ctext(182, by + 70, "State cache（每请求定长）", 13, weight=800, fill=BLUE))
P.append(rect(96, by + 88, 172, 30, "#FFFFFF", BLUE, 1, 5))
P.append(ctext(182, by + 103, "SWA：最近 128 个 token", 12))
P.append(rect(96, by + 126, 172, 30, "#FFFFFF", BLUE, 1, 5))
P.append(ctext(182, by + 141, "CSA/HCA 未凑满的尾部", 12))
# classical blocks
P.append(rect(300, by + 50, 300, 120, "#FFFFFF", BLUE, 1.3, 8))
P.append(ctext(450, by + 70, "经典 KV cache（每请求多个块）", 13, weight=800, fill=BLUE))
for k in range(3):
    x = 316 + k * 92
    P.append(rect(x, by + 88, 84, 68, BLUE_LL, BLUE, 1, 5))
    P.append(ctext(x + 42, by + 104, f"块 {k}", 12, weight=700, fill=BLUE))
    P.append(ctext(x + 42, by + 124, "CSA k₁ 条", 11.5))
    P.append(ctext(x + 42, by + 142, "HCA k₂ 条", 11.5))
P.append(text(82, by + 192, "每块覆盖 lcm(m, m′) 个原始 token；m = 4、m′ = 128 时为 128，即 k₁ = 32、k₂ = 1（自己算）", 12, fill=MUTED))

P.append(rect(640, by, 420, 210, "#FFFFFF", LINE, 1.2, 12))
P.append(text(662, by + 32, "⑤ 磁盘 KV cache 与 MoE 通信（§3.5.2、§3.1）", 15.5, weight=700))
lines_ = ["CSA/HCA 压缩条目全部落盘，命中前缀时直接复用；",
          "SWA 条目约为压缩条目的 8 倍，三种策略可选：",
          "  全量缓存 / 每 p 个 token 存检查点 / 不存、重算",
          "MegaMoE：专家分 wave，通信藏进计算",
          "  一般推理 1.50–1.73×，RL rollout 等最高 1.96×",
          "  Pro 只要 C/B ≤ 2d = 6144 FLOPs/Byte 即可全藏住"]
for j, s_ in enumerate(lines_):
    P.append(text(662, by + 64 + j * 25, s_, 12.5, fill=INK if not s_.startswith("  ") else MUTED))

P.append(footer(3))
render("03-efficiency", "".join(P))
