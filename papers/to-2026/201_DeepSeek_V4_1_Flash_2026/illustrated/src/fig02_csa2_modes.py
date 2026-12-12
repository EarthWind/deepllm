"""02 · CSA2 的三种模式（图 4）、相对 V4 CSA 的简化、三个相乘的压缩维度（§2.3）"""
from lib import *

P = []
P.append(header("CSA2：每层都算自己的 Q 和滑窗 KV，但全局 KV、indexer K、Top-K 可以向前借",
                "按论文图 4 重画。绿 = 本层计算；黄 = 借用最近 Full 层的主 KV 与 indexer K；红 = 借用最近一次索引（Full 或 Reindex）的 Top-K",
                2, "核心机制 A · §2.3 · §2.3.1 · 图 4"))

G_F, G_S = "#DCFCE7", "#16A34A"
Y_F, Y_S = "#FEF9C3", "#CA8A04"
R_F, R_S = "#FEE2E2", "#DC2626"


def chipc(x, y, w, s, kind, h=34):
    f, st = {"g": (G_F, G_S), "y": (Y_F, Y_S), "r": (R_F, R_S)}[kind]
    return rect(x, y, w, h, f, st, 1.4, 6) + ctext(x + w / 2, y + h / 2, s, 12.5, weight=700)


def neutral(x, y, w, s, h=34, fill="#FFFFFF"):
    return rect(x, y, w, h, fill, INK, 1.3, 6) + ctext(x + w / 2, y + h / 2, s, 13, weight=700)


def mode_panel(x, title, sub, kind, foot):
    w = 466
    out = [rect(x, 172, w, 420, "#FFFFFF", LINE, 1.2, 12),
           text(x + 20, 204, title, 18, weight=800, fill={"full": G_S, "reidx": BLUE, "reuse": Y_S}[kind]),
           text(x + 20, 228, sub, 12.5, fill=MUTED)]
    cx = x + w / 2
    # top: output / core attention / concat
    out.append(neutral(cx - 80, 248, 160, "注意力输出", fill=PANEL2))
    out.append(neutral(cx - 80, 300, 160, "核心注意力"))
    out.append(arrow(cx, 300, cx, 282))
    out.append(neutral(cx - 80, 352, 160, "拼接"))
    out.append(arrow(cx, 352, cx, 334))
    # inputs row (bottom)
    iy = 520
    # main Q + SWA KV always green
    out.append(chipc(x + 16, iy, 82, "主 Q", "g"))
    out.append(chipc(x + 104, iy, 82, "SWA KV", "g"))
    out.append(poly_arrow([(x + 57, iy), (x + 57, 317), (cx - 82, 317)], INK, 1.4))
    out.append(poly_arrow([(x + 145, iy), (x + 145, 369), (cx - 82, 369)], INK, 1.4))
    # selection box
    out.append(neutral(cx + 40, 404, 140, "选出主 KV", h=32))
    out.append(poly_arrow([(cx + 110, 404), (cx + 110, 390), (cx + 40, 390), (cx + 40, 386)], INK, 1.4))
    if kind in ("full", "reidx"):
        out.append(neutral(cx + 40, 458, 140, "Indexer → Top-K", h=32))
        out.append(arrow(cx + 110, 458, cx + 110, 436))
        kv_kind = "g" if kind == "full" else "y"
        out.append(chipc(x + 200, iy, 80, "主 KV", kv_kind))
        out.append(chipc(x + 286, iy, 80, "indexer K", kv_kind))
        out.append(chipc(x + 372, iy, 80, "indexer Q", "g"))
        out.append(poly_arrow([(x + 240, iy), (x + 240, 420), (cx + 40, 420)], INK, 1.4))
        out.append(arrow(x + 326, iy, x + 326, 490))
        out.append(arrow(x + 412, iy, x + 412, 490))
    else:
        out.append(chipc(x + 200, iy, 100, "主 KV", "y"))
        out.append(chipc(x + 316, iy, 130, "Top-K 索引", "r"))
        out.append(poly_arrow([(x + 250, iy), (x + 250, 420), (cx + 40, 420)], INK, 1.4))
        out.append(poly_arrow([(x + 381, iy), (x + 381, 452), (cx + 110, 452), (cx + 110, 436)], R_S, 1.4))
    out.append(text(x + 20, 578, foot, 12.5, fill=INK))
    return "".join(out)


P.append(mode_panel(60, "Full", "本层生成主 KV，再投影出 indexer K，跑 indexer", "full",
                    "与 V4 的完整 CSA 层职责相同；编码器层 2/8/14、解码器层 20"))
P.append(mode_panel(567, "Reindex", "借主 KV 与 indexer K，用自己的 indexer Q 重新打分", "reidx",
                    "选择可以逐层变化，缓存照样共享；只在解码器（层 24/28/32/36）"))
P.append(mode_panel(1074, "Reuse", "主 KV 和 Top-K 都借，不算 indexer", "reuse",
                    "直接做稀疏注意力；40 层里有 30 层是 Reuse"))

# ---------------- bottom left: CSA2 vs V4 CSA ----------------
by = 612
P.append(rect(60, by, 720, 238, PANEL, LINE, 1.2, 12))
P.append(text(82, by + 32, "相对 V4 的 CSA，CSA2 做了减法（§2.3）", 16, weight=800))
rows = [("", "V4 CSA", "V4.1 CSA2"),
        ("压缩来源", "每条用 2m 个原始条目，相邻条目重叠", "不重叠，每 m 个 token 一条"),
        ("位置编码", "压缩时加绝对位置偏置", "去掉"),
        ("indexer K", "从隐藏状态另走一条压缩路径", "由主 KV 投影得到"),
        ("搭配", "CSA 与 HCA 交替", "纯 CSA2；m = 1 即不压缩的特例"),
        ("跨层", "每个 CSA 层自带 KV 与 indexer", "Full / Reindex / Reuse 静态指定")]
cols = [82, 220, 520]
for i, r_ in enumerate(rows):
    y = by + 62 + i * 27
    for j, c in enumerate(r_):
        P.append(text(cols[j], y, c, 13 if i else 12.5, weight=800 if (i == 0 or j == 0) else 400,
                      fill=(MUTED if j == 1 else (BLUE if j == 2 else INK)) if i else MUTED))
P.append(text(82, by + 226, "论文：两处简化都是为了让实现更简单、训练更快", 12, fill=MUTED))

# ---------------- bottom right: three multiplicative axes ----------------
rx = 800
P.append(rect(rx, by, 740, 238, BLUE_LL, BLUE, 1.4, 12))
P.append(text(rx + 22, by + 32, "KV 成本 = 条目大小 × 条目数 × 层数：三个维度相乘（§2.3）", 16, weight=800, fill=BLUE))
axes = [("条目大小", "GQA 减 KV 头数；MLA 让各头共享小 latent", "V4.1：单 KV 头 512 维 + FP4 存储"),
        ("序列维", "每 m 个 token 压成一条（V4 的 CSA/HCA）", "V4.1：编码器 m = 2，解码器 m = 1"),
        ("层维", "CLA 跨层共享 KV；IndexCache/YOIO 共享索引；HySparse", "V4.1：4 个 Full 层的缓存供 38 层使用")]
for i, (k, a, b) in enumerate(axes):
    y = by + 64 + i * 54
    P.append(chip(rx + 22, y - 4, 96, 40, k, "#FFFFFF", BLUE, BLUE, 14, 800))
    P.append(text(rx + 134, y + 10, a, 12.5, fill=INK))
    P.append(text(rx + 134, y + 30, b, 12.5, fill=BLUE, weight=700))
P.append(text(rx + 22, by + 226, "论文的判断：已有工作都只覆盖其中一两个维度；CSA2 把三者一起用上", 12, fill=MUTED))

P.append(footer(2))
render("02-csa2-modes", "".join(P))
