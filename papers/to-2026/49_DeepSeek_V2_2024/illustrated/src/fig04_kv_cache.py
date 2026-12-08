"""04 · KV 缓存账本（表 1、附录 D 表 8/9、§3.2.3）：576 有多小，能力有没有掉，93.3% 怎么来"""
from lib import *

P = []
P.append(header("KV 缓存账本：每层每 token 只存 576 个数，能力还略强于 MHA",
                "灰 = MHA / GQA / MQA 与 DeepSeek 67B；蓝 = MLA。左：同一套形状下的理论账；中：消融证据；右：论文 93.3% 的口径（自己算）",
                4, "核心机制 A · 结果"))

# ================= left: per-layer elements =================
lx, ly, lw = 60, 178, 600
P.append(rect(lx, ly, lw, 520, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 22, ly + 34, "① 每层每 token 要缓存多少个数", 17, weight=700))
P.append(text(lx + 22, ly + 58, "按 V2 的形状算：128 头、每头 128 维（表 1 公式）", 13, fill=MUTED))
rows = [("MHA", "2·n_{h}·d_{h}", 32768, "强", MUTED),
        ("GQA（8 组）", "2·n_{g}·d_{h}", 2048, "中", MUTED),
        ("MQA", "2·d_{h}", 256, "弱", MUTED),
        ("MLA", "d_{c} + d_{h}^{R}", 576, "更强", BLUE)]
maxw = 360
for i, (n, f, v, cap, col) in enumerate(rows):
    y = ly + 100 + i * 92
    P.append(text(lx + 22, y + 18, n, 17, weight=800, fill=col if col == BLUE else INK))
    P.append(text(lx + 22, y + 44, f, 14, family=MATH, fill=MUTED))
    w = max(4, maxw * v / 32768)
    fill = BLUE if col == BLUE else "#CBD5E1"
    P.append(rect(lx + 160, y, w, 34, fill, fill, 1, 4))
    P.append(text(lx + 170 + w, y + 24, f"{v:,}", 17, weight=700, fill=col if col == BLUE else INK))
    P.append(text(lx + 160, y + 58, f"能力（表 1）：{cap}", 13, fill=col if col == BLUE else MUTED))
P.append(rect(lx + 22, ly + 470, lw - 44, 36, BLUE_LL, BLUE, 1.2, 8))
P.append(ctext(lx + lw / 2, ly + 488, "576 = 4.5·d_{h}，相当于只有 2.25 组的 GQA；是 MHA 的 1.76%", 14, weight=700, fill=BLUE))

# ================= middle: ablation evidence =================
mx, my, mw = 680, 178, 420
P.append(rect(mx, my, mw, 520, PANEL, LINE, 1.2, 12))
P.append(text(mx + 22, my + 34, "② 省缓存，有没有掉能力？", 17, weight=700))
P.append(text(mx + 22, my + 62, "表 8 · 7B dense，1.33T token，MMLU", 14, weight=700, fill=MUTED))
vals = [("MQA", 37.9), ("GQA 8 组", 41.2), ("MHA", 45.2)]
for i, (n, v) in enumerate(vals):
    y = my + 80 + i * 36
    P.append(text(mx + 22, y + 20, n, 14))
    w = (v - 30) / 30 * 240
    P.append(rect(mx + 110, y + 4, w, 22, "#CBD5E1", "#CBD5E1", 1, 3))
    P.append(text(mx + 118 + w, y + 21, f"{v}", 14, weight=700))
P.append(text(mx + 22, my + 206, "缓存越省，能力越掉：MHA > GQA > MQA", 13.5, weight=600))

P.append(line(mx + 22, my + 226, mx + mw - 22, my + 226, LINE, 1))
P.append(text(mx + 22, my + 256, "表 9 · MoE 模型，MLA vs MHA", 14, weight=700, fill=MUTED))
hdr = ["", "缓存/token", "BBH", "MMLU"]
xs_ = [mx + 22, mx + 150, mx + 272, mx + 346]
for j, hh in enumerate(hdr):
    P.append(text(xs_[j], my + 288, hh, 13, weight=700, fill=MUTED))
t9 = [("小 · MHA", "110.6K", "37.9", "48.7", INK), ("小 · MLA", "15.6K", "39.0", "50.0", BLUE),
      ("大 · MHA", "860.2K", "46.6", "57.5", INK), ("大 · MLA", "34.6K", "50.7", "59.0", BLUE)]
for i, row in enumerate(t9):
    y = my + 320 + i * 34 + (10 if i >= 2 else 0)
    col = row[4]
    if col == BLUE:
        P.append(rect(mx + 14, y - 22, mw - 28, 30, BLUE_LL, "none", 0, 6))
    for j in range(4):
        P.append(text(xs_[j], y, row[j], 14, weight=700 if col == BLUE else 400, fill=col))
P.append(text(mx + 22, my + 478, ["小 ≈ 16B 总参数 / 1.33T token；大 ≈ 250B / 420B token", "MLA 缓存只有 MHA 的 14% 和 4%，四项基准多数更高"], 12.5, fill=INK, lh=1.5))

# ================= right: 93.3% reconciliation =================
rx, ry, rw = 1120, 178, 420
P.append(rect(rx, ry, rw, 520, BLUE_LL, BLUE, 1.4, 12))
P.append(text(rx + 22, ry + 34, "③ 93.3% 是怎么来的（自己算）", 17, weight=700, fill=BLUE))
P.append(text(rx + 22, ry + 58, "论文只给了结果；按两边的部署形状核对：", 13, fill=MUTED))
P.append(rect(rx + 22, ry + 76, rw - 44, 128, "#FFFFFF", LINE, 1.2, 10))
P.append(text(rx + 40, ry + 104, "DeepSeek 67B（GQA，按 16 bit 存）", 14.5, weight=700))
P.append(text(rx + 40, ry + 134, "95 层 × 2 × 8 组 × 128 = 194,560", 14, family=MONO))
P.append(text(rx + 40, ry + 162, "× 2 字节 ≈ **380 KB / token**", 14.5))
P.append(rect(rx + 22, ry + 216, rw - 44, 128, "#FFFFFF", BLUE, 1.4, 10))
P.append(text(rx + 40, ry + 244, "DeepSeek-V2（MLA，KV 量化到 6 bit）", 14.5, weight=700, fill=BLUE))
P.append(text(rx + 40, ry + 274, "60 层 × 576 = 34,560", 14, family=MONO))
P.append(text(rx + 40, ry + 302, "× 0.75 字节 ≈ **25.3 KB / token**", 14.5, fill=BLUE))
P.append(rect(rx + 22, ry + 358, rw - 44, 64, BLUE, BLUE, 1, 10))
P.append(ctext(rx + rw / 2, ry + 390, "1 − 25.3 / 380 = 93.3%", 22, weight=800, fill="#FFFFFF", family=MATH))
P.append(text(rx + 22, ry + 448, ["只换结构、都用 16 bit：1 − 34,560 / 194,560 = 82.2%", "剩下的差距来自 6 bit 量化。", "所以 93.3% 是“MLA + 量化”的部署口径。"], 13.5, fill=INK, lh=1.5))

# ================= bottom =================
by = 718
P.append(rect(60, by, W - 120, 120, PANEL, "none", 0, 12))
P.append(text(84, by + 34, "放到 128K 上下文里看（一条序列，16 bit，自己算）", 15.5, weight=700))
items = [("同形状 MHA（60 层）", "480 GiB", INK), ("DeepSeek 67B（GQA）", "47.5 GiB", INK),
         ("DeepSeek-V2（MLA）", "8.4 GiB", BLUE), ("V2 再加 6 bit 量化", "3.2 GiB", BLUE)]
for i, (n, v, col) in enumerate(items):
    x = 84 + i * 360
    P.append(text(x, by + 78, v, 28, weight=800, fill=col))
    P.append(text(x, by + 104, n, 14, fill=MUTED))
P.append(footer(4))
render("04-kv-cache-ledger", "".join(P))
