"""05 · 更多数据、训得更久（§3.2，§5，Table 4）"""
from lib import *

P = []
P.append(header("更多数据、训得更久：16GB → 160GB，100K → 500K 步，分数一路涨",
                "RoBERTa 配方 + BERT_{LARGE} 结构，批量 8K；每一行叠加上一行的改动（§3.2、§5，Table 4，开发集）",
                5, "§5 数据与训练时长"))

y0 = 176
# ---------------- left: corpora ----------------
lw = 470
P.append(rect(60, y0, lw, 560, "#FFFFFF", LINE, 1.4, 14))
P.append(text(84, y0 + 36, "① 五个英文语料，共 160GB+（§3.2）", 18, weight=700))
P.append(text(84, y0 + 60, "未压缩文本大小", 13, fill=MUTED))
corp = [("BookCorpus + 英文维基", 16, "BERT 原始语料", BLUE, BLUE_L),
        ("CC-News", 76, "作者新收集：CommonCrawl 新闻，6300 万篇，2016.9–2019.2", ORANGE, ORANGE_L),
        ("OpenWebText", 38, "WebText 的开源复刻：Reddit ≥3 赞外链", ORANGE, ORANGE_L),
        ("Stories", 31, "CommonCrawl 中风格接近 Winograd 故事的子集", ORANGE, ORANGE_L)]
scale = 3.6
yy = y0 + 84
for nm, gb, note, col, fill in corp:
    P.append(text(84, yy + 18, nm, 15, weight=700, fill=col))
    P.append(rect(84, yy + 28, gb * scale, 26, fill, col, 1.2, 5))
    P.append(text(84 + gb * scale + 8, yy + 47, f"{gb}GB", 14, weight=700, fill=col))
    P.append(text(84, yy + 74, note, 12, fill=MUTED))
    yy += 104
P.append(line(84, y0 + 506, 84 + lw - 48, y0 + 506, LINE, 1.2))
P.append(segs(84, y0 + 536, [("合计约 161GB，", INK, 700), ("是 BERT 的 10 倍；XLNet 用了 126GB", MUTED, 400)], 14))

# ---------------- right: Table 4 small multiples ----------------
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(rect(rx, y0, rw, 560, BLUE_LL, BLUE, 1.5, 14))
P.append(text(rx + 22, y0 + 36, "② 累加数据与步数（Table 4）", 18, weight=700, fill=BLUE))
leg = [("RoBERTa 各阶段", ORANGE, None), ("BERT_{LARGE}（13GB · 256 × 1M）", MUTED, "6 4"),
       ("XLNet_{LARGE} + 数据（126GB · 2K × 500K）", INK, "2 3")]
lgx = rx + 22
for nm, col, dash in leg:
    if dash:
        P.append(line(lgx, y0 + 62, lgx + 26, y0 + 62, col, 2.2, dash=dash))
    else:
        P.append(rect(lgx, y0 + 55, 26, 14, ORANGE, "none", 0, 3))
    P.append(text(lgx + 34, y0 + 67, nm, 12.5))
    lgx += estimate_width(nm, 12.5) + 64

stages = ["16GB\n100K", "160GB\n100K", "160GB\n300K", "160GB\n500K"]
metrics = [("SQuAD 2.0 F1", [87.3, 87.7, 88.7, 89.4], 81.8, 88.8, 80, 90.5),
           ("MNLI-m", [89.0, 89.3, 90.0, 90.2], 86.6, 89.8, 85, 91),
           ("SST-2", [95.3, 95.6, 96.1, 96.4], 93.7, 95.6, 93, 97)]
pw = (rw - 44 - 40) / 3
for m, (nm, vals, bert, xl, lo, hi) in enumerate(metrics):
    px = rx + 22 + m * (pw + 20)
    py, ph = y0 + 96, 400
    P.append(rect(px, py, pw, ph, "#FFFFFF", LINE, 1.2, 10))
    P.append(text(px + 16, py + 28, nm, 15, weight=700))
    P.append(text(px + pw - 14, py + 28, f"轴从 {lo} 起", 11, fill=FAINT, anchor="end"))
    gx, gy, gw, gh = px + 20, py + 80, pw - 40, 230
    Y = lambda v: gy + gh - gh * (v - lo) / (hi - lo)
    bwid = gw / 4 - 14
    P.append(line(gx, Y(bert), gx + gw, Y(bert), MUTED, 2, dash="6 4"))
    P.append(line(gx, Y(xl), gx + gw, Y(xl), INK, 2, dash="2 3"))
    for k, v in enumerate(vals):
        bx = gx + k * (gw / 4) + 7
        P.append(rect(bx, Y(v), bwid, gy + gh - Y(v), mix(ORANGE_L, ORANGE, 0.25 + 0.25 * k), "none", 0, 4))
        P.append(rect(bx + bwid / 2 - 20, Y(v) - 25, 40, 22, "#FFFFFF", "none", 0, 4))
        P.append(text(bx + bwid / 2, Y(v) - 8, f"{v}", 13, anchor="middle", weight=700,
                      fill=ORANGE if k == 3 else INK))
        a, b_ = stages[k].split("\n")
        P.append(text(bx + bwid / 2, gy + gh + 22, [a, b_], 11, anchor="middle", lh=1.3,
                      fill=INK if k else BLUE))
    P.append(segs(px + 16, py + 52, [(f"BERT {bert}", MUTED, 700), ("  ·  ", FAINT, 400), (f"XLNet+数据 {xl}", INK, 700)], 12))
    P.append(line(gx, gy + gh, gx + gw, gy + gh, INK, 1.2))
    P.append(text(px + 16, py + ph - 14, f"相对 BERT_{{LARGE}}：+{vals[-1] - bert:.1f}", 13, weight=700, fill=ORANGE))
P.append(text(rx + 22, y0 + 540, "第一根柱（16GB）已大幅超过 BERT_{LARGE}：同样的数据，只换配方就够了。", 13, fill=BLUE, weight=700))

# ---------------- bottom ----------------
cy = 754
fw = (W - 120 - 40) / 3
finds = [("同数据先赢一大截", ["书 + 维基、100K 步：SQuAD 2.0 87.3，", "比 BERT_{LARGE} 的 81.8 高 5.5"]),
         ("数据多了继续涨", ["160GB 后三项全升；论文注明", "数据“量”和“多样性”混在一起，未拆开"]),
         ("训更久还在涨，未见过拟合", ["300K、500K 步在多数任务上超过", "XLNet_{LARGE}；100K 步 ≈ 1024 张 V100 一天"])]
for i, (a, b_) in enumerate(finds):
    x = 60 + i * (fw + 20)
    P.append(rect(x, cy, fw, 100, PANEL, LINE, 1.2, 12))
    P.append(text(x + 20, cy + 32, a, 16, weight=700, fill=ORANGE if i else BLUE))
    P.append(text(x + 20, cy + 60, b_, 13.5, lh=1.5))

P.append(footer(5))
render("05-data-and-steps", "".join(P))
