"""06 · 实验：WMT14（表 1）、BERT 预训练（图 3 左）、GLUE（表 2）、中文长文本（表 3–5）"""
from lib import *

GRAY = "#94A3B8"
P = []
P.append(header("实验：收敛更快、长文本更好，但 GLUE 上并非全面领先",
                "橙 = 用了 RoPE 的 RoFormer；灰 = 对照基线。全部实验在两台 4×V100 云服务器上完成（§4）。数值取自表 1–5，曲线为图中读数",
                6, "关键结果 · §4.1–4.5"))

# ---------- A: WMT14 ----------
ax, ay, aw, ah = 60, 172, 380, 300
P.append(rect(ax, ay, aw, ah, "#FFFFFF", LINE, 1.2, 12))
P.append(text(ax + 22, ay + 32, "表 1：WMT14 英→德翻译", 15.5, weight=700))
P.append(text(ax + 22, ay + 54, "BLEU，测试集；越高越好", 12.5, fill=MUTED))
for i, (n, v, col) in enumerate([("Transformer-base", 27.3, GRAY), ("RoFormer", 27.5, ORANGE)]):
    y = ay + 84 + i * 56
    P.append(text(ax + 22, y + 18, n, 14, weight=700, fill=INK if i == 0 else ORANGE))
    w = (v - 26.0) / 2.0 * 200
    P.append(rect(ax + 22, y + 26, w, 18, col, col, 1, 3))
    P.append(text(ax + 22 + w + 8, y + 41, f"{v}", 15, weight=800, family=MONO, fill=col if i else INK))
P.append(text(ax + 22, ay + 222, "横轴从 26.0 起，差 0.2 BLEU", 12, fill=MUTED))
P.append(text(ax + 22, ay + 248, ["约 450 万句对 · 联合 BPE 3.7 万词表 · fairseq", "最后 5 个 checkpoint 平均 · beam 4 · 长度惩罚 0.6"], 12, lh=1.5, fill=MUTED))

# ---------- B: BERT pretraining ----------
bx, by, bw, bh = 456, 172, 460, 300
P.append(rect(bx, by, bw, bh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(bx + 22, by + 32, "BERT 预训练：MLM loss（图 3 左）", 15.5, weight=700))
P.append(text(bx + 22, by + 54, "把 bert-base-uncased 的正弦位置编码换成 RoPE", 12.5, fill=MUTED))
px0, px1, py0, py1 = bx + 56, bx + bw - 24, by + 222, by + 76
X = lambda k: px0 + k / 250 * (px1 - px0)
Y = lambda v: py0 - (v - 1.5) / 9 * (py0 - py1)
for v in (2, 4, 6, 8, 10):
    P.append(line(px0, Y(v), px1, Y(v), LINE, 1, dash="3 3"))
    P.append(text(px0 - 8, Y(v) + 4, str(v), 11, anchor="end", fill=MUTED, family=MONO))
P.append(line(px0, py0, px1, py0, LINE, 1.2))
for k in (0, 50, 100, 150, 200, 250):
    P.append(text(X(k), py0 + 16, f"{k}K" if k == 250 else str(k), 11, anchor="middle", fill=MUTED, family=MONO))
BE = [(0, 10), (2, 6.8), (5, 6.4), (9, 5.8), (12, 4.6), (15, 4.0), (20, 3.5), (30, 3.1), (50, 2.7), (100, 2.38), (150, 2.28), (200, 2.2), (250, 2.15)]
RO = [(0, 10), (2, 6.7), (5, 5.3), (10, 4.4), (20, 3.3), (25, 3.0), (50, 2.5), (100, 2.2), (150, 2.1), (200, 2.05), (250, 2.0)]
for pts, col in ((BE, GRAY), (RO, ORANGE)):
    P.append(path("M" + " L".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in pts), col, 2.2))
P.append(text(X(250), Y(2.15) - 10, "BERT ≈ 2.15", 12, anchor="end", fill=MUTED, weight=700))
P.append(text(X(60), Y(5.6), "RoFormer 下降更快", 12.5, fill=ORANGE, weight=700))
P.append(text(bx + 22, by + 266, ["BookCorpus + 维基 · batch 64 · 长度 512 · AdamW lr 1e-5；", "正文写训练 100k 步，但图 3 左横轴画到 250K（图中读数）"], 11.5, lh=1.5, fill=MUTED))

# ---------- C: GLUE ----------
cx, cy, cw, ch = 932, 172, 608, 300
P.append(rect(cx, cy, cw, ch, "#FFFFFF", LINE, 1.2, 12))
P.append(text(cx + 22, cy + 32, "表 2：GLUE 微调（6 个任务，RoFormer 赢 3 个）", 15.5, weight=700))
P.append(text(cx + 22, cy + 54, "MRPC / QQP 用 F1，STS-B 用 Spearman，其余用准确率；开发集", 12.5, fill=MUTED))
hdr_x = [cx + 22, cx + 150, cx + 250, cx + 350, cx + 450]
for t, x in zip(["任务", "BERT", "RoFormer", "差值", ""], hdr_x):
    P.append(text(x, cy + 86, t, 13, weight=700, fill=MUTED))
G = [("MRPC", 88.9, 89.5), ("SST-2", 93.5, 90.7), ("QNLI", 90.5, 88.0), ("STS-B", 85.8, 87.0), ("QQP", 71.2, 86.4),
     ("MNLI-m/mm", "84.6/83.4", "80.2/79.8")]
for i, (t, b, r) in enumerate(G):
    y = cy + 116 + i * 28
    if isinstance(b, str):
        win = False
        diff = "−4.4/−3.6"
    else:
        win = r > b
        diff = f"{r - b:+.1f}".replace("-", "−")
    if win:
        P.append(rect(cx + 12, y - 19, cw - 24, 26, ORANGE_LL, "none", 0, 5))
    P.append(text(hdr_x[0], y, t, 13.5, weight=700))
    P.append(text(hdr_x[1], y, str(b), 13.5, family=MONO, weight=700 if not win else 400))
    P.append(text(hdr_x[2], y, str(r), 13.5, family=MONO, weight=800 if win else 400, fill=ORANGE if win else INK))
    P.append(text(hdr_x[3], y, diff, 13.5, family=MONO, fill=ORANGE if win else MUTED, weight=700))
    P.append(text(hdr_x[4], y, "RoFormer 更好" if win else "BERT 更好", 12.5, fill=ORANGE if win else MUTED))
P.append(text(cx + 22, cy + ch - 14, "差值为自己算。QQP 的 71.2 → 86.4 差距异常大，论文没有解释", 12, fill=MUTED))

# ---------- D: Chinese models ----------
dx, dy, dw, dh = 60, 490, 440, 356
P.append(rect(dx, dy, dw, dh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(dx + 22, dy + 32, "中文长文本（§4.5）· 表 3：参与比较的模型", 15.5, weight=700))
models = [("BERT", "字", "绝对", GRAY), ("WoBERT", "词", "绝对", GRAY), ("NEZHA", "字", "相对", GRAY), ("RoFormer", "词", "RoPE", ORANGE)]
for j, t in enumerate(["模型", "切分粒度", "位置编码"]):
    P.append(text(dx + 22 + j * 140, dy + 70, t, 13, weight=700, fill=MUTED))
for i, (n, tok, pe, col) in enumerate(models):
    y = dy + 102 + i * 32
    if col == ORANGE:
        P.append(rect(dx + 12, y - 21, dw - 24, 30, ORANGE_LL, "none", 0, 5))
    P.append(text(dx + 22, y, n, 14, weight=800, fill=col if col == ORANGE else INK))
    P.append(text(dx + 162, y, tok, 14))
    P.append(text(dx + 302, y, pe, 14, weight=700 if col == ORANGE else 400, fill=col if col == ORANGE else INK))
P.append(text(dx + 22, dy + 250, ["RoFormer = 在 WoBERT 上把绝对位置编码换成 RoPE；", "预训练数据约 34GB（中文维基、新闻、论坛）。",
                                  "下游：CAIL2019-SCM，8964 组最高法案例三元组，", "判断 (A, B) 是否比 (A, C) 更相似；6 : 2 : 2 划分，", "文书大多超过 512 字。"], 12.5, lh=1.55))

# ---------- E: six-stage pretraining ----------
ex, ey, ew, eh = 516, 490, 520, 356
P.append(rect(ex, ey, ew, eh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(ex + 22, ey + 32, "表 4：六阶段预训练，长度上限交替变化", 15.5, weight=700))
P.append(text(ex + 22, ey + 54, "柱高 = MLM 准确率；柱下 = 最大长度 / batch / 步数", 12.5, fill=MUTED))
S = [(512, 256, "200k", 1.73, 65.0), (1536, 256, "12.5k", 1.61, 66.8), (256, 256, "120k", 1.75, 64.6),
     (128, 512, "80k", 1.83, 63.4), (1536, 256, "10k", 1.58, 67.4), (512, 512, "30k", 1.66, 66.2)]
bx0, base_y, bwid = ex + 40, ey + 252, 62
Yb = lambda a: base_y - (a - 62) / 6 * 155
P.append(line(ex + 30, base_y, ex + ew - 20, base_y, LINE, 1.2))
for i, (L, bs, st, loss, acc) in enumerate(S):
    x = bx0 + i * 76
    col = ORANGE if L == 1536 else ORANGE_L
    P.append(rect(x, Yb(acc), bwid, base_y - Yb(acc), col, ORANGE, 1.2, 4))
    P.append(text(x + bwid / 2, Yb(acc) - 8, f"{acc}%", 13, anchor="middle", weight=800, family=MONO, fill=ORANGE if L == 1536 else INK))
    P.append(text(x + bwid / 2, base_y + 18, str(L), 13, anchor="middle", weight=700, family=MONO))
    P.append(text(x + bwid / 2, base_y + 34, f"bs {bs}", 11, anchor="middle", fill=MUTED, family=MONO))
    P.append(text(x + bwid / 2, base_y + 49, f"{st} 步", 11, anchor="middle", fill=MUTED))
    P.append(text(x + bwid / 2, base_y + 65, f"阶段 {i + 1}", 11, anchor="middle", fill=MUTED, weight=700))
P.append(text(ex + 22, ey + eh - 14, "纵轴从 62% 起。长度 1536 的两个阶段准确率最高（深橙），论文据此称 RoPE 适应长文本", 11.5, fill=MUTED))

# ---------- F: CAIL2019-SCM ----------
fx, fy, fw, fh = 1052, 490, 488, 356
P.append(rect(fx, fy, fw, fh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(fx + 22, fy + 32, "表 5：CAIL2019-SCM 准确率", 15.5, weight=700))
P.append(text(fx + 22, fy + 54, "模型名后的数字 = 最大截断长度", 12.5, fill=MUTED))
P.append(text(fx + 240, fy + 86, "验证集", 13, weight=700, fill=MUTED, anchor="middle"))
P.append(text(fx + 390, fy + 86, "测试集", 13, weight=700, fill=MUTED, anchor="middle"))
C = [("BERT-512", 64.13, 67.77, GRAY), ("WoBERT-512", 64.07, 68.10, GRAY), ("RoFormer-512", 64.13, 68.29, ORANGE_L), ("RoFormer-1024", 66.07, 69.79, ORANGE)]
for i, (n, va, te, col) in enumerate(C):
    y = fy + 118 + i * 46
    hl = col in (ORANGE, ORANGE_L)
    P.append(text(fx + 22, y + 6, n, 14, weight=800, fill=ORANGE if col == ORANGE else INK))
    for j, v in enumerate((va, te)):
        x0 = fx + 180 + j * 150
        w = (v - 62) / 9 * 120
        P.append(rect(x0, y - 8, w, 18, col if hl else GRAY, ORANGE if hl else "none", 1 if hl else 0, 3))
        P.append(text(x0 + w + 6, y + 6, f"{v:.2f}", 12.5, family=MONO, weight=700, fill=ORANGE if col == ORANGE else INK))
P.append(text(fx + 22, fy + 298, ["长度 512 时三者接近。RoFormer-1024 比 WoBERT-512：", "测试集 +1.69、验证集 +2.00（自己算；正文写 1.5%）。", "横轴从 62% 起"], 12, lh=1.5, fill=MUTED))
P.append(footer(6))
render("06-experiments", "".join(P))
