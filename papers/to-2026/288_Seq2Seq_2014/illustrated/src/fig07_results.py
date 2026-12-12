"""07 · 结果与训练：表 1 / 表 2 条形图 + §3.4 训练配方 + §3.5 8 GPU 并行 + 局限"""
from lib import *

P = []
P.append(header("结果与训练：纯神经直接翻译第一次大幅超过短语系统基线",
                "WMT ’14 英→法 ntst14，cased BLEU（multi-bleu.pl）。灰 = 其他系统；蓝 = 单个 LSTM；橙 = 倒序 LSTM 集成",
                7, "实验 · §3.1 / §3.4–§3.6 / 表 1 / 表 2 / §5"))

ty, th = 172, 676
lw = 760
x = 60
P.append(rect(x, ty, lw, th, "#FFFFFF", LINE, 1.2, 12))
P.append(text(x + 22, ty + 34, "① 表 1（直接翻译）与表 2（与 SMT 结合）", 17, weight=800))
P.append(text(x + 22, ty + 56, "横轴从 24 开始；虚线 = SMT 基线 33.30", 12.5, fill=MUTED))
rows = [("表 1", None, None),
        ("Bahdanau et al. [2]", 28.45, FAINT), ("单个正序 LSTM, B=12", 26.17, mix(BLUE, "#FFFFFF", 0.45)),
        ("单个倒序 LSTM, B=12", 30.59, BLUE), ("5 个倒序集成, B=1", 33.00, ORANGE),
        ("2 个倒序集成, B=12", 33.27, ORANGE), ("5 个倒序集成, B=2", 34.50, ORANGE), ("5 个倒序集成, B=12", 34.81, ORANGE),
        ("表 2", None, None),
        ("Cho et al. [5]", 34.54, FAINT), ("重排序：单个正序", 35.61, mix(BLUE, "#FFFFFF", 0.45)),
        ("重排序：单个倒序", 35.85, BLUE), ("重排序：5 个倒序集成", 36.5, ORANGE), ("WMT ’14 最好结果 [9]", 37.0, FAINT)]
lo, hi = 24, 38
bx0 = x + 230
bw_ = lw - 320
sc = bw_ / (hi - lo)
yy = ty + 84
top = yy
LAB = []
for n, v, col in rows:
    if v is None:
        P.append(text(x + 22, yy + 16, n, 14, weight=800, fill=MUTED))
        yy += 30
        continue
    P.append(text(bx0 - 12, yy + 17, n, 13.5, weight=700 if col == ORANGE else 500, anchor="end"))
    P.append(rect(bx0, yy + 2, (v - lo) * sc, 20, col, "none", 0, 3))
    LAB.append(rect(bx0 + (v - lo) * sc + 4, yy + 3, 48, 19, "#FFFFFF", "none", 0, 3))
    LAB.append(text(bx0 + (v - lo) * sc + 8, yy + 18, f"{v:.2f}" if v not in (36.5, 37.0) else f"{v:.1f}", 13, weight=800,
                  fill=col if col != FAINT else MUTED))
    yy += 34
base = bx0 + (33.30 - lo) * sc
P.append(line(base, top, base, yy, MUTED, 1.3, dash="5 4"))
P.extend(LAB)
for v in (24, 28, 32, 36):
    P.append(ctext(bx0 + (v - lo) * sc, yy + 12, str(v), 12, fill=MUTED))
P.append(text(x + 22, ty + th - 46, ["直接翻译：34.81 > 33.30，尽管 80k 词表外的词一律算错（§3.6）；",
                                     "重排序 36.5，离 WMT ’14 最好结果 37.0 只差 0.5"], 13.5, weight=600, lh=1.5))

# ---------- right top: training recipe ----------
rx = 60 + lw + 20
rw = W - 60 - rx
rh1 = 300
P.append(rect(rx, ty, rw, rh1, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 22, ty + 34, "② 训练配方（§3.1、§3.4）", 17, weight=800))
recipe = [("数据", "WMT ’14 子集：12M 句对，348M 法语词 / 304M 英语词"),
          ("词表", "源 160,000，目标 80,000；其余词记为 UNK"),
          ("初始化", "全部参数取 U(−0.08, 0.08)"),
          ("优化", "SGD 无 momentum，lr 0.7；5 个 epoch 后每半个 epoch 减半，共 7.5 epoch"),
          ("batch", "128 句，梯度除以 128；s = ‖g‖_{2} > 5 时 g ← 5g / s"),
          ("分桶", "同一 batch 的句子长度相近 → 提速 2 倍")]
for k, (a, b) in enumerate(recipe):
    yy = ty + 70 + k * 37
    P.append(text(rx + 22, yy, a, 14, weight=800, fill=BLUE))
    P.append(text(rx + 96, yy, b, 13.5))

# ---------- right middle: 8 GPUs ----------
gy = ty + rh1 + 16
gh = 190
P.append(rect(rx, gy, rw, gh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 22, gy + 32, "③ 8 GPU 并行（§3.5）", 17, weight=800))
cw_ = (rw - 44 - 3 * 10) / 4
for k in range(4):
    P.append(box(rx + 22 + k * (cw_ + 10), gy + 48, cw_, 44, f"GPU {k + 1}", 13.5, fill=BLUE_LL, stroke=BLUE, color=BLUE,
                 sub=f"LSTM 第 {k + 1} 层", sub_size=11.5))
    P.append(box(rx + 22 + k * (cw_ + 10), gy + 100, cw_, 44, f"GPU {k + 5}", 13.5, fill=ORANGE_LL, stroke=ORANGE, color=ORANGE,
                 sub="1000 × 20000", sub_size=11.5))
P.append(text(rx + 22, gy + 170, "单卡约 1,700 词/秒 → 8 卡 6,300 词/秒（batch 128），训练约 10 天", 13.5, weight=600))

# ---------- right bottom: limitations ----------
ly = gy + gh + 16
lh = ty + th - ly
P.append(rect(rx, ly, rw, lh, ORANGE_LL, ORANGE, 1.3, 12))
P.append(text(rx + 22, ly + 32, "④ 局限", 17, weight=800, fill=ORANGE))
P.append(text(rx + 22, ly + 60, ["· 词表固定 80k：未登录词无法翻译（论文自己点明）",
                                 "· 直接翻译仍低于 WMT ’14 最好系统（34.81 vs 37.0）",
                                 "· 倒序为什么有效，论文没有完整解释",
                                 "· 只在英→法一个语言对上实验；整句只经过一个 8000 维向量"], 13.5, lh=1.6))

P.append(footer(7))
render("07-results-and-training", "".join(P))
