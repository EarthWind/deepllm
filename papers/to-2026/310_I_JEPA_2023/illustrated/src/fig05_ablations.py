"""05 · 消融：预测表示 vs 预测像素（表 7），目标大小 / 上下文大小 / 目标数量（表 8–10）"""
from lib import *

P = []
P.append(header("消融：在表示空间预测、目标够大、上下文够大、目标够多",
                "全部是冻结编码器、1% ImageNet（每类约 12–13 张有标签图）线性探测 Top-1；表 8–10 为 ViT-B/16 训练 300 epoch",
                5, "05 · 消融实验"))


def vbars(x, y, w, h, title, sub, rows, vmax, note, best_color=BLUE):
    """rows: [(label, value, is_best)]"""
    out = [rect(x, y, w, h, "#FFFFFF", LINE, 1.2, 12)]
    out.append(text(x + 20, y + 32, title, 17, weight=800))
    out.append(text(x + 20, y + 56, sub, 12.5, fill=MUTED))
    cx0, cy0 = x + 40, y + 86
    ch = h - 196
    base = cy0 + ch
    out.append(line(cx0 - 10, base, x + w - 24, base, INK, 1.2))
    n = len(rows)
    slot = (x + w - 34 - cx0) / n
    bw = min(64, slot * 0.6)
    for i, (lab, v, best) in enumerate(rows):
        bx = cx0 + i * slot + (slot - bw) / 2
        bh = v / vmax * ch
        out.append(rect(bx, base - bh, bw, bh, best_color if best else FAINT, "none", 0, 4))
        out.append(ctext(bx + bw / 2, base - bh - 14, f"{v}", 15, fill=best_color if best else INK, weight=800))
        out.append(ctext(bx + bw / 2, base + 20, lab, 12.5, fill=best_color if best else MUTED, weight=700 if best else 400))
    out.append(text(x + 20, base + 62, wrap(note, w - 40, 13.5), 13.5, fill=INK, lh=1.45))
    return "".join(out)


TOP = 176
# big: table 7
P.append(rect(60, TOP, 560, 652, BLUE_LL, BLUE, 1.8, 12))
P.append(text(80, TOP + 34, "预测表示，还是预测像素？（表 7）", 18, weight=800, fill=INK))
P.append(text(80, TOP + 58, "ViT-L/16；只改预测目标，其余不变", 13, fill=MUTED))
base = TOP + 470
ch = 340
for i, (lab, sub, v, ep, best) in enumerate([("目标编码器输出", "500 epoch", 66.9, 500, True), ("像素", "800 epoch", 40.7, 800, False)]):
    bx = 150 + i * 220
    bh = v / 75 * ch
    P.append(rect(bx, base - bh, 120, bh, BLUE if best else FAINT, "none", 0, 6))
    P.append(ctext(bx + 60, base - bh - 26, f"{v}", 34, fill=BLUE if best else INK, weight=800))
    P.append(ctext(bx + 60, base + 26, lab, 15, fill=BLUE if best else INK, weight=700))
    P.append(ctext(bx + 60, base + 48, sub, 12.5, fill=MUTED))
P.append(line(100, base, 580, base, INK, 1.2))
P.append(text(80, base + 96, wrap("同一套 I-JEPA，只把损失从表示空间搬到像素空间，Top-1 掉了 26.2 个点，像素版还多训了 300 epoch。"
                                 "这是全文支持“在表示空间预测”最直接的证据：目标编码器能把与语义无关的像素细节先丢掉。", 500, 14.5),
              14.5, fill=INK, lh=1.5))

# three small: tables 8-10
X = 650
Wr = W - 60 - X
P.append(vbars(X, TOP, Wr, 318, "目标块面积（表 8）", "上下文 85–100%，4 个目标",
               [("7.5–20%", 19.2, False), ("10–20%", 39.2, False), ("12.5–20%", 42.4, False), ("15–20%", 54.2, True),
                ("20–25%", 38.9, False), ("20–30%", 33.6, False)], 60,
               "太小：靠局部纹理就能猜；太大：上下文剩得太少。15–20% 大约是一个“物体部件”"))
hw = (Wr - 20) / 2
P.append(vbars(X, TOP + 334, hw, 318, "上下文面积（表 9）", "目标 15–20% × 4",
               [("40–100%", 31.2, False), ("65–100%", 47.1, False), ("75–100%", 49.3, False), ("85–100%", 54.2, True)], 60,
               "上下文越大越好"))
P.append(vbars(X + hw + 20, TOP + 334, hw, 318, "目标块数量（表 10）", "目标 15–20%，上下文 85–100%",
               [("1", 9.0, False), ("2", 22.0, False), ("3", 48.5, False), ("4", 54.2, True)], 60,
               "只预测 1 个块几乎学不到东西（9.0）"))
P.append(footer(5))
render("05-ablations", "".join(P))
