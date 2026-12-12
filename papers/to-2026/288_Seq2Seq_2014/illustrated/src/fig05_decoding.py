"""05 · 解码与重排序：beam search（B = 2，示意 log p）、表 1 的 beam 大小对比、1000-best 重排序（表 2）"""
from lib import *

P = []
P.append(header("解码与重排序：简单的 beam search 就够，B = 2 拿到大部分收益",
                "蓝 = 留在 beam 里的假设与单模型；橙 = 已完成的假设、集成与重排序；灰 = 被剪掉的分支与基线。左：§3.2（B = 2，对数概率为示意）；中：表 1；右：表 2",
                5, "解码 · §3.2 / 表 1 / 表 2"))

ty, th = 172, 676
c1w, c2w = 640, 420
c3w = W - 120 - c1w - c2w - 40

# ---------- beam tree ----------
x = 60
P.append(rect(x, ty, c1w, th, "#FFFFFF", LINE, 1.2, 12))
P.append(text(x + 22, ty + 36, "① beam search：T̂ = arg max_{T} p(T|S) 的近似（式 2）", 17, weight=800))
P.append(text(x + 22, ty + 60, "每步把 beam 里每个前缀接上词表中的每个词，只留 log p 最高的 B 个", 13, fill=MUTED))
cols = [x + 30, x + 160, x + 316, x + 476]
for k, lab in enumerate(["开始", "t = 1", "t = 2", "t = 3"]):
    P.append(ctext(cols[k] + 50, ty + 96, lab, 13.5, fill=MUTED, weight=700))


def node(cx_, cy_, label, score, keep, done=False, w=118):
    fill = ORANGE_L if done else (BLUE_LL if keep else PANEL2)
    stroke = ORANGE if done else (BLUE if keep else LINE)
    col = ORANGE if done else (INK if keep else FAINT)
    return (rect(cx_, cy_ - 22, w, 44, fill, stroke, 1.5 if keep or done else 1, 9)
            + ctext(cx_ + w / 2, cy_ - 6, label, 14, fill=col, weight=700, family=MONO)
            + ctext(cx_ + w / 2, cy_ + 12, score, 12, fill=col))


root = (cols[0], ty + 330)
P.append(rect(root[0], root[1] - 22, 90, 44, PANEL2, INK, 1.3, 9))
P.append(ctext(root[0] + 45, root[1], "（空）", 14, weight=700))
l1 = [("le", "−0.5", True, ty + 200), ("la", "−1.4", True, ty + 380), ("un", "−2.0", False, ty + 520)]
for w_, sc_, keep, yy in l1:
    P.append(path(f"M{root[0] + 90},{root[1]} C{cols[1] - 20},{root[1]} {cols[1] - 40},{yy} {cols[1]},{yy}", BLUE if keep else LINE, 1.6))
    P.append(node(cols[1], yy, w_, sc_, keep, w=100))
l2 = [(ty + 200, [("le chat", "−1.2", True, ty + 160), ("le <EOS>", "−2.9", False, ty + 250)]),
      (ty + 380, [("la chatte", "−1.8", True, ty + 350), ("la chat", "−3.1", False, ty + 440)])]
for py_, kids in l2:
    for lab, sc_, keep, yy in kids:
        P.append(path(f"M{cols[1] + 100},{py_} C{cols[2] - 20},{py_} {cols[2] - 30},{yy} {cols[2]},{yy}", BLUE if keep else LINE, 1.6))
        P.append(node(cols[2], yy, lab, sc_, keep, w=130))
l3 = [(ty + 160, "le chat <EOS>", "−1.5", ty + 140), (ty + 350, "la chatte <EOS>", "−2.2", ty + 330)]
for py_, lab, sc_, yy in l3:
    P.append(path(f"M{cols[2] + 130},{py_} C{cols[3] - 20},{py_} {cols[3] - 20},{yy} {cols[3]},{yy}", ORANGE, 1.6))
    P.append(node(cols[3], yy, lab, sc_, True, done=True, w=146))
# finished set
fx, fy = cols[3] - 10, ty + 420
P.append(rect(fx, fy, 150, 130, ORANGE_LL, ORANGE, 1.4, 10, dash="5 4"))
P.append(text(fx + 14, fy + 26, "完成集合", 14, weight=800, fill=ORANGE))
P.append(text(fx + 14, fy + 54, ["le chat −1.5 ✓", "la chatte −2.2"], 13, family=MONO, lh=1.6))
P.append(text(fx + 14, fy + 112, "取 log p 最高者", 12.5, fill=MUTED))
P.append(path(f"M{cols[3] + 65},{ty + 352} L{cols[3] + 65},{fy - 4}", ORANGE, 1.4, arrow=True, dash="4 3"))
P.append(text(x + 22, ty + 604, ["规则（§3.2）：假设一接上 <EOS> 就移出 beam，放进完成集合；",
                                 "灰框 = 被剪掉的前缀。这只是近似搜索，但实现简单"], 13.5, lh=1.55))

# ---------- Table 1 beam sizes ----------
x = 60 + c1w + 20
P.append(rect(x, ty, c2w, th, "#FFFFFF", LINE, 1.2, 12))
P.append(text(x + 22, ty + 36, "② beam 大小（表 1，BLEU）", 17, weight=800))
rows = [("单个倒序，B = 12", 30.59, BLUE), ("5 个集成，B = 1", 33.00, ORANGE),
        ("2 个集成，B = 12", 33.27, ORANGE), ("5 个集成，B = 2", 34.50, ORANGE),
        ("5 个集成，B = 12", 34.81, ORANGE)]
lo, hi = 28, 36
bx0, bw_ = x + 30, c2w - 110
sc = bw_ / (hi - lo)
base_x = bx0 + (33.30 - lo) * sc
P.append(line(base_x, ty + 76, base_x, ty + 460, MUTED, 1.4, dash="5 4"))
for k, (n, v, col) in enumerate(rows):
    yy = ty + 80 + k * 76
    P.append(text(bx0, yy, n, 14, weight=700))
    P.append(rect(bx0, yy + 12, (v - lo) * sc, 26, col if v != 34.50 else mix(ORANGE, "#FFFFFF", 0.2), "none", 0, 4))
    P.append(rect(bx0 + (v - lo) * sc + 4, yy + 14, 50, 22, "#FFFFFF", "none", 0, 3))
    P.append(text(bx0 + (v - lo) * sc + 8, yy + 31, f"{v:.2f}", 14, weight=800, fill=col))
P.append(text(base_x - 4, ty + 478, "SMT 基线 33.30", 12.5, fill=MUTED, anchor="middle"))
P.append(text(x + 22, ty + 520, ["· B = 1（贪心）已经不错，B = 2 拿到大部分收益",
                                 "· 论文表注：5 个集成 + B = 2 比",
                                 "　单个 LSTM + B = 12 更便宜",
                                 "· 横轴从 28 开始"], 13.5, lh=1.6))

# ---------- rescoring ----------
x = 60 + c1w + c2w + 40
P.append(rect(x, ty, c3w, th, ORANGE_LL, ORANGE, 1.3, 12))
P.append(text(x + 22, ty + 36, "③ 1000-best 重排序", 17, weight=800, fill=ORANGE))
P.append(text(x + 22, ty + 60, "SMT 先给 1000 个候选，LSTM 再打一次分", 13, fill=MUTED))
P.append(text(x + 22, ty + 100, "score = ½ · SMT 分 + ½ · log p_{LSTM}", 15, weight=700, family=MATH))
P.append(text(x + 22, ty + 124, "（“took an even average”，§3.2）", 12.5, fill=MUTED))
hdr = ["候选", "SMT", "LSTM", "平均"]
xs = [x + 26, x + 120, x + 190, x + 262]
for c, h in zip(xs, hdr):
    P.append(text(c, ty + 164, h, 12.5, weight=700, fill=MUTED))
ex = [("#1", -10.0, -9.0), ("#2", -10.5, -6.0), ("#3", -11.0, -8.0)]
for k, (n, a, b) in enumerate(ex):
    yy = ty + 192 + k * 28
    avg = (a + b) / 2
    best = n == "#2"
    for c, v in zip(xs, [n, f"{a:.1f}", f"{b:.1f}", f"{avg:.2f}"]):
        P.append(text(c, yy, v, 13.5, family=MONO, weight=800 if best else 400, fill=ORANGE if best else INK))
P.append(text(x + 22, ty + 288, "示意：SMT 原本选 #1，平均后改选 #2", 12.5, fill=MUTED))
res = [("SMT 基线", "33.30"), ("+ 单个正序 LSTM", "35.61"), ("+ 单个倒序 LSTM", "35.85"),
       ("+ 5 个倒序集成", "36.5"), ("WMT ’14 最好结果", "37.0"), ("oracle 重排序上限", "~45")]
for k, (n, v) in enumerate(res):
    yy = ty + 336 + k * 40
    hl = k == 3
    P.append(text(x + 22, yy, n, 14, weight=800 if hl else 500, fill=ORANGE if hl else INK))
    P.append(text(x + c3w - 22, yy, v, 16, weight=800, fill=ORANGE if hl else (MUTED if k in (0, 4, 5) else INK), anchor="end"))
P.append(text(x + 22, ty + 600, ["表 2：重排序后比最好结果只差 0.5 BLEU；", "oracle 指从 1000 个里总选最好的那个"], 13, lh=1.55))

P.append(footer(5))
render("05-decoding-and-rescoring", "".join(P))
