"""00 · 封面：一句话贡献 + 两组位置的旋转示意 + 论文声称的三个性质"""
from lib import *

P = []
P.append(text(60, 92, "论文方法图解 · 共 8 张", 17, fill=MUTED, weight=700))
P.append(text(60, 152, "RoFormer / RoPE", 46, weight=800))
P.append(text(60, 210, "把位置写成旋转角，点积里只剩相对距离", 27, weight=600))
P.append(text(60, 244, "Su, Lu, Pan, Murtadha, Wen, Liu（追一科技）· arXiv 2021-04-20（v1）/ 2023-11-08（v5）· 旋转位置编码", 13.5, fill=MUTED))

P.append(rect(60, 272, 660, 214, PANEL, LINE, 1.4, 12))
P.append(text(84, 306, "一句话", 15, weight=700))
P.append(text(84, 342, ["不再把位置向量**加**到词向量上，而是按绝对位置 m、n 分别把",
                        "query 和 key **旋转** mθ、nθ 角。旋转不改变长度，两者做点积时",
                        "公共的转角被消掉，结果只依赖相对距离 m − n。把 d 维拆成 d/2",
                        "个二维平面、每个平面用不同的转速 θ_{i}，就得到 RoPE；",
                        "装了 RoPE 的 Transformer 叫 RoFormer。"], 16.5, lh=1.6))

P.append(text(60, 520, "目录", 15, weight=700, fill=MUTED))
toc = ["01 问题与目标：加法式 vs 乘法式", "02 二维情形：复数乘 e^{imθ}",
       "03 一般形式：d/2 个旋转平面", "04 远程衰减：Abel 变换的上界",
       "05 线性注意力：只转分子", "06 实验：翻译、BERT、GLUE、中文长文本",
       "07 来龙去脉与局限"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 340, 548 + row * 26, t, 14.5))

# right panel: two dials
rx, ry, rw, rh = 770, 60, 770, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "同一对词，整体平移位置，夹角不变", 18, weight=700))
P.append(text(rx + 24, ry + 64, "二维示意（θ = 25°）：q 转 mθ，k 转 nθ；蓝 = 旋转后，灰虚线 = 未编码的 W_{q}x、W_{k}x", 13.5, fill=MUTED))

TH = 25
Q0, K0 = 20, 70


def panel(cx, cy, m, n):
    out = [dial(cx, cy, 150)]
    out.append(vec(cx, cy, 150, Q0, "#94A3B8", 2, dash="6 4"))
    out.append(vec(cx, cy, 130, K0, "#94A3B8", 2, dash="6 4"))
    qa, ka = Q0 + m * TH, K0 + n * TH
    out.append(arc(cx, cy, 180, Q0, qa, BLUE, 1.4, arrow=True, dash="3 3"))
    tx, ty = polar(cx, cy, 200, (Q0 + qa) / 2)
    out.append(ctext(tx, ty, f"mθ", 13, fill=BLUE, weight=700))
    out.append(vec(cx, cy, 150, qa, BLUE, 3.2))
    out.append(vec(cx, cy, 130, ka, BLUE, 3.2))
    out.append(arc(cx, cy, 52, qa, ka, ORANGE, 2.2))
    lx, ly = polar(cx, cy, 72, (qa + ka) / 2)
    out.append(ctext(lx, ly, "Δ", 16, fill=ORANGE, weight=800))
    x, y = polar(cx, cy, 164, qa - 9)
    out.append(ctext(x, y, f"q_{{{m}}}", 17, fill=BLUE, weight=800))
    x, y = polar(cx, cy, 150, ka)
    out.append(ctext(x, y, f"k_{{{n}}}", 17, fill=BLUE, weight=800))
    out.append(text(cx, cy + 222, f"m = {m}, n = {n}：q 转 {m * TH}°，k 转 {n * TH}°", 15, anchor="middle", weight=700))
    out.append(text(cx, cy + 248, f"夹角 Δ = 50° + (n − m)·θ = {50 + (n - m) * TH}°", 14, anchor="middle", fill=ORANGE, weight=700))
    return "".join(out)


P.append(panel(rx + 200, ry + 300, 1, 3))
P.append(panel(rx + 570, ry + 300, 4, 6))
P.append(line(rx + 385, ry + 100, rx + 385, ry + 590, LINE, 1.2, dash="4 4"))

# property cards
cy = 716
stats = [("长度灵活", "sequence length flexibility", "没有位置表，任意 m 都能算出旋转角", BLUE),
         ("远程衰减", "decaying inter-token dependency", "多频率相位相消（§3.4.3，见第 4 页）", ORANGE),
         ("线性注意力", "linear self-attention + 相对位置", "只转 φ(q)、φ(k)，不碰 N×N 矩阵", BLUE),
         ("0 参数", "不新增可训练参数", "θ_{i} = 10000^{−2(i−1)/d} 是固定常数", INK)]
cw = (W - 120 - 3 * 20) / 4
for i, (big, lab, sub, col) in enumerate(stats):
    x = 60 + i * (cw + 20)
    P.append(rect(x, cy, cw, 124, "#FFFFFF", LINE, 1.2, 12))
    P.append(text(x + 22, cy + 50, big, 30, weight=800, fill=col))
    P.append(text(x + 22, cy + 84, lab, 15, weight=600))
    P.append(text(x + 22, cy + 110, sub, 13, fill=MUTED))
P.append(text(60, 700, "论文摘要声称的三个性质 + 一个工程事实", 13, fill=MUTED, weight=600))

P.append(text(60, H - 22, SOURCE, 13, fill=FAINT))
P.append(text(W - 60, H - 22, f"00 / {TOTAL_PAGES:02d}", 15, fill=MUTED, weight=600, anchor="end"))
render("00-cover", "".join(P))
