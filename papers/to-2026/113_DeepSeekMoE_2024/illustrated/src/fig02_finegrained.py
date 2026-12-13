"""02 · 细粒度专家切分（§3.1，式 6–8，图 2(b)，图 3 消融）"""
import math
from lib import *

P = []
P.append(header("细粒度专家切分：把一个专家切成 m 份，激活数也乘 m",
                "§3.1。专家总参数、每 token 计算量都不变，变的是“能拼出多少种组合”。灰 = 传统 top-K；橙 = 细粒度切分",
                2, "策略一 · §3.1"))

ty = 172
# ---------- left: how to cut ----------
lw = 640
P.append(card(60, ty, lw, 440, "怎么切：缩小 FFN 中间维度", "标准 FFN：d → d_{ff} → d；切分后每个小专家：d → d_{ff}/m → d"))
ox, oy = 90, ty + 96
# big FFN
P.append(text(ox, oy + 4, "1 个标准专家", 14, weight=700, fill=MUTED))
P.append(rect(ox, oy + 18, 240, 120, PANEL2, MUTED, 1.6, 8))
P.append(ctext(ox + 120, oy + 64, "W_{in}: d × d_{ff}", 15, family=MATH, weight=600))
P.append(ctext(ox + 120, oy + 98, "W_{out}: d_{ff} × d", 15, family=MATH, weight=600))
P.append(arrow(ox + 256, oy + 78, ox + 300, oy + 78, ORANGE, 2.2))
P.append(text(ox + 258, oy + 64, "÷ m", 14, fill=ORANGE, weight=800))
# small FFNs
for k in range(4):
    x = ox + 314 + k * 62
    P.append(rect(x, oy + 18, 54, 120, ORANGE_LL, ORANGE, 1.6, 6))
    P.append(ctext(x + 27, oy + 78, [f"d_{{ff}}", "/4"], 13, family=MATH, weight=700, fill=ORANGE))
P.append(text(ox + 314, oy + 4, "m = 4 个小专家", 14, weight=700, fill=ORANGE))

eqy = oy + 188
P.append(text(80, eqy, "h_{t}^{l} = Σ_{i=1..mN} g_{i,t} · FFN_{i}(u_{t}^{l}) + u_{t}^{l}", 17, family=MATH, weight=600))
P.append(text(80, eqy + 36, "g_{i,t} = s_{i,t}，若 s_{i,t} ∈ Topk({s_{j,t} | 1 ≤ j ≤ mN}, mK)；否则 0", 15, family=MATH))
P.append(text(80, eqy + 64, "（式 6–8；s_{i,t} 仍是对质心的 Softmax，与式 5 相同）", 13.5, fill=MUTED))
s, _ = bullets(80, eqy + 104, ["专家数 N → mN，非零门值 K → mK", "每个小专家参数 1/m，激活 m 倍个数 ⇒ 计算量不变"], lw - 60, 15, weight=500)
P.append(s)

# ---------- right: combinations ----------
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(card(rx, ty, rw, 440, "为什么有用：组合数暴涨", "论文的例子：N = 16，每个专家切成 4 份（§3.1）", accent=ORANGE))
a, b = math.comb(16, 2), math.comb(64, 8)
assert a == 120 and b == 4426165368
rows = [("top-2，16 选 2", "C(16, 2)", f"{a:,}", math.log10(a), FAINT),
        ("细粒度，64 选 8", "C(64, 8)", f"{b:,}", math.log10(b), ORANGE)]
bx, bw = rx + 220, rw - 400
for k, (lab, f, v, lg, col) in enumerate(rows):
    y = ty + 104 + k * 84
    P.append(text(rx + 20, y + 20, lab, 15, weight=700))
    P.append(text(rx + 20, y + 44, f, 14, family=MATH, fill=MUTED))
    P.append(hbar(bx, y + 4, bw, 40, lg / 10, col, v, 17, lcolor=col if col != FAINT else MUTED))
P.append(text(bx, ty + 280, "条长按 log₁₀ 画：120 ≈ 10^{2.1}，4,426,165,368 ≈ 10^{9.6}，相差约 3700 万倍（自己算）", 13, fill=MUTED))
P.append(rect(rx + 20, ty + 306, rw - 40, 112, ORANGE_LL, ORANGE, 1.3, 10))
P.append(text(rx + 40, ty + 338, "论文的解释", 15, weight=800, fill=ORANGE))
P.append(text(rx + 40, ty + 366, wrap("每个 token 能被送到更多专家，多样的知识就能拆开、分别学进不同专家；组合更灵活，知识获取更准确、更有针对性。", rw - 80, 14.5), 14.5, lh=1.5))

# ---------- bottom: ablation fig 3 ----------
by = ty + 460
bh = H - 60 - by
P.append(rect(60, by, W - 120, bh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(84, by + 32, "论文图 3 的消融（2B 规模，总参数与激活参数都相同）：切得越细越好", 16.5, weight=800))
P.append(text(84, by + 56, "柱高为相对最佳模型的归一化分数，读图近似；四个模型依次叠加：GShard → +1 个共享专家 → 切成 2 份 → 切成 4 份；纵轴从 0.5 起，PIQA、ARC-challenge 四者接近未画", 13, fill=MUTED))
cfgs = [("GShard：0 共享 + 16 选 2", FAINT), ("+共享：1 + 15 选 1", BLUE), ("+切 2 份：1 + 31 选 3", "#FDBA74"), ("+切 4 份：1 + 63 选 7", ORANGE)]
data = [("TriviaQA", [0.62, 0.85, 0.93, 1.0]), ("NaturalQuestions", [0.56, 0.79, 0.88, 1.0]),
        ("ARC-easy", [0.89, 0.97, 1.0, 1.0]), ("HellaSwag", [0.92, 0.96, 0.98, 1.0])]
gx0, gy0, gh = 100, by + 90, bh - 120
gw = 230
for j, (name, vals) in enumerate(data):
    x = gx0 + j * (gw + 30)
    for k, v in enumerate(vals):
        hh = (v - 0.5) / 0.5 * gh
        P.append(rect(x + k * 52, gy0 + gh - hh, 44, hh, cfgs[k][1], "none", 0, 3))
        P.append(ctext(x + k * 52 + 22, gy0 + gh - hh - 10, f"{v:.2f}".rstrip("0").rstrip(".") if v != 1 else "1", 11.5, fill=MUTED, weight=600))
    P.append(line(x - 4, gy0 + gh, x + 4 * 52, gy0 + gh, LINE, 1.2))
    P.append(ctext(x + 102, gy0 + gh + 16, name, 13, weight=700))
lx = gx0 + 4 * (gw + 30) + 10
for k, (lab, col) in enumerate(cfgs):
    y = gy0 + k * 27
    P.append(rect(lx, y, 18, 18, col, "none", 0, 3))
    P.append(text(lx + 28, y + 14, lab, 13.5, weight=600))

P.append(footer(2))
render("02-fine-grained", "".join(P))
