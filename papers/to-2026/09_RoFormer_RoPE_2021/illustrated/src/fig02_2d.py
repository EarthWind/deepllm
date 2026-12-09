"""02 · 二维情形：复数乘 e^{imθ}（式 12–13）与 §3.4.1 的推导梗概（式 20–33）"""
from lib import *

P = []
P.append(header("二维情形：把 q、k 看成复数，位置 m 就是乘上 e^{imθ}",
                "蓝 = 旋转；橙 = 转速 θ 与位置相关的角度。d = 2 时论文先解出式 11，再推广到任意偶数维（第 3 页）",
                2, "方法 · §3.2.1 + §3.4.1"))


def bracket_matrix(x, y, cells, cw, rh, size=16, color=INK, family=MATH):
    """cells: list of rows; (x, y) = top-left. Returns svg, width."""
    rows, cols = len(cells), len(cells[0])
    w, h = cols * cw, rows * rh
    out = [path(f"M{x + 8},{y} L{x},{y} L{x},{y + h} L{x + 8},{y + h}", color, 1.6),
           path(f"M{x + w - 8},{y} L{x + w},{y} L{x + w},{y + h} L{x + w - 8},{y + h}", color, 1.6)]
    for r in range(rows):
        for c in range(cols):
            out.append(ctext(x + c * cw + cw / 2, y + r * rh + rh / 2, cells[r][c], size, fill=color, family=family))
    return "".join(out), w


# ---------- left: the solution ----------
lx, ly, lw, lh = 60, 178, 520, 540
P.append(rect(lx, ly, lw, lh, BLUE_LL, BLUE, 1.4, 12))
P.append(text(lx + 22, ly + 34, "论文给出的解（式 12）", 17, weight=700, fill=BLUE))
P.append(text(lx + 22, ly + 76, "f_{q}(x_{m}, m) = (W_{q}x_{m}) e^{imθ}", 18, family=MATH, weight=600))
P.append(text(lx + 22, ly + 114, "f_{k}(x_{n}, n) = (W_{k}x_{n}) e^{inθ}", 18, family=MATH, weight=600))
P.append(text(lx + 22, ly + 152, "g = Re[ (W_{q}x_{m}) (W_{k}x_{n})^{*} e^{i(m−n)θ} ]", 18, family=MATH, weight=600))
P.append(text(lx + 22, ly + 182, "Re = 取实部；* = 复共轭；θ 是预设的非零常数，不训练", 13.5, fill=MUTED))
P.append(line(lx + 22, ly + 204, lx + lw - 22, ly + 204, BLUE_L, 1.4))
P.append(text(lx + 22, ly + 236, "写成实矩阵（式 13）：先投影，再旋转 mθ", 15.5, weight=700))
mx, my = lx + 22, ly + 262
P.append(text(mx, my + 52, "f_{q,k} =", 17, family=MATH))
s, w1 = bracket_matrix(mx + 82, my, [["cos mθ", "−sin mθ"], ["sin mθ", "cos mθ"]], 82, 46, 16, BLUE)
P.append(s)
s, w2 = bracket_matrix(mx + 82 + w1 + 12, my, [["W^{(11)}", "W^{(12)}"], ["W^{(21)}", "W^{(22)}"]], 66, 46, 15, INK)
P.append(s)
s, w3 = bracket_matrix(mx + 82 + w1 + 12 + w2 + 12, my, [["x^{(1)}_{m}"], ["x^{(2)}_{m}"]], 54, 46, 15, INK)
P.append(s)
P.append(text(mx + 82 + w1 / 2, my + 118, "旋转 R(mθ)", 13, anchor="middle", fill=BLUE, weight=700))
P.append(text(mx + 82 + w1 + 12 + w2 / 2, my + 118, "W_{q} 或 W_{k}", 13, anchor="middle", fill=MUTED, weight=700))
P.append(text(mx + 82 + w1 + 24 + w2 + w3 / 2, my + 118, "x_{m}", 13, anchor="middle", fill=MUTED, weight=700))
P.append(line(lx + 22, ly + 404, lx + lw - 22, ly + 404, BLUE_L, 1.4))
P.append(text(lx + 22, ly + 436, "为什么这样就够了", 15.5, weight=700))
P.append(text(lx + 22, ly + 466, ["复数 z·e^{iφ} 就是把 z 在平面上转 φ，长度不变。",
                                  "q 转 mθ、k 转 nθ；内积取 q·k^{*}，两个角相减，",
                                  "只剩 (m − n)θ。"], 14.5, lh=1.6))

# ---------- middle: derivation ----------
mx0, my0, mw, mh = 600, 178, 480, 540
P.append(rect(mx0, my0, mw, mh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(mx0 + 22, my0 + 34, "这个解怎么来的（§3.4.1 推导梗概）", 17, weight=700))
steps = [
    ("拆成模长与角度", "式 23", ["f_{q} = R_{q}(x, m)·e^{iΘq(x, m)}，f_{k}、g 同理；", "内积条件拆成：模长相乘、角度相减"]),
    ("令 m = n：模长与位置无关", "式 26a–27", ["R_{q}(x, m) = ‖q‖，R_{k}(x, n) = ‖k‖", "位置不改变长度 → 只能改角度"]),
    ("角度 = 原角度 + 只依赖位置的 ϕ(m)", "式 26b–28", ["Θ_{f}(x, m) = ϕ(m) + θ_{q,k}", "ϕ(m) 与词向量无关"]),
    ("令 n = m + 1：ϕ 是等差数列", "式 29–30", ["ϕ(m+1) − ϕ(m) = 常数", "⇒ ϕ(m) = mθ + γ"]),
    ("取初值 q = W_{q}x_{m}、k = W_{k}x_{n}，γ = 0", "式 32–33", ["得到式 12：f_{q} = (W_{q}x_{m}) e^{imθ}"]),
]
for i, (t, eq, ls) in enumerate(steps):
    y = my0 + 80 + i * 92
    P.append(step_badge(mx0 + 38, y - 5, i + 1, BLUE if i == 4 else INK, 13))
    P.append(text(mx0 + 62, y, t, 15, weight=700, fill=BLUE if i == 4 else INK))
    P.append(text(mx0 + mw - 22, y, eq, 12.5, anchor="end", fill=MUTED, weight=700))
    P.append(text(mx0 + 62, y + 26, ls, 13.5, family=FONT, lh=1.5, fill=INK))
    if i < 4:
        P.append(arrow(mx0 + 38, y + 12, mx0 + 38, y + 72, LINE, 1.4))

# ---------- right: clock ----------
rx, ry, rw, rh = 1100, 178, 440, 540
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 22, ry + 34, "位置像时钟：每前进一格多转 θ", 17, weight=700))
P.append(text(rx + 22, ry + 58, "示意：θ = 30°，q 在 m = 1，k 在 n = 4", 13, fill=MUTED))
cx, cy, R = rx + 220, ry + 296, 150
P.append(dial(cx, cy, R))
base = 10
for k in range(0, 6):
    a = base + k * 30
    x, y = polar(cx, cy, R + 20, a)
    P.append(ctext(x, y, str(k), 12, fill=ORANGE, weight=700))
    if k not in (1, 4):
        P.append(vec(cx, cy, R - 10, a, "#CBD5E1", 1.4))
P.append(vec(cx, cy, R - 10, base + 30, BLUE, 3.2))
P.append(vec(cx, cy, R - 36, base + 120, BLUE, 3.2))
x, y = polar(cx, cy, R - 10 + 2, base + 30 - 9)
P.append(ctext(x, y, "q_{m}", 16, fill=BLUE, weight=800))
x, y = polar(cx, cy, R - 36, base + 120 + 12)
P.append(ctext(x, y, "k_{n}", 16, fill=BLUE, weight=800))
P.append(arc(cx, cy, 60, base + 30, base + 120, ORANGE, 2.2, arrow=True))
x, y = polar(cx, cy, 86, base + 75)
P.append(ctext(x, y, "(n − m)θ", 14, fill=ORANGE, weight=800))
P.append(text(rx + 22, ry + 80, "橙色数字 = 位置；灰色细箭头 = 同一向量放在其他位置", 13, fill=MUTED))
P.append(text(rx + 22, ry + rh - 52, ["为了看清，示意里 q、k 未编码时同向；", "一般情况下夹角 = 原夹角 + (n − m)θ。"], 13.5, lh=1.55))

# ---------- bottom ----------
by = 736
P.append(rect(60, by, W - 120, 108, PANEL, "none", 0, 12))
cards = [("模长不动", "‖R(mθ)·q‖ = ‖q‖：位置只改方向，不放大也不缩小", BLUE),
         ("只看相对", "把 m、n 同时加 c，q·k 不变：得分只依赖 m − n", BLUE),
         ("θ 是常数", "论文的推导只要求 θ ≠ 0；θ 取多大留给一般形式（第 3 页）", ORANGE)]
for i, (t, s, col) in enumerate(cards):
    x = 84 + i * 492
    P.append(text(x, by + 40, t, 20, weight=800, fill=col))
    P.append(text(x, by + 74, s, 13.5, fill=INK))
P.append(footer(2))
render("02-2d-rotation", "".join(P))
