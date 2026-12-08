"""04 · 五种门 + 三种激活：门路上的函数形状（式 3、5、6）"""
from lib import *
import math

P = []
P.append(header("五种门、三种激活：同一个函数，放在不同位置",
                "上排：只换激活的单矩阵 FFN（橙线）；下排：门控 FFN 门路上用的函数（橙线），蓝框 = 带门控。横轴 z ∈ [−3, 3]",
                4, "变体一览 · 式 3、5、6"))

def sig(z):
    return 1 / (1 + math.exp(-z))

fns = {
    "ReLU": lambda z: max(0.0, z),
    "GELU": lambda z: 0.5 * z * (1 + math.erf(z / math.sqrt(2))),
    "Swish": lambda z: z * sig(z),
    "sigmoid": sig,
    "identity": lambda z: z,
}

def plot(x, y, w, h, fn, title, sub, boxed, note):
    out = [rect(x, y, w, h, BLUE_LL if boxed else PANEL, BLUE if boxed else LINE, 1.6 if boxed else 1.2, 10)]
    out.append(text(x + 16, y + 30, title, 18, weight=800, fill=BLUE if boxed else INK))
    out.append(text(x + 16, y + 54, sub, 13.5, family=MATH, fill=MUTED))
    px, py, pw, ph = x + 22, y + 72, w - 44, h - 128
    out.append(rect(px, py, pw, ph, "#FFFFFF", LINE, 1, 4))
    # axes: z in [-3,3], f in [-1, 3]
    X = lambda z: px + (z + 3) / 6 * pw
    Y = lambda f: py + ph - (f + 1) / 4 * ph
    out.append(line(px, Y(0), px + pw, Y(0), FAINT, 1))
    out.append(line(X(0), py, X(0), py + ph, FAINT, 1))
    pts = []
    for k in range(121):
        z = -3 + 6 * k / 120
        f = fn(z)
        if -1.0 <= f <= 3.0:
            pts.append(f"{X(z):.1f},{Y(f):.1f}")
    out.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{ORANGE}" stroke-width="3" stroke-linejoin="round"/>')
    out.append(text(x + 16, y + h - 24, note, 12.5, fill=INK))
    return "".join(out)

# top row: activations only
top = [("ReLU", "max(xW_{1}, 0)W_{2}", "ReLU", "基线 · 1.677"),
       ("GELU", "GELU(xW_{1})W_{2}", "GELU", "1.679 · 与基线持平"),
       ("Swish", "Swish_{1}(xW_{1})W_{2}", "Swish", "1.683 · 略差")]
w3, h3 = 300, 250
for i, (n, f, k, note) in enumerate(top):
    P.append(plot(60 + i * (w3 + 16), 178, w3, h3, fns[k], f"FFN_{{{n}}}", f, False, note))
P.append(rect(60 + 3 * (w3 + 16), 178, 1540 - (60 + 3 * (w3 + 16)), h3, "#FFFFFF", LINE, 1.2, 10))
tx = 60 + 3 * (w3 + 16) + 22
P.append(text(tx, 214, "读法", 16, weight=800))
P.append(text(tx, 246, ["数字 = 524K 步 C4 留出集 log-ppl（表 1），", "越低越好。",
                        "只换激活：三条曲线形状差别不小，", "但困惑度几乎一样。",
                        "加了门控：五种门都比 ReLU 好，", "差别主要来自“有没有门”，", "其次才是“门路用什么函数”。"], 14, lh=1.55))

# bottom row: gates
bot = [("GLU", "σ(xW) ⊗ xV", "sigmoid", "1.663 · 门在 0–1"),
       ("Bilinear", "xW ⊗ xV", "identity", "1.648 · 没有非线性"),
       ("ReGLU", "max(0,xW) ⊗ xV", "ReLU", "1.645"),
       ("GEGLU", "GELU(xW) ⊗ xV", "GELU", "1.633 · 最好"),
       ("SwiGLU", "Swish_{1}(xW) ⊗ xV", "Swish", "1.636 · 次好")]
w5, h5 = 284, 250
for i, (n, f, k, note) in enumerate(bot):
    P.append(plot(60 + i * (w5 + 15), 448, w5, h5, fns[k], n, f, True, note))

by = 718
P.append(rect(60, by, W - 120, 120, PANEL, "none", 0, 12))
P.append(text(84, by + 34, "两个值得注意的点", 15.5, weight=700))
P.append(text(84, by + 66, ["· Bilinear 的门路是恒等函数，整个 FFN 只在 ⊗ 处有非线性（二次），却比 ReLU 低 0.029：乘法结构本身就够用。",
                            "· 门路用 sigmoid（原始 GLU，门值在 0–1）的最弱；用 GELU / Swish（门值没有上界、可略小于 0）的最好。论文没有解释原因。"], 14, lh=1.65))
P.append(footer(4))
render("04-variant-family", "".join(P))
