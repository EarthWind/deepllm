"""03 · 等参数（§2 末段、§3.1）：d_ff 从 3072 缩到 2048；LLaMA 的 (2/3)·4d 由此而来"""
from lib import *

P = []
P.append(header("等参数、等计算量：三个矩阵，所以 d_ff 乘 2/3",
                "T5-base，d_model = 768。色块长度按参数量等比例画；灰 = 标准 FFN 也有的矩阵，蓝 = 门控多出的 V",
                3, "公平对比 · §2、§3.1"))

S = 0.13  # px per unit of d_ff; every matrix has the other side = 768, so area ∝ length
lx, ly = 60, 178
P.append(rect(lx, ly, 900, 520, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 22, ly + 34, "一层 FFN 的全部权重：每块的一边都是 768，另一边按 d_{ff} 等比例画", 16, weight=700))
P.append(text(lx + 22, ly + 58, "所以色块总长度 ∝ 参数量（W_{2} 实际是 d_{ff} × 768，这里转过来画）", 13, fill=MUTED))

def mat(x, y, n, fill, stroke, label, sub, h=78):
    w = n * S
    return (rect(x, y, w, h, fill, stroke, 1.6, 6) + ctext(x + w / 2, y + h / 2 - 10, label, 18, weight=800, fill=stroke)
            + ctext(x + w / 2, y + h / 2 + 16, sub, 12.5, fill=MUTED))

x0 = lx + 40
y1 = ly + 130
P.append(text(x0, y1 - 16, "标准 FFN：d_{ff} = 3072", 15, weight=800, fill=MUTED))
P.append(mat(x0, y1, 3072, PANEL2, INK, "W_{1}", "768 × 3072"))
P.append(mat(x0 + 3072 * S + 10, y1, 3072, PANEL2, INK, "W_{2}", "3072 × 768"))
P.append(text(x0, y1 + 112, "2 × 768 × 3072 = **4,718,592**", 15, family=MONO))

y2 = ly + 320
P.append(text(x0, y2 - 16, "门控 FFN：d_{ff} = 2048", 15, weight=800, fill=BLUE))
P.append(mat(x0, y2, 2048, PANEL2, INK, "W", "768 × 2048"))
P.append(mat(x0 + 2048 * S + 5, y2, 2048, BLUE_LL, BLUE, "V", "768 × 2048"))
P.append(mat(x0 + 2 * 2048 * S + 10, y2, 2048, PANEL2, INK, "W_{2}", "2048 × 768"))
P.append(text(x0, y2 + 112, "3 × 768 × 2048 = **4,718,592**", 15, family=MONO, fill=BLUE))
xe = x0 + 2 * 3072 * S + 10
P.append(line(xe, y1 - 30, xe, y2 + 92, BLUE, 1.4, dash="5 4"))
P.append(text(xe, y2 + 112, "总长相同 → 参数相同", 14, weight=700, fill=BLUE, anchor="end"))
P.append(text(lx + 22, ly + 500, "每 token 的乘加次数 = 矩阵参数数，所以 FLOPs 也相等；逐元素的激活和乘法只有 O(d_{ff})，可忽略。", 13, fill=MUTED))

# right: LLaMA rounding
rx, ry, rw = 980, 178, 560
P.append(rect(rx, ry, rw, 330, PANEL, LINE, 1.2, 12))
P.append(text(rx + 22, ry + 34, "后来的惯例：d_{ff} ≈ (2/3)·4d", 17, weight=700))
P.append(text(rx + 22, ry + 60, "LLaMA 再向上取整到 256 的倍数（配套代码第 2 节可复现）", 13, fill=MUTED))
hd = [("模型", rx + 22), ("d", rx + 160), ("(2/3)·4d", rx + 250), ("取整", rx + 370), ("公开配置", rx + 460)]
for t, x in hd:
    P.append(text(x, ry + 100, t, 13.5, weight=700, fill=MUTED))
rows = [("LLaMA-7B", "4096", "10922.7", "11008", "11008"), ("LLaMA-13B", "5120", "13653.3", "13824", "13824"),
        ("LLaMA-65B", "8192", "21845.3", "22016", "22016")]
for i, r in enumerate(rows):
    y = ry + 140 + i * 44
    for j, (t, x) in enumerate(zip(r, [h[1] for h in hd])):
        P.append(text(x, y, t, 15, family=MONO if j else FONT, weight=700 if j >= 3 else 400, fill=BLUE if j >= 3 else INK))
P.append(text(rx + 22, ry + 296, "三个尺寸全部吻合 ✓", 14.5, weight=700, fill=BLUE))

P.append(rect(rx, ry + 350, rw, 170, BLUE_LL, BLUE, 1.3, 12))
P.append(text(rx + 22, ry + 384, "为什么这个细节重要", 16, weight=700, fill=BLUE))
P.append(text(rx + 22, ry + 416, ["不缩 d_{ff} 的话，门控 FFN 多 50% 参数，", "“更好”就说不清是门控的功劳还是参数的功劳。",
                                  "论文把这个变量控制住，结论才站得住；", "后人照搬 2/3，也是为了和 dense 基线可比。"], 14, lh=1.6))

# bottom
by = 718
P.append(rect(60, by, W - 120, 120, PANEL, "none", 0, 12))
P.append(text(84, by + 34, "参数和 FLOPs 相等，但不是零开销", 15.5, weight=700))
P.append(text(84, by + 66, ["· 训练时要多存一个 d_{ff} 维的中间张量（门路激活前后、值路），激活显存略增；矩阵从两个变三个，kernel 融合方式也要改。",
                            "· 论文说“没有明显的计算缺点”，指的是 FLOPs；没有报告实际的训练或推理墙钟时间。"], 14, lh=1.65))
P.append(footer(3))
render("03-param-matching", "".join(P))
