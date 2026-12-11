"""04 · mHC：标准残差 vs HC vs mHC（§2.2，式 1–8）、Sinkhorn-Knopp 投影、稳定性理由、动态参数化与开销（§3.4.2）"""
from lib import *

P = []
P.append(header("mHC：残差流拓宽到 4 条，混合矩阵限制为双随机矩阵",
                "灰 = 普通残差连接；蓝 = HC / mHC 的部件。上排是示意结构，下排矩阵数值是随手取的示例（示意），20 次迭代为实际计算",
                4, "核心机制 B · §2.2 · §3.4.2"))

pw, ph, py = 480, 300, 178
xs = [60, 60 + pw + 20, 60 + 2 * (pw + 20)]


def streams_panel(x, title, sub, n, b_label, b_fill, b_stroke, a_lab, c_lab, formula, note, note_col):
    out = [rect(x, py, pw, ph, "#FFFFFF", LINE if n == 1 else BLUE, 1.2 if n == 1 else 1.4, 12),
           text(x + 20, py + 32, title, 16, weight=800, fill=INK if n == 1 else BLUE),
           text(x + 20, py + 56, sub, 12.5, fill=MUTED)]
    y0 = py + 182
    gap = 16
    ys = [y0 + (k - (n - 1) / 2) * gap for k in range(n)]
    x0, x1 = x + 30, x + pw - 30
    col = MUTED if n == 1 else BLUE
    for yy in ys:
        out.append(line(x0, yy, x1 - 6, yy, col, 1.8))
        out.append(path(f"M{x1 - 12},{yy - 5} L{x1},{yy} L{x1 - 12},{yy + 5}", col, 1.6))
    out.append(text(x0, ys[0] - 12, "X_{l}" if n > 1 else "x_{l}", 13, fill=col, weight=700))
    out.append(text(x1, ys[0] - 12, "X_{l+1}" if n > 1 else "x_{l+1}", 13, fill=col, weight=700, anchor="end"))
    # F box
    fx, fy, fw = x + pw / 2 - 50, py + 78, 100
    out.append(box(fx, fy - 4, fw, 48, "F_{l}", 15, PANEL2, FAINT, 1.3, 8, weight=800, sub="注意力 / MoE", sub_size=11.5))
    ax_, cx_ = x + 110, x + pw - 110
    top = ys[0]
    if n == 1:
        out.append(poly_arrow([(ax_, top), (ax_, fy + 20), (fx, fy + 20)], MUTED, 1.5))
        out.append(poly_arrow([(fx + fw, fy + 20), (cx_, fy + 20), (cx_, top - 13)], MUTED, 1.5))
        out.append(plus_node(cx_, top, 11, MUTED))
    else:
        # A: gather from all streams
        out.append(rect(ax_ - 22, top - 8, 44, ys[-1] - top + 16, "#FFFFFF", BLUE, 1.3, 6))
        out.append(ctext(ax_, (top + ys[-1]) / 2, "A", 14, weight=800, fill=BLUE))
        out.append(poly_arrow([(ax_, top - 9), (ax_, fy + 20), (fx, fy + 20)], BLUE, 1.5))
        out.append(rect(cx_ - 22, top - 8, 44, ys[-1] - top + 16, "#FFFFFF", BLUE, 1.3, 6))
        out.append(ctext(cx_, (top + ys[-1]) / 2, "C", 14, weight=800, fill=BLUE))
        out.append(poly_arrow([(fx + fw, fy + 20), (cx_, fy + 20), (cx_, top - 10)], BLUE, 1.5))
        bx_ = x + pw / 2
        out.append(rect(bx_ - 30, top - 10, 60, ys[-1] - top + 20, b_fill, b_stroke, 1.6, 6))
        out.append(ctext(bx_, (top + ys[-1]) / 2, b_label, 14, weight=800, fill=b_stroke if b_fill != BLUE else "#FFFFFF"))
        out.append(text(ax_, ys[-1] + 26, a_lab, 11.5, fill=BLUE, anchor="middle"))
        out.append(text(cx_, ys[-1] + 26, c_lab, 11.5, fill=BLUE, anchor="middle"))
    out.append(text(x + 20, py + 262, formula, 14.5, family=MATH, weight=700))
    out.append(text(x + 20, py + 286, note, 12.5, fill=note_col))
    return "".join(out)


P.append(streams_panel(xs[0], "普通残差", "残差流宽度 = d（一条）", 1, "", "", "", "", "",
                       "x_{l+1} = x_{l} + F_{l}(x_{l})", "恒等映射直通，深层也稳定", MUTED))
P.append(streams_panel(xs[1], "HC（Zhu et al., 2025）", "残差流拓宽成 n_{hc} 条：形状 d → n_{hc} × d", 4, "B", "#FFFFFF", BLUE,
                       "1×n_{hc}", "n_{hc}×1",
                       "X_{l+1} = B_{l}X_{l} + C_{l}F_{l}(A_{l}X_{l})", "问题：层数一多，训练常出现数值不稳定", ORANGE))
P.append(streams_panel(xs[2], "mHC（Xie et al., 2026）：V4 采用", "同样 n_{hc} = 4，但给 A、B、C 加约束", 4, "B∈M", BLUE, BLUE,
                       "A = σ(Ã)", "C = 2σ(C̃)",
                       "B_{l} ∈ M（双随机矩阵 / Birkhoff 多面体）", "每行和、每列和都为 1，且元素非负", BLUE))

# ================= bottom-left: Sinkhorn =================
sy = 498
P.append(rect(60, sy, 700, 352, "#FFFFFF", LINE, 1.2, 12))
P.append(text(82, sy + 32, "① 把 B̃ 投影到双随机矩阵：Sinkhorn-Knopp（式 8）", 16, weight=700))
P.append(text(82, sy + 56, "M^{(0)} = exp(B̃) 保证为正，然后交替做列归一化、行归一化；t_{max} = 20", 12.5, fill=MUTED))
M0 = [[3.32, 1.35, 0.61, 1.11], [0.82, 2.46, 1.49, 0.55], [1.65, 0.67, 3.0, 1.22], [1.0, 1.82, 0.74, 2.23]]
MB = [[0.48, 0.20, 0.10, 0.21], [0.14, 0.43, 0.30, 0.13], [0.22, 0.09, 0.47, 0.22], [0.15, 0.28, 0.13, 0.44]]
cell = 46


def heat(x, y, M, vmax, fmt, title, rows_sum, cols_sum, col_sum_color):
    out = [text(x, y - 14, title, 13.5, weight=700)]
    out.append(grid(x, y, 4, 4, cell, lambda r, c: mix("#FFFFFF", BLUE, min(M[r][c] / vmax, 1) * 0.85),
                    values=[[fmt(v) for v in r] for r in M], vsize=12.5,
                    vcolor_fn=lambda r, c: "#FFFFFF" if M[r][c] / vmax > 0.55 else INK))
    for r in range(4):
        out.append(text(x + 4 * cell + 10, y + r * cell + cell / 2 + 4, rows_sum[r], 12, fill=col_sum_color, weight=700))
    for c in range(4):
        out.append(text(x + c * cell + cell / 2, y + 4 * cell + 18, cols_sum[c], 12, fill=col_sum_color, weight=700, anchor="middle"))
    return "".join(out)


rs0 = [f"{sum(r):.2f}" for r in M0]
cs0 = [f"{sum(M0[i][j] for i in range(4)):.2f}" for j in range(4)]
P.append(heat(120, sy + 98, M0, 3.4, lambda v: f"{v:.2f}", "M^{(0)} = exp(B̃)", rs0, cs0, ORANGE))
P.append(arrow(374, sy + 190, 420, sy + 190, BLUE, 2.2))
P.append(text(397, sy + 174, "×20", 13, weight=800, fill=BLUE, anchor="middle"))
P.append(heat(460, sy + 98, MB, 0.6, lambda v: f"{v:.2f}", "B = M^{(20)}", ["1"] * 4, ["1"] * 4, BLUE))
P.append(text(82, sy + 334, "右侧格内为两位小数，行和、列和都等于 1（行外 / 列下的数字是和）；左侧的行和、列和各不相同", 12, fill=MUTED))

# ================= bottom-middle: why stable =================
mx = 780
P.append(rect(mx, sy, 370, 352, BLUE_LL, BLUE, 1.4, 12))
P.append(text(mx + 20, sy + 32, "② 为什么这样就稳（§2.2）", 16, weight=700, fill=BLUE))
why = [("谱范数 ‖B_{l}‖_{2} ≤ 1", ["残差变换不放大信号，", "前向和反向都更稳"]),
       ("对乘法封闭", ["多层相乘 B_{L}⋯B_{1} 仍是", "双随机矩阵，深堆叠也不发散"]),
       ("A、C 非负且有界", ["A = σ(Ã) ∈ (0,1)，C = 2σ(C̃) ∈ (0,2)，", "避免信号互相抵消"])]
for j, (k, v) in enumerate(why):
    y = sy + 72 + j * 92
    P.append(step_badge(mx + 34, y - 5, j + 1, BLUE, 12))
    P.append(text(mx + 54, y, k, 14.5, weight=800))
    P.append(text(mx + 54, y + 26, v, 12.5, lh=1.5))

# ================= bottom-right: parameterization + cost =================
rx = 1170
P.append(rect(rx, sy, 370, 352, PANEL, LINE, 1.2, 12))
P.append(text(rx + 20, sy + 32, "③ 参数怎么来、代价多大", 16, weight=700))
P.append(text(rx + 20, sy + 62, "动态 + 静态（式 3–5）：", 13, weight=700))
eqs = ["X̂ = RMSNorm(vec(X_{l}))，长度 n_{hc}·d",
       "Ã = α^{pre}·(X̂W^{pre}) + S^{pre}",
       "B̃ = α^{res}·Mat(X̂W^{res}) + S^{res}",
       "C̃ = α^{post}·(X̂W^{post})^{T} + S^{post}"]
for j, e in enumerate(eqs):
    P.append(text(rx + 20, sy + 92 + j * 26, e, 13, family=MATH))
P.append(text(rx + 20, sy + 204, ["α 初始化为小值；S、α 用 AdamW 更新。", "生成矩阵输出维 4 + 4 + 16 = 24（自己算），", "与 §3.3 所说 mHC 矩阵乘输出维 24 一致"], 12, fill=MUTED, lh=1.5))
P.append(rect(rx + 20, sy + 270, 330, 64, "#FFFFFF", BLUE, 1.4, 10))
P.append(text(rx + 36, sy + 300, "墙钟开销 6.7%", 18, weight=800, fill=BLUE))
P.append(text(rx + 36, sy + 322, "融合 kernel + 选择性重算 + 调整 DualPipe 1F1B", 11.5, fill=MUTED))

P.append(footer(4))
render("04-mhc", "".join(P))
