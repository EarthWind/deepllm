"""03 · 预测器与目标：mask token、窄 ViT、在输出上挖块（表 11、12、14）"""
from lib import *

P = []
P.append(header("预测器怎么知道“猜哪里”，目标为什么在输出上挖",
                "左：预测器内部（官方代码 vision_transformer.py:285–326，ViT-H/14 配置）；右：三个消融（附录 C 表 11、12、14）",
                3, "03 · 预测器与目标"))

# ---------------- left: predictor internals ----------------
LX, LW = 60, 900
P.append(rect(LX, 176, LW, 652, "#FFFFFF", LINE, 1.2, 12))
P.append(text(LX + 22, 208, "预测器 g_{φ}：上下文 token + 位置 token 一起过一个窄 Transformer", 18, weight=800))

y0 = 260
# context tokens
P.append(text(LX + 30, y0, "上下文表示 s_{x}", 15, fill=BLUE, weight=700))
P.append(text(LX + 30, y0 + 20, "上下文编码器输出，1280 维 × 可见图块数", 12.5, fill=MUTED))
P.append(token_row(LX + 30, y0 + 34, 8, 24, BLUE_L, BLUE))
P.append(arrow(LX + 130, y0 + 64, LX + 130, y0 + 92, BLUE, 1.6))
P.append(vit_box(LX + 40, y0 + 94, 180, 46, "Linear 1280 → 384", None, BLUE, 14))
P.append(arrow(LX + 130, y0 + 142, LX + 130, y0 + 168, BLUE, 1.6))
P.append(plus_node(LX + 130, y0 + 182, 13, BLUE))
P.append(text(LX + 150, y0 + 188, "+ 上下文位置的位置编码", 13, fill=BLUE))

# mask tokens
mx = LX + 470
P.append(text(mx, y0, "mask token（第 i 个目标块）", 15, fill=BLUE, weight=700))
P.append(text(mx, y0 + 20, "同一个可学习向量，复制到目标块的每个位置", 12.5, fill=MUTED))
P.append(token_row(mx, y0 + 34, 6, 24, "#FFFFFF", BLUE))
for i in range(6):
    P.append(ctext(mx + 12 + i * 28, y0 + 46, "m", 13, fill=BLUE, weight=700, family=MATH, italic=True))
P.append(arrow(mx + 82, y0 + 64, mx + 82, y0 + 168, BLUE, 1.6))
P.append(plus_node(mx + 82, y0 + 182, 13, BLUE))
P.append(text(mx + 102, y0 + 188, "+ 目标位置的位置编码 = 告诉它猜哪里", 13, fill=BLUE, weight=700))

# concat
cy = y0 + 230
P.append(poly_arrow([(LX + 130, y0 + 196), (LX + 130, cy - 6), (LX + 80 + 4 * 28, cy - 6), (LX + 80 + 4 * 28, cy + 6)], BLUE, 1.6))
w2 = LX + 80 + 8 * 28 + 10 + 3 * 28
P.append(poly_arrow([(mx + 82, y0 + 196), (mx + 82, cy - 6), (w2, cy - 6), (w2, cy + 6)], BLUE, 1.6))
P.append(text(LX + 30, cy + 24, "拼接", 13, fill=MUTED))
P.append(token_row(LX + 80, cy + 8, 8, 24, BLUE_L, BLUE))
P.append(token_row(LX + 80 + 8 * 28 + 10, cy + 8, 6, 24, "#FFFFFF", BLUE))
P.append(arrow(LX + 290, cy + 36, LX + 290, cy + 60, BLUE, 1.6))
P.append(vit_box(LX + 120, cy + 62, 340, 70, "窄 ViT：12 层 × 384 维", "头数与编码器相同（ViT-H/14 配置）", BLUE, 16))
P.append(arrow(LX + 290, cy + 134, LX + 290, cy + 160, BLUE, 1.6))
P.append(token_row(LX + 80, cy + 162, 8, 24, GRAY_P, LINE))
P.append(token_row(LX + 80 + 8 * 28 + 10, cy + 162, 6, 24, BLUE_L, BLUE))
P.append(text(LX + 80, cy + 210, "上下文位置的输出丢掉", 12.5, fill=MUTED))
P.append(text(LX + 80 + 8 * 28 + 10, cy + 210, "只取 mask token 位置", 12.5, fill=BLUE, weight=700))
P.append(arrow(LX + 80 + 8 * 28 + 10 + 6 * 28 + 4, cy + 174, LX + 690, cy + 174, BLUE, 1.6))
P.append(vit_box(LX + 694, cy + 150, 170, 46, "Linear 384 → 1280", None, BLUE, 14))
P.append(text(LX + 700, cy + 222, "= 预测 ŝ_{y}(i)", 15, fill=BLUE, weight=700))
P.append(text(LX + 700, cy + 244, "与目标 s_{y}(i) 算损失", 13, fill=MUTED))

P.append(rect(LX + 22, 758, LW - 44, 52, PANEL, LINE, 1, 8))
P.append(text(LX + 40, 789, "4 个目标块 = 4 组 mask token，实现上把上下文复制 4 份一次算完；预训练结束后预测器丢掉", 14, fill=INK))

# ---------------- right: three ablations ----------------
RX = 990
RW = W - 60 - RX


def ablation(y, h, title, sub, rows, vmax, vmin, note):
    out = [rect(RX, y, RW, h, "#FFFFFF", LINE, 1.2, 12)]
    out.append(text(RX + 20, y + 30, title, 16, weight=800))
    out.append(text(RX + 20, y + 52, sub, 12.5, fill=MUTED))
    yy = y + 76
    for lab, v, best in rows:
        out.append(text(RX + 20, yy + 15, lab, 14, fill=BLUE if best else INK, weight=700 if best else 400))
        bx = RX + 210
        bw = RW - 300
        out.append(rect(bx, yy, bw, 22, PANEL2, "none", 0, 4))
        out.append(hbar(bx, yy, bw, 22, (v - vmin) / (vmax - vmin), BLUE if best else FAINT, f"{v}", 15,
                        BLUE if best else INK))
        yy += 34
    out.append(text(RX + 20, yy + 10, wrap(note, RW - 40, 13), 13, fill=MUTED))
    return "".join(out)


P.append(ablation(176, 220, "目标在哪里挖（表 11）", "ViT-H/16，300 epoch，1% ImageNet 线性探测",
                  [("编码器输出上挖（默认）", 67.3, True), ("编码器输入上挖", 56.1, False)], 70, 40,
                  "输出上的每个图块表示都看过整张图，语义更高；在输入上挖，目标编码器只看到一小块"))
P.append(ablation(412, 200, "预测器深度（表 12）", "ViT-L/16，500 epoch，1% ImageNet 线性探测",
                  [("12 层", 66.9, True), ("6 层", 64.0, False)], 70, 40,
                  "预测器更深更好"))
P.append(ablation(628, 200, "预测器宽度（表 14）", "ViT-L/16（1024 维），600 epoch，1% ImageNet 微调",
                  [("384 维（瓶颈）", 70.7, True), ("1024 维", 68.4, False)], 75, 40,
                  "预测器更窄反而更好：瓶颈逼编码器把信息放进表示里"))
P.append(text(RX + RW - 16, 812, "条形图横轴从 40% 起", 12, fill=FAINT, anchor="end"))
P.append(footer(3))
render("03-predictor", "".join(P))
