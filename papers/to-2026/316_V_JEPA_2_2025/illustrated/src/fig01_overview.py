"""01 · 方法总览：两阶段训练（图 2 左、右）与四种下游用法（图 1）"""
from lib import *

P = []
P.append(header("两阶段：先看视频学表示，再冻结编码器、加动作学世界模型",
                 "图 1、图 2：第一阶段不需要动作，用超过 100 万小时视频；第二阶段只训一个新的预测器，用不到 62 小时的机器人视频",
                 1, "01 · 方法总览"))
TOP = 176

# ---------------- stage 1 ----------------
LW = 730
P.append(rect(60, TOP, LW, 420, "#FFFFFF", LINE, 1.2, 12))
P.append(tag(80, TOP + 18, "阶段 1 · 预训练（§2）", BLUE, size=14))
P.append(text(80, TOP + 70, "和 V-JEPA 同一个目标：遮住视频的 3D 大块，在表示空间里预测它们（式 1）", 13.5, fill=MUTED))
m = sample_spatial_mask(4, 8, 0.15, n=10)
P.append(frame_stack(96, TOP + 140, 10, 11, m, frames=4, dx=14, dy=-12))
P.append(text(96, TOP + 272, "被遮的视频 x（同一块区域贯穿所有帧）", 12.5, fill=MUTED))
P.append(frame_stack(96, TOP + 318, 10, 5, set(), frames=4, dx=7, dy=-5, all_color=mix(ORANGE_L, ORANGE, 0.35)))
P.append(text(186, TOP + 322, "完整视频 y", 12.5, fill=MUTED))
bx = 300
P.append(vit_box(bx, TOP + 100, 180, 64, "编码器 E_{θ}", "ViT-L / H / g，最大 1B", BLUE, 16))
P.append(arrow(248, TOP + 132, bx - 4, TOP + 132, BLUE))
P.append(vit_box(bx + 220, TOP + 100, 180, 64, "预测器 P_{φ}", "22M + mask token", BLUE, 16))
P.append(arrow(bx + 182, TOP + 132, bx + 216, TOP + 132, BLUE))
P.append(box(bx + 220, TOP + 206, 180, 46, "L1", 16, "#FFFFFF", INK, 1.6, 10, INK, 700))
P.append(arrow(bx + 310, TOP + 166, bx + 310, TOP + 202, BLUE))
P.append(vit_box(bx, TOP + 300, 180, 64, "EMA 编码器 E_{θ̄}", "stop-grad", ORANGE, 16))
P.append(arrow(176, TOP + 340, bx - 4, TOP + 340, ORANGE))
P.append(path(f"M{bx + 182},{TOP + 332} L{bx + 310},{TOP + 332} L{bx + 310},{TOP + 256}", ORANGE, 1.8, arrow=True))
P.append(text(bx + 316, TOP + 300, "只取被遮位置", 12, fill=ORANGE))
P.append(text(80, TOP + 404, "新：3D-RoPE、数据 22M、1B 参数、252K 步、最后冷却时 64 帧 × 384²", 13, weight=700, fill=BLUE))

# ---------------- stage 2 ----------------
RX = 60 + LW + 18
RW = W - 60 - RX
P.append(rect(RX, TOP, RW, 420, "#FFFFFF", LINE, 1.2, 12))
P.append(tag(RX + 20, TOP + 18, "阶段 2 · 动作条件后训练（§3）", GREEN, size=14))
P.append(text(RX + 20, TOP + 70, "编码器冻结；新预测器给定动作 a、状态 s，预测下一帧的表示（式 2–4）", 13.5, fill=MUTED))
fx = RX + 40
for k in range(4):
    x = fx + k * 170
    P.append(rect(x, TOP + 300, 64, 52, "#FFFFFF", INK, 1.2, 6))
    P.append(ctext(x + 32, TOP + 326, f"x_{{{k + 1}}}", 14, weight=700))
    P.append(arrow(x + 32, TOP + 298, x + 32, TOP + 272, BLUE, 1.4))
    P.append(rect(x, TOP + 230, 64, 40, BLUE_L, BLUE, 1.2, 6))
    P.append(ctext(x + 32, TOP + 250, f"z_{{{k + 1}}}", 14, weight=700, fill=BLUE))
    if k < 3:
        P.append(chip(x + 72, TOP + 236, 40, 28, f"a_{{{k + 1}}}", GREEN_L, GREEN, GREEN, 12.5, 700))
        P.append(chip(x + 116, TOP + 236, 40, 28, f"s_{{{k + 1}}}", GREEN_L, GREEN, GREEN, 12.5, 700))
P.append(text(fx, TOP + 374, "冻结的编码器逐帧编码（每帧当成 2 帧的视频）；a = 相邻两帧末端状态之差（7 维）", 12, fill=MUTED))
P.append(vit_box(fx, TOP + 116, 4 * 170 - 106, 64, "V-JEPA 2-AC 预测器（300M，24 层）", "帧级块因果注意力：每帧只看当前帧和之前的帧", GREEN, 16))
P.append(arrow(fx + 290, TOP + 226, fx + 290, TOP + 184, GREEN))
P.append(text(fx + 300, TOP + 210, "[a, s, 256 个 patch] 按时间交错", 12, fill=GREEN))
P.append(text(fx, TOP + 104, "输出 ẑ_{2}, ẑ_{3}, ẑ_{4} … 与真实 z 做 L1；再加两步 rollout 损失", 12.5, fill=INK, weight=600))
P.append(text(RX + 20, TOP + 404, "数据：Droid 左侧相机 4 秒片段，< 62 小时；不用奖励、任务描述或成败标签", 13, weight=700, fill=GREEN))

# ---------------- four uses ----------------
uy = TOP + 438
uses = [("理解：分类（§5）", "冻结编码器 + 4 层 attentive probe", "SSv2 77.3%，6 项平均 88.2", BLUE),
        ("预测：动作预判（§6）", "编码器 + 预训练预测器，预测 1 秒后", "EK100 recall@5 39.7（+44%）", BLUE),
        ("问答：接 LLM（§7）", "投影到 Llama 3.1 8B，LLaVA 式训练", "PerceptionTest 84.0、MVP 44.5", BLUE),
        ("规划：控制机械臂（§4）", "V-JEPA 2-AC + CEM + MPC，目标是图片", "零样本抓放 80% / 65%", GREEN)]
uw = (W - 120 - 3 * 16) / 4
for i, (a, b, c, col) in enumerate(uses):
    x = 60 + i * (uw + 16)
    P.append(rect(x, uy, uw, 236, PANEL, LINE, 1.2, 12))
    P.append(rect(x, uy, 6, 236, col, "none", 0, 3))
    P.append(text(x + 22, uy + 36, a, 16, weight=800, fill=col))
    P.append(text(x + 22, uy + 66, wrap(b, uw - 40, 13.5), 13.5, fill=MUTED, lh=1.45))
    P.append(text(x + 22, uy + 140, wrap(c, uw - 40, 19), 19, weight=800, fill=INK, lh=1.35))
    P.append(text(x + 22, uy + 214, "阶段 2 的产物" if col == GREEN else "只用阶段 1 的编码器", 12, fill=FAINT))
P.append(footer(1))
render("01-method-overview", "".join(P))
