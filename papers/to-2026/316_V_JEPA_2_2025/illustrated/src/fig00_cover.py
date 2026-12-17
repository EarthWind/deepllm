"""00 · 封面：一句话 + 两阶段缩略（被遮视频 → 编码器；逐帧表示 + 动作 → AC 预测器 → 与目标比） + 关键数字"""
from lib import *

P = []
P.append(text(60, 92, "论文方法图解 · 共 8 张", 17, fill=MUTED, weight=700))
P.append(text(60, 150, "V-JEPA 2", 46, weight=800))
P.append(text(60, 200, "Self-Supervised Video Models Enable", 25, weight=700))
P.append(text(60, 234, "Understanding, Prediction and Planning", 25, weight=700))
P.append(text(60, 274, "先看百万小时视频学表示，再用 62 小时机器人视频学会“动作会带来什么”", 19, weight=600))
P.append(text(60, 302, "Assran, Bardes, Fan, Garrido 等 29 人 · FAIR at Meta、Mila · arXiv 2506.09985（2025-06-11）",
              13, fill=MUTED))

P.append(rect(60, 322, 680, 214, PANEL, LINE, 1.2, 12))
P.append(text(84, 356, "一句话", 15, weight=700))
P.append(text(84, 390, ["先用超过 **100 万小时**视频和 100 万张图片，以“预测被遮部分的",
                        "**表示**”训练一个 10 亿参数的视频编码器；再**冻结**它，用不到",
                        "**62 小时**无标注机器人视频训练一个按帧因果的**动作条件预测器**；",
                        "规划时用 CEM 找一个动作，让想象中的下一帧最接近**目标图**的表示，",
                        "执行第一步、再重新规划。"], 16.5, lh=1.6))

P.append(text(60, 568, "目录", 15, weight=700, fill=MUTED))
toc = ["01 方法总览：两阶段训练", "02 放大预训练",
       "03 动作条件世界模型", "04 用世界模型规划",
       "05 机器人实验", "06 理解：分类 · 预测：动作预判",
       "07 视频问答、脉络与局限"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 350, 596 + row * 26, t, 14.5))

# ---------------- right ----------------
rx, ry, rw, rh = 790, 60, 750, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(tag(rx + 24, ry + 22, "阶段 1 · 看视频", BLUE, size=14))
m = sample_spatial_mask(5, 8, 0.15, n=10)
P.append(frame_stack(rx + 40, ry + 108, 10, 11, m, frames=4, dx=14, dy=-12))
P.append(arrow(rx + 210, ry + 160, rx + 268, ry + 160, BLUE))
P.append(vit_box(rx + 272, ry + 124, 200, 72, "视频编码器（1B）", "预测被遮部分的表示", BLUE, 16))
P.append(text(rx + 496, ry + 152, ["> 100 万小时视频", "+ 100 万张图片", "不需要动作和标签"], 13.5, fill=MUTED, lh=1.45))
P.append(line(rx + 24, ry + 262, rx + rw - 24, ry + 262, LINE, 1, dash="4 4"))
P.append(tag(rx + 24, ry + 282, "阶段 2 · 加动作，用来规划", GREEN, size=14))
fx = rx + 40
for k in range(3):
    x = fx + k * 110
    P.append(chip(x, ry + 410, 54, 34, f"z_{{{k + 1}}}", BLUE_L, BLUE, BLUE, 14, 800))
    P.append(chip(x + 58, ry + 410, 40, 34, f"a_{{{k + 1}}}", GREEN_L, GREEN, GREEN, 13, 800))
    P.append(arrow(x + 48, ry + 408, x + 48, ry + 388, GREEN, 1.3))
P.append(vit_box(fx, ry + 330, 320, 56, "V-JEPA 2-AC（编码器冻结）", None, GREEN, 15))
P.append(chip(fx + 360, ry + 340, 64, 36, "ẑ_{4}", GREEN_L, GREEN, GREEN, 15, 800))
P.append(arrow(fx + 322, ry + 358, fx + 356, ry + 358, GREEN))
P.append(chip(fx + 560, ry + 340, 100, 36, "目标图 z_{g}", ORANGE_L, ORANGE, ORANGE, 14, 800))
P.append(line(fx + 426, ry + 358, fx + 556, ry + 358, INK, 1.4, dash="5 4"))
P.append(ctext(fx + 491, ry + 344, "L1 能量", 13, weight=700))
P.append(text(fx, ry + 476, "62 小时 Droid 视频训练；CEM 搜一个动作让能量最小，执行第一步、再重新规划", 13.5, fill=MUTED))

P.append(rect(rx + 24, ry + 540, rw - 48, 58, BLUE_LL, BLUE_L, 1, 8))
P.append(ctext(rx + rw / 2, ry + 569, "在表示空间里规划：每个动作 16 秒，生成视频的 Cosmos 要 4 分钟", 16, fill=INK, weight=600))

# ---------------- numbers ----------------
nums = [("77.3%", "SSv2 冻结评估（ViT-g384）；6 项分类平均 88.2（表 4）", BLUE),
        ("39.7", "EK100 动作预判 recall@5，比之前最好的 PlausiVL 相对 +44%（表 5）", BLUE),
        ("84.0", "PerceptionTest，接 Llama 3.1 8B；5 项视频问答达到 8B 级最好（表 8）", BLUE),
        ("80% / 65%", "零样本抓放（杯 / 盒），两个没见过的实验室平均（表 2）", GREEN)]
bw = (W - 120 - 3 * 20) / 4
for i, (a, b, col) in enumerate(nums):
    x = 60 + i * (bw + 20)
    P.append(rect(x, 712, bw, 118, PANEL, LINE, 1.2, 12))
    P.append(text(x + 22, 762, a, 30, weight=800, fill=col))
    P.append(text(x + 22, 796, wrap(b, bw - 44, 14), 14, fill=MUTED))
P.append(footer(0))
render("00-cover", "".join(P))
