"""00 · 封面：一句话 + 3D 掩码视频片段与 V-JEPA 前向缩略 + 关键数字"""
from lib import *

P = []
P.append(text(60, 92, "论文方法图解 · 共 8 张", 17, fill=MUTED, weight=700))
P.append(text(60, 150, "V-JEPA", 46, weight=800))
P.append(text(60, 200, "Revisiting Feature Prediction for Learning", 25, weight=700))
P.append(text(60, 234, "Visual Representations from Video", 25, weight=700))
P.append(text(60, 274, "把 I-JEPA 搬到视频上：只靠预测被遮时空区域的表示，学出通用视觉特征", 19, weight=600))
P.append(text(60, 302, "Bardes, Garrido, Ponce, Chen, Rabbat, LeCun, Assran, Ballas · FAIR at Meta 等 · arXiv 2404.08471（2024-02-15）",
              13, fill=MUTED))

P.append(rect(60, 322, 680, 214, PANEL, LINE, 1.2, 12))
P.append(text(84, 356, "一句话", 15, weight=700))
P.append(text(84, 390, ["在 16 帧视频里遮掉**贯穿全部帧**的大块，让网络只看剩下的",
                        "**上下文**，去猜被遮区域经过 **EMA 目标编码器**后的**表示**。",
                        "不用图像预训练、文本、负样本，也不重建像素；损失换成 **L1**。",
                        "冻结编码器 + 一个 attentive probe：SSv2 **72.2%**，",
                        "K400 **81.9%**，预训练只看过 2.7 亿个样本。"], 16.5, lh=1.6))

P.append(text(60, 568, "目录", 15, weight=700, fill=MUTED))
toc = ["01 方法总览：一次前向", "02 3D multi-block 掩码",
       "03 目标函数与防坍缩", "04 消融：特征 vs 像素、数据、掩码",
       "05 评估协议：attentive probe", "06 主要结果与样本效率",
       "07 标签效率、可视化与脉络"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 350, 596 + row * 26, t, 14.5))

# ---------------- right: one 3D masked clip + mini flow ----------------
rx, ry, rw, rh = 790, 60, 750, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "一个片段的 3D 掩码（14×14 空间 × 8 个时间位置，示意）", 18, weight=700))
P.append(legend(rx + 24, ry + 68, [(BLUE_L, BLUE, "上下文：x-encoder 只看这些"),
                                     (mix(ORANGE_L, ORANGE, 0.7), ORANGE, "目标：同一块空间区域贯穿所有帧")], 13.5, 22))
m = sample_spatial_mask(12, 8, 0.15)
gx, gy = rx + 34, ry + 210
P.append(frame_stack(gx, gy, 14, 19, m, frames=5, dx=22, dy=-20))
P.append(text(gx, gy + 14 * 19 + 34, ["short-range：8 个小块，各占约 15% 面积（可重叠）", f"这里遮掉 {len(m) / 196:.0%} 的空间位置，时间上全遮"], 13.5, fill=MUTED, lh=1.5))
P.append(text(gx + 4 * 22 + 14 * 19 + 6, gy - 4 * 20 - 8, "时间 ↗", 13, fill=MUTED))

fx = gx + 14 * 19 + 4 * 22 + 60
fw = rx + rw - 24 - fx
y0 = ry + 110
P.append(vit_box(fx, y0, fw, 64, "x-encoder E_{θ}", "ViT，只处理蓝色 token", BLUE, 16))
P.append(arrow(fx + fw / 2, y0 + 66, fx + fw / 2, y0 + 96, BLUE))
P.append(vit_box(fx, y0 + 98, fw, 64, "predictor P_{φ}", "窄 ViT + 可学习 mask token", BLUE, 16))
P.append(arrow(fx + fw / 2, y0 + 164, fx + fw / 2, y0 + 194, BLUE))
P.append(box(fx, y0 + 196, fw, 58, "L1：预测 对 目标", 16, "#FFFFFF", INK, 1.6, 12, INK, 700,
             sub="只在被遮的 token 上算", sub_size=12.5))
P.append(arrow(fx + fw / 2, y0 + 352, fx + fw / 2, y0 + 258, ORANGE))
P.append(vit_box(fx, y0 + 354, fw, 64, "y-encoder Ē", "看完整片段；EMA，不回传梯度", ORANGE, 16))
P.append(text(fx + fw / 2 + 14, y0 + 296, ["stop-grad", "EMA 0.998 → 1.0"], 13.5, fill=ORANGE, weight=700))

P.append(rect(rx + 24, ry + 540, rw - 48, 58, BLUE_LL, BLUE_L, 1, 8))
P.append(ctext(rx + rw / 2, ry + 569, "和 I-JEPA 同一个配方，换成视频：掩码在时间上贯穿，损失换成 L1", 16, fill=INK, weight=600))

# ---------------- bottom numbers ----------------
nums = [("72.2%", "SSv2 冻结评估（ViT-H/16-384）；比 DINOv2 高 21.6 个点"),
        ("81.9%", "K400 冻结评估；DINOv2 是 83.4%，外观任务仍略逊"),
        ("270M", "ViT-L 预训练看过的样本；VideoMAE 410M，OmniMAE 2400M（表 5）"),
        ("68.2 对 37.0", "K400 只用 5% 标签：V-JEPA H/16-384 对 VideoMAEv2（表 7）")]
bw = (W - 120 - 3 * 20) / 4
for i, (a, b) in enumerate(nums):
    x = 60 + i * (bw + 20)
    P.append(rect(x, 712, bw, 118, PANEL, LINE, 1.2, 12))
    P.append(text(x + 22, 762, a, 30, weight=800, fill=BLUE if i != 1 else INK))
    P.append(text(x + 22, 796, wrap(b, bw - 44, 14), 14, fill=MUTED))
P.append(footer(0))
render("00-cover", "".join(P))
