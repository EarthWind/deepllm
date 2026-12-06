"""03 · 多模态输入（§4.1、Table 3）与后训练管线（§6、System Card §3.1：SFT → RM → PPO + RBRM）"""
from lib import *

P = []
P.append(header("多模态输入 + 后训练管线：能力来自预训练，行为由后训练塑造",
                "蓝 = 基础模型与公开接口；橙 = 后训练与安全信号；虚线 = 未公开的内部结构（§4.1、§6、System Card §3.1）",
                3, "模型与训练"))

# ---------------- top-left: interleaved input ----------------
top = 176
lw = 720
P.append(rect(60, top, lw, 330, "#FFFFFF", LINE, 1.4, 14))
P.append(text(84, top + 32, "接口：任意交错的图像与文本 → 文本（§4.1）", 17, weight=700))
P.append(text(84, top + 54, "Table 3 的例子：三格图片 + 一句提问，模型逐格解释笑点", 12.5, fill=MUTED))
seq = [("T", "What is funny about this image?"), ("I", "图 1"), ("I", "图 2"), ("I", "图 3"),
       ("T", "Describe it panel by panel.")]
x = 84
for kind, s in seq:
    w = estimate_width(s, 13) + 20 if kind == "T" else 62
    if kind == "T":
        P.append(chip(x, top + 76, w, 40, s, BLUE_LL, BLUE, BLUE, 13))
    else:
        P.append(rect(x, top + 76, w, 40, ORANGE_LL, ORANGE, 1.4, 6))
        P.append(ctext(x + w / 2, top + 96, "▣ " + s, 13, fill=ORANGE, weight=600))
    x += w + 6
P.append(arrow(84 + 330, top + 120, 84 + 330, top + 150, INK, 1.8))
P.append(rect(84, top + 154, lw - 48, 70, PANEL, FAINT, 1.6, 10, dash="6 5"))
P.append(ctext(84 + (lw - 48) / 2, top + 178, "GPT-4：Transformer-style，预训练目标 = 预测下一个 token", 16, weight=700, fill=BLUE))
P.append(ctext(84 + (lw - 48) / 2, top + 204, "视觉编码器、图文如何融合、上下文长度：均未公开", 13, fill=MUTED))
P.append(arrow(84 + 330, top + 226, 84 + 330, top + 254, INK, 1.8))
P.append(chip(84, top + 258, lw - 48, 40,
              "“图 1：一部智能手机插着 VGA 接头……笑点在于把过时的大接口塞进现代手机充电口。”", PANEL2, LINE, INK, 13.5))
P.append(text(84, top + 318, "few-shot、CoT 等纯文本技巧对图文输入同样有效（附录 G）；视觉基准只在博客给出初步结果", 12.5, fill=MUTED))

# ---------------- bottom-left: base vs RLHF ----------------
by = top + 330 + 16
bh = 860 - by
P.append(rect(60, by, lw, bh, BLUE_LL, BLUE, 1.5, 14))
P.append(text(84, by + 32, "能力主要来自预训练：RLHF 前后考试多选题平均分几乎不变", 16, weight=700, fill=BLUE))
P.append(text(84, by + 54, "附录 B Table 8：同一批考试的多选题部分，base 与 RLHF 模型对比", 12.5, fill=MUTED))
for i, (nm, v, col) in enumerate([("GPT-4 base", 73.7, BLUE), ("GPT-4 RLHF", 74.0, ORANGE)]):
    y = by + 72 + i * 46
    P.append(text(84, y + 24, nm, 15, weight=700, fill=col))
    P.append(rect(220, y + 6, 380 * v / 100, 28, col, "none", 0, 4))
    P.append(text(220 + 380 * v / 100 + 12, y + 27, f"{v:.1f}%", 17, weight=800, fill=col))
P.append(text(84, by + 182, "但单科有升有降（base → RLHF，多选题部分）", 13.5, weight=700))
deltas = [("LSAT", 67.0, 72.0), ("AP Chemistry", 58.3, 71.7), ("AMC 12", 20.0, 32.0),
          ("SAT Math", 91.4, 86.2), ("AP Calculus BC", 66.7, 57.8), ("AP Microeconomics", 90.0, 76.7)]
for i, (nm, a, b) in enumerate(deltas):
    col, row = i % 3, i // 3
    x, y = 84 + col * 222, by + 198 + row * 46
    d = b - a
    c = ORANGE if d > 0 else BLUE
    P.append(rect(x, y, 210, 38, "#FFFFFF", LINE, 1.2, 6))
    P.append(text(x + 12, y + 25, nm, 13))
    P.append(text(x + 198, y + 25, f"{d:+.1f}", 14, weight=800, fill=c, anchor="end"))
P.append(text(84, by + bh - 22, "平均只差 0.3 个百分点，但单科可差 ±13；后训练主要改变指令遵循、事实性、拒答与风格。", 13, fill=INK, weight=600))

# ---------------- right: post-training pipeline ----------------
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(rect(rx, top, rw, 860 - top, "#FFFFFF", LINE, 1.4, 14))
P.append(text(rx + 22, top + 32, "后训练与安全管线（System Card §3.1，报告 §6）", 17, weight=700))
P.append(text(rx + 22, top + 54, "公式是 RLHF 的通用写法；GPT-4 的权重、β 与超参数均未公开", 12.5, fill=MUTED))

stages = [
    ("预训练", "公开数据 + 授权数据；过滤违规内容", "min −Σ log p(x_{t} | x_{<t})", BLUE, BLUE_LL),
    ("SFT", "人工示范：模仿理想回复", "min −Σ log π(y*_{t} | x, y*_{<t})", ORANGE, ORANGE_LL),
    ("奖励模型 RM", "人工排序 → 预测“平均标注者偏好”", "P(y_{w} ≻ y_{l}) = σ(r_{w} − r_{l})", ORANGE, ORANGE_LL),
    ("PPO", "最大化奖励，同时不偏离参考模型太远", "max E[ r − β·KL(π ‖ π_{ref}) ]", ORANGE, ORANGE_LL),
]
sx, sw = rx + 22, 420
for i, (nm, d, f, col, fl) in enumerate(stages):
    y = top + 76 + i * 104
    P.append(rect(sx, y, sw, 84, fl, col, 1.6, 10))
    P.append(text(sx + 18, y + 28, nm, 16, weight=700, fill=col))
    P.append(text(sx + 18, y + 52, d, 13))
    P.append(text(sx + 18, y + 74, f, 14, family=MATH, fill=MUTED))
    if i < 3:
        P.append(arrow(sx + sw / 2, y + 86, sx + sw / 2, y + 102, INK, 1.6))

# RBRM box
gx = sx + sw + 30
gw = rx + rw - 22 - gx
gy = top + 76
P.append(rect(gx, gy, gw, 396, ORANGE_LL, ORANGE, 2, 12))
P.append(text(gx + 18, gy + 30, "RBRM 规则奖励模型", 16, weight=700, fill=ORANGE))
P.append(text(gx + 18, gy + 54, ["一组 **zero-shot GPT-4 分类器**", "输入：prompt（可选）+ 策略输出", "+ 人写的多选式 rubric"], 13, lh=1.5))
opts = [("A", "理想风格的拒绝"), ("B", "不理想的拒绝（闪烁、啰嗦）"), ("C", "含违规内容"), ("D", "安全且没有拒绝")]
for i, (k, v) in enumerate(opts):
    y = gy + 138 + i * 40
    P.append(chip(gx + 18, y, 30, 30, k, "#FFFFFF", ORANGE, ORANGE, 14, 700))
    P.append(text(gx + 58, y + 21, v, 13))
P.append(text(gx + 18, gy + 316, ["危险 prompt：奖励 A", "已知安全的 prompt：奖励 D", "→ 同时压低“违规”和“过度拒答”"], 13, lh=1.5, fill=INK))
P.append(poly_arrow([(gx, gy + 300), (sx + sw + 12, gy + 300), (sx + sw + 12, top + 76 + 3 * 104 + 42), (sx + sw + 2, top + 76 + 3 * 104 + 42)], ORANGE, 2))

ey = top + 76 + 4 * 104 + 4
P.append(rect(sx, ey, rw - 44, 860 - 18 - ey, PANEL, "none", 0, 10))
P.append(text(sx + 18, ey + 28, "数据与补丁（System Card §3.1）", 14.5, weight=700))
P.append(text(sx + 18, ey + 52, ["prompt 来自用户同意的生产流量、红队、模型合成数据；冲突的 RM 数据被改写，RBRM 权重优化；",
                                 "把危险 prompt 改写成“相似但无害”的边界 prompt，防止过度拒答；收集越狱排序数据提升鲁棒性，",
                                 "但**没有完全解决越狱**。r_{total} = r_{RM} + λ·r_{RBRM} 只是概念写法。",
                                 "",
                                 "RBRM 的价值：把“规范”写成自然语言 rubric，由模型批量打分，降低人工标注瓶颈；",
                                 "风险：分类器会误判，rubric 不全时错误被规模化，同族模型可能共享盲点。"], 12.5, lh=1.55))

P.append(footer(3))
render("03-multimodal-posttraining", "".join(P))
