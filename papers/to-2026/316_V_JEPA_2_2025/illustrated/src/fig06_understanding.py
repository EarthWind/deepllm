"""06 · 理解与预测：冻结编码器分类（表 4）、EK100 动作预判（表 5、表 20）"""
from lib import *

P = []
P.append(header("理解与预测：动作类任务明显领先，外观类追近图文模型",
                 "表 4：冻结编码器 + 4 层 attentive probe，所有模型同一协议；表 5：Epic-Kitchens-100，提前 1 秒预判人要做的动作",
                 6, "06 · 理解：分类 · 预测：动作预判"))
TOP = 176

cols = ["平均", "SSv2", "Diving-48", "Jester", "K400", "COIN", "IN1K"]
data = [("DINOv2", "1.1B", "图像·自监督", [81.1, 50.7, 82.5, 93.4, 83.6, 90.7, 86.1]),
        ("PE-core G", "1.9B", "图文对比", [82.3, 55.4, 76.9, 90.0, 88.5, 95.3, 87.6]),
        ("SigLIP2", "1.2B", "图文对比", [81.1, 49.9, 75.3, 91.0, 87.3, 95.1, 88.0]),
        ("V-JEPA ViT-H", "600M", "视频·自监督", [85.2, 74.3, 87.9, 97.7, 84.5, 87.1, 80.0]),
        ("InternVideo2-s2", "1B", "视频文本", [87.0, 69.7, 86.4, 97.0, 89.4, 93.8, 85.8]),
        ("V-JEPA 2 ViT-g", "1B", "视频·自监督", [87.5, 75.3, 90.1, 97.7, 86.6, 90.7, 84.6]),
        ("V-JEPA 2 ViT-g384", "1B", "视频·自监督", [88.2, 77.3, 90.2, 97.8, 87.3, 91.1, 85.1])]
TW = 1010
P.append(rect(60, TOP, TW, 674, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, TOP + 32, "分类（表 4）：深浅 = 该列排名，粗体 = 该列最高", 16, weight=800))
c0, cw = 330, (TW - 290) / len(cols)
gy = TOP + 72
P.append(ctext(c0 + cw * 2.5, gy - 8, "动作理解", 12, fill=MUTED, weight=700))
P.append(ctext(c0 + cw * 5.5, gy - 8, "外观理解", 12, fill=MUTED, weight=700))
P.append(line(c0 + cw + 6, gy, c0 + 4 * cw - 6, gy, MUTED, 1))
P.append(line(c0 + 4 * cw + 6, gy, c0 + 7 * cw - 6, gy, MUTED, 1))
for j, cn in enumerate(cols):
    P.append(ctext(c0 + j * cw + cw / 2, gy + 20, cn, 12.5, weight=800 if j == 0 else 600))
for i, (m, p, kind, vals) in enumerate(data):
    y = gy + 40 + i * 70
    ours = m.startswith("V-JEPA 2")
    P.append(text(80, y + 22, m, 14.5, weight=800 if ours else 500, fill=BLUE if ours else INK))
    P.append(text(80, y + 42, f"{p} · {kind}", 12, fill=MUTED))
    for j, v in enumerate(vals):
        col = sorted({d[3][j] for d in data})
        rank = col.index(v) / (len(col) - 1)
        best = v == max(d[3][j] for d in data)
        fill = mix("#FFFFFF", BLUE if ours else FAINT, 0.12 + 0.55 * rank)
        P.append(rect(c0 + j * cw + 3, y + 2, cw - 6, 50, fill, INK if best else "none", 1.4 if best else 0, 4))
        P.append(ctext(c0 + j * cw + cw / 2, y + 27, f"{v}", 14.5, weight=800 if best else 400))
P.append(text(80, TOP + 622, wrap("SSv2 比最好的图文模型高 20 多个点；ImageNet 仍比 SigLIP2 低约 3 个点。ViT-g384 用 384² 分辨率、SSv2 用 64 帧，和其他行不完全同协议。V-JEPA 的数字是在新 probe 下重测的，比原论文高。", TW - 40, 12.5), 12.5, lh=1.45))

# ---------------- EK100 ----------------
RX = 60 + TW + 18
RW = W - 60 - RX
P.append(rect(RX, TOP, RW, 674, "#FFFFFF", LINE, 1.2, 12))
P.append(text(RX + 20, TOP + 32, "动作预判（表 5，EK100）", 16, weight=800))
P.append(text(RX + 20, TOP + 56, "动作 recall@5；提前 1 秒，3568 种动词 + 名词组合", 12.5, fill=MUTED))
ek = [("InAViT", "160M", 25.8, False), ("Video-LLaMA", "7B", 26.0, False), ("PlausiVL", "8B", 27.6, False),
      ("V-JEPA 2 ViT-L", "300M", 32.7, True), ("V-JEPA 2 ViT-H", "600M", 36.5, True),
      ("V-JEPA 2 ViT-g", "1B", 38.0, True), ("V-JEPA 2 ViT-g384", "1B", 39.7, True)]
for i, (m, p, v, ours) in enumerate(ek):
    y = TOP + 92 + i * 48
    P.append(text(RX + 20, y + 16, m, 13, weight=700 if ours else 400, fill=BLUE if ours else INK))
    P.append(text(RX + 175, y + 16, p, 12, fill=MUTED))
    P.append(rect(RX + 220, y + 4, (RW - 290) * v / 42, 18, BLUE if ours else FAINT, "none", 0, 3))
    P.append(text(RX + 226 + (RW - 290) * v / 42, y + 18, f"{v}", 12.5, weight=800 if ours else 500, fill=BLUE if ours else MUTED))
P.append(text(RX + 20, TOP + 440, "300M 的 ViT-L 已经超过 8B 的 PlausiVL；ViT-g384 相对 +44%", 12.5, fill=INK, weight=600))
P.append(rect(RX + 20, TOP + 470, RW - 40, 180, ORANGE_LL, ORANGE_L, 1, 8))
P.append(text(RX + 36, TOP + 500, "“预测”贡献多少（附录表 20）", 13.5, weight=800, fill=ORANGE))
for i, (a, v) in enumerate([("只用编码器输出", 39.1), ("只用预测器输出", 20.2), ("两者拼在一起", 39.7)]):
    y = TOP + 534 + i * 28
    P.append(text(RX + 36, y, a, 12.5))
    P.append(text(RX + 200, y, f"{v}", 12.5, weight=800))
P.append(text(RX + 36, TOP + 630, "提升主要来自编码器的语义理解，论文自己也这么说", 12.5, fill=MUTED))
P.append(footer(6))
render("06-understanding", "".join(P))
