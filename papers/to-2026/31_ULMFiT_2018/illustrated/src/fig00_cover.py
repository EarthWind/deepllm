"""00 · 封面：一句话贡献 + “三阶段、同一个 LM”的视觉锚点"""
from lib import *

P = []
# ---------------- left: title block ----------------
P.append(text(60, 92, "论文方法图解 · 共 7 张", 17, fill=BLUE, weight=700))
P.append(text(60, 156, ["Universal Language Model", "Fine-tuning for Text Classification"], 35, weight=800, lh=1.25))
P.append(text(60, 252, "ULMFiT：把 ImageNet 式迁移学习搬进 NLP", 26, weight=600))
P.append(text(60, 284, "Jeremy Howard, Sebastian Ruder · fast.ai / NUI Galway · ACL 2018", 14, fill=MUTED))

P.append(rect(60, 310, 640, 150, BLUE_LL, BLUE, 1.4, 12))
P.append(text(84, 344, "一句话", 15, weight=700, fill=BLUE))
P.append(text(84, 380, ["先在 Wikipedia 上训练一个 3 层 LSTM 语言模型，再在目标文本上微调 LM，",
                        "最后接分类头微调。靠**判别式微调、STLR、渐进解冻**防止灾难性遗忘：",
                        "**同一套结构和超参，6 个文本分类数据集全部刷新 SOTA。**"], 17, lh=1.55))

P.append(text(60, 498, "三个阶段", 15, weight=700, fill=MUTED))
stages = [("① 通用 LM 预训练", "WikiText-103", BLUE, BLUE_L),
          ("② 目标任务 LM 微调", "Discr + STLR", BLUE, BLUE_LL),
          ("③ 分类器微调", "+ 渐进解冻", ORANGE, ORANGE_L)]
for i, (a, b_, col, fill) in enumerate(stages):
    x = 60 + i * 216
    P.append(rect(x, 512, 204, 72, fill, col, 1.5, 10))
    P.append(ctext(x + 102, 536, a, 16, fill=col, weight=700))
    P.append(ctext(x + 102, 564, b_, 13, fill=INK))
    if i:
        P.append(arrow(x - 11, 548, x - 1, 548, INK, 2))

P.append(text(60, 622, "目录", 15, weight=700, fill=MUTED))
toc = ["01 方法总览：三阶段迁移", "02 通用预训练：AWD-LSTM",
       "03 LM 微调：判别式学习率 + STLR", "04 分类器微调：池化与渐进解冻",
       "05 样本效率与稳定性", "06 关键结果"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 330, 648 + row * 25, t, 14))

# ---------------- right: same LM stack, three stages ----------------
rx, ry, rw, rh = 760, 60, 780, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "同一个 LM 主干，依次经历三种数据", 18, weight=700))
P.append(text(rx + 24, ry + 64, "前两阶段都预测下一个词；第三阶段换成分类头，自顶向下逐层解冻（论文 Figure 1）", 14, fill=MUTED))

cols = [("(a) LM 预训练", "The gold dollar or gold", BLUE, [0, 0, 0, 0]),
        ("(b) LM 微调", "The best scene ever", BLUE, [0, 0, 0, 0]),
        ("(c) 分类器微调", "The best scene ever", ORANGE, [3, 2, 1, 0])]
layer_names = ["Embedding", "Layer 1", "Layer 2", "Layer 3"]
colw = 220
for ci, (title, sent, col, thaw) in enumerate(cols):
    x = rx + 40 + ci * (colw + 30)
    cx = x + colw / 2
    P.append(ctext(cx, ry + 106, title, 16, fill=col, weight=700))
    # head
    if ci < 2:
        P.append(box(x + 20, ry + 130, colw - 40, 46, "Softmax（词表）", 15, fill=BLUE_L, stroke=BLUE, color=BLUE))
    else:
        P.append(box(x + 20, ry + 130, colw - 40, 46, "分类头（2 个线性块）", 15, fill=ORANGE_L, stroke=ORANGE,
                     color=ORANGE))
        P.append(tag(x + colw - 26, ry + 142, "1", fill=ORANGE, size=12, pad=6, h=22))
    for li in range(4):
        y = ry + 420 - li * 66
        if ci == 2:
            # shading = unfreeze order: top first
            order = 5 - li  # head → 1, Layer3 → 2, …, Emb → 5
            fill = mix(ORANGE_L, "#FFFFFF", (order - 1) / 5)
            stroke = ORANGE
        else:
            fill = PANEL if ci == 0 else BLUE_LL
            stroke = BLUE if li else INK
        P.append(box(x + 20, y, colw - 40, 46, layer_names[li], 15, fill=fill, stroke=stroke, weight=600))
        if ci == 2:
            P.append(tag(x + colw - 26, y + 11, f"{5 - li}", fill=ORANGE, size=12, pad=6, h=22))
        P.append(arrow(cx, y, cx, y - 18, MUTED, 1.3))
    P.append(text(cx, ry + 500, sent, 13, fill=MUTED, anchor="middle", italic=True))
    P.append(arrow(cx, ry + 486, cx, ry + 468, MUTED, 1.3))
    if ci:
        P.append(arrow(x - 26, ry + 300, x - 6, ry + 300, INK, 2.2))

P.append(rect(rx + 40, ry + 530, rw - 80, 66, PANEL, LINE, 1.2, 10))
P.append(text(rx + 60, ry + 558, ["(c) 中的数字 = 解冻顺序：先训新分类头，之后每个 epoch 多解冻一层，直到最“通用”的嵌入层。",
                                  "主干在三个阶段始终是同一个 AWD-LSTM；只有分类头是从零学习的参数。"], 14, lh=1.55))

# ---------------- bottom stat cards ----------------
cy = 712
stats = [("6 / 6", "数据集刷新 SOTA", "情感、问题、主题三类分类任务", BLUE),
         ("18–24%", "多数数据集误差下降", "相对此前最佳（论文摘要）", ORANGE),
         ("4.6%", "IMDb 测试误差", "此前最佳 5.9，CoVe 8.2", ORANGE),
         ("100 条", "标注样本即可", "≈ 从零训练用 10× 数据的效果", BLUE)]
cw = (W - 120 - 3 * 20) / 4
for i, (big, lab, sub, col) in enumerate(stats):
    x = 60 + i * (cw + 20)
    P.append(rect(x, cy, cw, 128, "#FFFFFF", LINE, 1.2, 12))
    P.append(text(x + 22, cy + 52, big, 34, weight=800, fill=col))
    P.append(text(x + 22, cy + 84, lab, 15, weight=600))
    P.append(text(x + 22, cy + 110, sub, 13, fill=MUTED))

P.append(text(60, H - 22, SOURCE, 13, fill=FAINT))
P.append(text(W - 60, H - 22, f"00 / {TOTAL_PAGES:02d}", 15, fill=MUTED, weight=600, anchor="end"))
render("00-cover", "".join(P))
