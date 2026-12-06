"""00 · 封面：一句话贡献 + “弄坏 → 编码 → 自回归重建”的数据流作为视觉锚点"""
from lib import *

P = []
# ---------------- left: title block ----------------
P.append(text(60, 92, "论文方法图解 · 共 8 张", 17, fill=MUTED, weight=700))
P.append(text(60, 150, ["BART: Denoising Sequence-to-Sequence", "Pre-training for Natural Language",
                        "Generation, Translation, and Comprehension"], 29, weight=800, lh=1.22))
P.append(text(60, 286, "BART：把文本弄坏再修好，用一个 seq2seq 模型统一理解与生成", 24, weight=600))
P.append(text(60, 318, "Lewis, Liu, Goyal, Ghazvininejad, Mohamed, Levy, Stoyanov, Zettlemoyer · Facebook AI · arXiv 2019-10-29", 13.5, fill=MUTED))

P.append(rect(60, 342, 660, 150, PANEL, LINE, 1.4, 12))
P.append(text(84, 376, "一句话", 15, weight=700))
P.append(text(84, 412, ["用**任意噪声**破坏文档，让**双向 Encoder** 读损坏版本、**自回归 Decoder**",
                        "逐词写回原文。理解任务上与 RoBERTa 打平，摘要、对话、长答案",
                        "等生成任务上刷新最好成绩，XSum 提升约 6 个 ROUGE。"], 17, lh=1.55))

P.append(text(60, 522, "目录", 15, weight=700, fill=MUTED))
toc = ["01 方法总览：BERT + GPT = BART", "02 五种噪声函数",
       "03 Text Infilling 与训练张量", "04 受控对比：哪个目标最稳",
       "05 微调：分类、抽取、生成、翻译", "06 Large 配方与理解任务",
       "07 关键结果：摘要、对话、长答案"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 340, 548 + row * 24, t, 14.5))

# ---------------- right: pipeline ----------------
rx, ry, rw, rh = 770, 60, 770, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "预训练 = 损坏文档 → 完整原文", 18, weight=700))
P.append(text(rx + 24, ry + 64, "蓝 = 双向读取；橙 = 噪声与自回归重建（Figure 1c、§2.2）", 13.5, fill=MUTED))

# original
P.append(text(rx + 40, ry + 112, "原文 x", 14, weight=700, fill=MUTED))
s, _ = token_strip(rx + 140, ry + 88, ["A", "B", "C", ".", "D", "E", "."], w=52)
P.append(s)
P.append(arrow(rx + 300, ry + 140, rx + 300, ry + 176, ORANGE, 2))
P.append(tag(rx + 316, ry + 146, "噪声 C：句子打乱 + span → 一个 [M]", ORANGE))
P.append(text(rx + 40, ry + 222, "C(x)", 14, weight=700, fill=ORANGE))
s, _ = token_strip(rx + 140, ry + 198, ["D", "_", ".", "A", "_", "."], w=52)
P.append(s)
P.append(text(rx + 500, ry + 224, "长度变了，顺序也变了", 13, fill=ORANGE))

# encoder / decoder boxes
ey = ry + 290
P.append(arrow(rx + 200, ry + 244, rx + 200, ey - 4, BLUE, 2))
P.append(box(rx + 40, ey, 320, 120, "双向 Encoder", 20, BLUE_LL, BLUE, 2, color=BLUE,
             sub=["无因果遮罩，读完整份损坏文档", "base 6 层 / large 12 层"], sub_size=13.5))
P.append(box(rx + 420, ey, 320, 120, "自回归 Decoder", 20, ORANGE_LL, ORANGE, 2, color=ORANGE,
             sub=["因果自注意力 + cross-attention", "每个位置都算重建 loss"], sub_size=13.5))
P.append(arrow(rx + 362, ey + 60, rx + 416, ey + 60, INK, 2.2))
P.append(text(rx + 389, ey + 48, "H", 15, weight=700, anchor="middle", family=MATH, italic=True))

# decoder in/out (below the decoder)
oy = ey + 136
P.append(text(rx + 408, oy + 26, "Decoder 输出 = 原文 x", 14, fill=ORANGE, weight=700, anchor="end"))
s, _ = token_strip(rx + 420, oy, ["A", "B", "C", ".", "D", "E", "."], w=40, gap=4, size=13, color=ORANGE)
P.append(s)
P.append(text(rx + 408, oy + 74, "Decoder 输入 = 原文右移一位", 14, fill=MUTED, anchor="end"))
s, _ = token_strip(rx + 420, oy + 48, ["<s>", "A", "B", "C", ".", "D", "E"], w=40, gap=4, size=13)
P.append(s)

P.append(rect(rx + 24, ry + 540, rw - 48, 60, PANEL, "none", 0, 10))
P.append(ctext(rx + rw / 2, ry + 570, "L = − Σ_{t} log p( x_{t} | x_{<t}, C(x) )", 22, family=MATH, weight=600))

# ---------------- bottom stat cards ----------------
cy = 716
stats = [("+6.3", "XSum ROUGE-1", "45.14 vs 38.81（BERTSUMEXTABS）", ORANGE),
         ("44.16", "CNN/DM ROUGE-1", "此前最好 43.33（UniLM）", ORANGE),
         ("94.6", "SQuAD 1.1 F1", "与 RoBERTa 持平，GLUE 有赢有输", BLUE),
         ("+1.16", "WMT16 Ro→En BLEU", "37.96，高于回译基线 36.80", ORANGE)]
cw = (W - 120 - 3 * 20) / 4
for i, (big, lab, sub, col) in enumerate(stats):
    x = 60 + i * (cw + 20)
    P.append(rect(x, cy, cw, 124, "#FFFFFF", LINE, 1.2, 12))
    P.append(text(x + 22, cy + 52, big, 34, weight=800, fill=col))
    P.append(text(x + 22, cy + 84, lab, 15, weight=600))
    P.append(text(x + 22, cy + 110, sub, 13, fill=MUTED))

P.append(text(60, H - 22, SOURCE, 13, fill=FAINT))
P.append(text(W - 60, H - 22, f"00 / {TOTAL_PAGES:02d}", 15, fill=MUTED, weight=600, anchor="end"))
render("00-cover", "".join(P))
