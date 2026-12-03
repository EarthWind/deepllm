"""00 · 封面：一句话贡献 + “谁能看见谁”的注意力可见矩阵作为视觉锚点"""
from lib import *

P = []
# ---------------- left: title block ----------------
P.append(text(60, 92, "论文方法图解 · 共 8 张", 17, fill=MUTED, weight=700))
P.append(text(60, 156, ["BERT: Pre-training of Deep", "Bidirectional Transformers"], 38, weight=800, lh=1.22))
P.append(text(60, 252, "BERT：遮住一部分词，让每一层同时看左右两边", 26, weight=600))
P.append(text(60, 284, "Devlin, Chang, Lee, Toutanova · Google AI Language · NAACL 2019（arXiv 2018-10-11）", 14, fill=MUTED))

P.append(rect(60, 310, 640, 150, PANEL, LINE, 1.4, 12))
P.append(text(84, 344, "一句话", 15, weight=700))
P.append(text(84, 380, ["随机遮住 15% 的词，让多层 Transformer Encoder 用**左右两侧上下文**把它们",
                        "猜回来（MLM），同时判断两段话是否相邻（NSP）；预训练后只加**一个输出层**，",
                        "整体微调，11 项 NLP 任务刷新最好成绩。"], 17, lh=1.55))

P.append(text(60, 490, "三个组成部分", 15, weight=700, fill=MUTED))
parts = [("双向 Encoder", "12 / 24 层 Transformer", BLUE, BLUE_L),
         ("MLM + NSP", "无标注文本上的两个任务", ORANGE, ORANGE_L),
         ("全参数微调", "只新增一个输出层", ORANGE, ORANGE_LL)]
for i, (a, b_, col, fill) in enumerate(parts):
    x = 60 + i * 216
    P.append(rect(x, 502, 204, 68, fill, col, 1.5, 10))
    P.append(ctext(x + 102, 524, a, 16, fill=col, weight=700))
    P.append(ctext(x + 102, 551, b_, 13, fill=INK))
    if i:
        P.append(arrow(x - 11, 536, x - 1, 536, INK, 2))

P.append(text(60, 606, "目录", 15, weight=700, fill=MUTED))
toc = ["01 方法总览：预训练 → 微调", "02 输入表示与模型结构",
       "03 Masked LM：80/10/10", "04 NSP 与预训练配方",
       "05 微调：四类任务一个接口", "06 消融：双向、NSP、规模",
       "07 关键结果：GLUE / SQuAD / SWAG"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 330, 630 + row * 22, t, 14))

# ---------------- right: who can see whom ----------------
rx, ry, rw, rh = 760, 60, 780, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "同一句话，谁能看见谁？", 18, weight=700))
P.append(text(rx + 24, ry + 64, "例句取自论文附录 A.1；行 = 正在计算表示的词，列 = 它能注意到的词", 14, fill=MUTED))

toks = ["the", "man", "went", "to", "[MASK]", "store"]
n, cell = len(toks), 40


def matrix(x0, y0, allow, on, title, sub, col, fill, focus=4):
    out = [rect(x0 - 96, y0 - 96, n * cell + 120, n * cell + 170, fill, col, 1.4, 12)]
    out.append(text(x0 - 76, y0 - 62, title, 16, weight=700, fill=col))
    out.append(text(x0 - 76, y0 - 38, sub, 12, fill=MUTED))
    for j, t in enumerate(toks):
        out.append(text(x0 + j * cell + cell / 2, y0 - 10, t, 11, anchor="middle", fill=INK,
                        weight=700 if j == focus else 400, rotate=-35))
    for i, t in enumerate(toks):
        out.append(text(x0 - 8, y0 + i * cell + cell / 2 + 5, t, 12, anchor="end",
                        weight=700 if i == focus else 400, fill=ORANGE if i == focus else INK))
    out.append(grid(x0, y0, n, n, cell,
                    fill_fn=lambda r, c: (on if r != focus else (ORANGE if allow(r, c) else "#F3F4F6"))
                    if allow(r, c) else "#F3F4F6", stroke="#FFFFFF", sw=2))
    return "".join(out)


gx, gy = rx + 126, ry + 200
P.append(matrix(gx, gy, lambda r, c: c <= r, "#9CA3AF", "GPT：从左到右（因果 mask）",
                "位置 i 只能看 ≤ i 的词", MUTED, PANEL))
bx, by = rx + 496, ry + 200
P.append(matrix(bx, by, lambda r, c: True, BLUE_L, "BERT：双向（不加因果 mask）",
                "每一层里，每个词都能看全句", BLUE, BLUE_LL))
# callouts
P.append(text(gx - 76, gy + n * cell + 44, ["[MASK] 只看到 the man went to，", "看不到右边的 store"], 12, fill=INK, lh=1.45))
P.append(text(bx - 76, by + n * cell + 44, ["[MASK] 同时看到 to 和 store，", "更容易猜出 to ___ store 中间的词"], 12, fill=BLUE, weight=600, lh=1.45))

P.append(rect(rx + 30, ry + 548, rw - 60, 50, PANEL, LINE, 1.2, 8))
P.append(ctext(rx + rw / 2, ry + 573, "MLM 只遮住要预测的词，所以模型可以放心看两边，不会“看见答案”；"
               "ELMo 是两个单向 LSTM 拼接，层内并不双向", 12.5, fill=INK))

# ---------------- bottom stat cards ----------------
cy = 716
stats = [("80.5", "GLUE 官方分数", "比 OpenAI GPT 的 72.8 高 7.7 分", BLUE),
         ("86.7%", "MultiNLI 准确率", "比此前最好 +4.6", BLUE),
         ("93.2", "SQuAD v1.1 测试 F1", "集成 + TriviaQA；+1.5", BLUE),
         ("83.1", "SQuAD v2.0 测试 F1", "单模型，比此前最好 +5.1", ORANGE)]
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
