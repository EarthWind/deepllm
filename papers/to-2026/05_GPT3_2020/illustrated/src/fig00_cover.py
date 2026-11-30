"""00 · 封面：一句话贡献 + “把几个例子写进输入，参数不动，模型当场学会任务”的视觉锚点"""
from lib import *

P = []
# ---------------- left: title block ----------------
P.append(text(60, 92, "论文方法图解 · 共 7 张", 17, fill=INK, weight=700))
P.append(text(60, 156, ["Language Models are", "Few-Shot Learners"], 35, weight=800, lh=1.25))
P.append(text(60, 252, "GPT-3：把几个例子写进输入，模型当场学会任务", 24, weight=600))
P.append(text(60, 284, "Brown, Mann, Ryder, Subbiah 等 31 位作者 · OpenAI · 2020", 14, fill=MUTED))

P.append(rect(60, 310, 640, 150, PANEL, LINE, 1.4, 12))
P.append(text(84, 344, "一句话", 15, weight=700, fill=MUTED))
P.append(text(84, 380, ["在 3000 亿 token 上训练一个 1750 亿参数的语言模型，",
                        "**不更新任何参数**，只在输入里放任务描述和几个示例，模型就能照着做：",
                        "**TriviaQA few-shot 71.2%，超过微调过的闭卷 SOTA。**"], 17, lh=1.55))

P.append(text(60, 498, "两样东西", 15, weight=700, fill=MUTED))
P.append(legend(700, 494, ("lm", "prompt")))
cards = [("一个超大语言模型", "175B 参数 · 96 层 · 上下文 2048", LM, LM_L),
         ("上下文里的几个例子", "K = 0（zero）/ 1（one）/ 10–100（few）", PROMPT, PROMPT_L)]
for i, (a, b_, col, fill) in enumerate(cards):
    x = 60 + i * 340
    P.append(rect(x, 512, 300, 72, fill, col, 1.5, 10))
    P.append(ctext(x + 150, 536, a, 17, fill=col, weight=700))
    P.append(ctext(x + 150, 564, b_, 13, fill=INK))
P.append(ctext(380, 548, "+", 24, fill=INK, weight=700))

P.append(text(60, 622, "目录", 15, weight=700, fill=MUTED))
toc = ["01 方法总览：zero / one / few-shot 与微调", "02 模型与数据：8 种规模、5 份语料",
       "03 上下文学习：例子越多、模型越大越好", "04 关键结果：强在哪、弱在哪",
       "05 以假乱真的新闻与数据污染", "06 局限与影响"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 330, 648 + row * 25, t, 14))

# ---------------- right: a few-shot prompt, frozen model ----------------
rx, ry, rw, rh = 760, 60, 780, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "参数一个都不改：把任务描述和几个例子写进输入，模型接着写", 18, weight=700))
P.append(segs(rx + 24, ry + 72, [("这就是论文说的 ", MUTED, 400), ("in-context learning", INK, 700),
                                 ("（上下文学习）：学习发生在一次前向计算里", MUTED, 400)], 15))

lines = [("Translate English to French:", "prompt", "任务描述"),
         ("sea otter => loutre de mer", "prompt", "示例 1"),
         ("peppermint => menthe poivrée", "prompt", "示例 2"),
         ("plush girafe => girafe peluche", "prompt", "示例 3"),
         ("cheese =>", "ctx", "要回答的问题")]
lx, ly, lw, lh_ = rx + 24, ry + 104, 330, 46
P.append(rect(lx - 8, ly - 10, lw + 16, len(lines) * lh_ + 14, PANEL, LINE, 1.2, 10))
for i, (s, kind, note) in enumerate(lines):
    y = ly + i * lh_
    if kind == "prompt":
        P.append(rect(lx, y, lw, 34, PROMPT_LL, PROMPT, 1.2, 6))
        P.append(text(lx + 12, y + 23, s, 14, family=MONO, fill=PROMPT, weight=600))
    else:
        P.append(rect(lx, y, lw, 34, PANEL2, LINE, 1.2, 6))
        P.append(text(lx + 12, y + 23, s, 14, family=MONO, fill=INK, weight=600))
    P.append(text(lx + lw + 14, y + 23, note, 12, fill=MUTED))
# brace for K examples
bx = lx + lw + 74
P.append(path(f"M{bx},{ly + lh_ + 4} Q{bx + 10},{ly + lh_ + 4} {bx + 10},{ly + lh_ + 20} L{bx + 10},{ly + 2.5 * lh_ - 6} "
              f"Q{bx + 10},{ly + 2.5 * lh_ + 4} {bx + 20},{ly + 2.5 * lh_ + 4} Q{bx + 10},{ly + 2.5 * lh_ + 4} {bx + 10},{ly + 2.5 * lh_ + 14} "
              f"L{bx + 10},{ly + 4 * lh_ - 20} Q{bx + 10},{ly + 4 * lh_ - 4} {bx},{ly + 4 * lh_ - 4}", PROMPT, 1.6))
P.append(text(bx + 28, ly + 2.5 * lh_ + 9, "K 个示例", 14, fill=PROMPT, weight=700))

# model + output
mx, my, mw, mh = rx + 560, ry + 104, 190, 176
P.append(arrow(bx + 102, ly + 2.5 * lh_ + 4, mx - 6, ly + 2.5 * lh_ + 4, INK, 1.8))
P.append(rect(mx, my, mw, mh, LM_LL, LM, 2, 14))
P.append(ctext(mx + mw / 2, my + 44, "GPT-3", 28, fill=LM, weight=800))
P.append(ctext(mx + mw / 2, my + 88, ["175B 参数", "预测下一个 token"], 14, fill=INK, lh=1.5))
P.append(rect(mx + 30, my + 124, mw - 60, 34, "#FFFFFF", MUTED, 1.2, 17))
P.append(ctext(mx + mw / 2, my + 141, "参数冻结 · 不求梯度", 12, fill=MUTED, weight=600))
P.append(arrow(mx + mw / 2, my + mh + 4, mx + mw / 2, my + mh + 36, LM, 1.8))
P.append(rect(mx + 40, my + mh + 40, mw - 80, 36, LM_LL, LM, 1.2, 6, dash="4 3"))
P.append(ctext(mx + mw / 2, my + mh + 58, "fromage", 15, fill=LM, weight=700, family=MONO))

# K settings strip
sy = ry + 400
P.append(line(rx + 24, sy - 14, rx + rw - 24, sy - 14, LINE, 1.2))
P.append(text(rx + 24, sy + 14, "三种设置只差“给几个例子”，模型完全相同（Figure 2.1）", 15, weight=700))
sets = [("Zero-shot", "只给任务描述", 0), ("One-shot", "描述 + 1 个例子", 1), ("Few-shot", "描述 + K 个例子（10–100）", 4)]
for i, (name, desc, k) in enumerate(sets):
    x = rx + 24 + i * 248
    P.append(rect(x, sy + 32, 232, 112, "#FFFFFF", LINE, 1.2, 10))
    P.append(text(x + 16, sy + 60, name, 16, weight=700, fill=INK))
    P.append(text(x + 16, sy + 82, desc, 12, fill=MUTED))
    bars = [("prompt", 150)] + [("prompt", 150)] * k + [("ctx", 90)]
    by = sy + 96
    if k == 0:
        bars = [("prompt", 150), ("ctx", 90)]
    for j, (kind, w) in enumerate(bars[:6]):
        bw = 200 / max(len(bars[:6]), 1) - 4
        f, s = (PROMPT_L, PROMPT) if kind == "prompt" else (PANEL2, MUTED)
        P.append(rect(x + 16 + j * (bw + 4), by, bw, 30, f, s, 1.2, 4))
P.append(text(rx + 24, ry + 590, "提示格式按原文 Figure 2.1（英译法）。橙色 = 写进输入的任务描述与示例；灰色 = 要回答的问题；虚线框 = GPT-3 生成的内容。",
              12, fill=MUTED))

# ---------------- bottom stat cards (all are GPT-3 results -> LM colour) ----------------
cy = 712
stats = [("175B", "参数，96 层 Transformer", "GPT-2 为 1.5B；比此前最大的稠密模型大 10 倍"),
         ("71.2%", "TriviaQA 闭卷问答（few-shot）", "微调的 T5-11B+SSM 为 60.5%"),
         ("86.4%", "LAMBADA 准确率（few-shot）", "此前 SOTA 68.0%"),
         ("52%", "人分辨 GPT-3 新闻的准确率", "随机猜 50%；故意做差的对照模型 86%")]
cw = (W - 120 - 3 * 20) / 4
for i, (big, lab, sub) in enumerate(stats):
    x = 60 + i * (cw + 20)
    P.append(rect(x, cy, cw, 128, "#FFFFFF", LINE, 1.2, 12))
    P.append(text(x + 22, cy + 52, big, 34, weight=800, fill=LM))
    P.append(text(x + 22, cy + 86, lab, 15, weight=700))
    P.append(text(x + 22, cy + 112, sub, 12, fill=MUTED))

P.append(footer(0))
render("00-cover", "".join(P))
