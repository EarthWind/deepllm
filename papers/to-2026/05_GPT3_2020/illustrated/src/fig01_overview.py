"""01 · 方法总览：外循环（预训练）学会各种技能，内循环（一次前向）在上下文里认出并执行任务"""
from lib import *

P = []
P.append(header("方法总览：预训练是外循环，上下文学习是内循环",
                "训练和 GPT-2 一样只做“预测下一个 token”；做任务时不更新参数，只把任务描述和示例写进输入（Section 1, 2；Figure 1.1, 2.1）",
                1, "方法总览"))
P.append(legend(W - 60, 62))

# ======================= top: meta-learning (Figure 1.1) =======================
y0, h0 = 172, 300
P.append(rect(60, y0, W - 120, h0, "#FFFFFF", LINE, 1.2, 12))
P.append(step_badge(84, y0 + 30, 1))
P.append(text(106, y0 + 36, "两层循环：语言模型为什么能“当场学会”", 17, weight=700))
# outer loop arrow
P.append(path(f"M200,{y0 + 76} L1440,{y0 + 76}", LM, 3, arrow=True))
P.append(text(200, y0 + 64, "外循环：在海量文本上用 SGD 预训练（更新参数，只做一次）", 15, fill=LM, weight=700))
seqs = [("序列 1：算术", ["5 + 8 = 13", "7 + 2 = 9", "1 + 0 = 1", "3 + 4 = 7"]),
        ("序列 2：纠正拼写", ["gaot => goat", "sakne => snake", "brid => bird", "fsih => fish"]),
        ("序列 3：英译法", ["thanks => merci", "hello => bonjour", "mint => menthe", "wall => mur"])]
for i, (name, items) in enumerate(seqs):
    x = 200 + i * 420
    P.append(rect(x, y0 + 96, 300, 182, PANEL, LINE, 1.2, 10))
    P.append(text(x + 16, y0 + 122, name, 14, weight=700, fill=MUTED))
    for j, it in enumerate(items):
        P.append(text(x + 24, y0 + 154 + j * 32, it, 15, family=MONO, fill=PROMPT if j < 3 else INK, weight=600))
    P.append(path(f"M{x + 326},{y0 + 110} L{x + 326},{y0 + 268}", PROMPT, 2.4, arrow=True))
    P.append(text(x + 346, y0 + 190, "内循环", 13, fill=PROMPT, weight=700))
    P.append(text(x + 346, y0 + 210, "一次前向", 12, fill=MUTED))
P.append(text(84, y0 + 140, ["同一条文本里", "常常重复出现", "同一个小任务"], 13, fill=MUTED, lh=1.5))
P.append(text(84, y0 + 250, ["示意，不代表", "真实训练数据"], 12, fill=FAINT, lh=1.4))

# ======================= bottom-left: four settings (Figure 2.1) =======================
y1, h1 = 492, 350
x1, w1 = 60, 860
P.append(rect(x1, y1, w1, h1, "#FFFFFF", LINE, 1.2, 12))
P.append(step_badge(x1 + 24, y1 + 30, 2))
P.append(text(x1 + 46, y1 + 36, "四种用法：按“用多少任务数据”排成一条线（Section 2）", 17, weight=700))
cols = [("设置", 24), ("输入里有什么", 150), ("更新参数？", 420), ("要多少任务数据", 560)]
ty = y1 + 66
P.append(rect(x1 + 16, ty, w1 - 32, 32, PANEL2, PANEL2, 1, 6))
for lab, dx in cols:
    P.append(text(x1 + dx, ty + 22, lab, 14, weight=700))
rows = [("Fine-tuning", "逐条训练样本，每条后做一次梯度更新", "是", "数千到数十万条标注", MUTED, False),
        ("Few-shot", "任务描述 + K 个示例 + 问题", "否", "K 条（通常 10–100，塞满 2048）", PROMPT, True),
        ("One-shot", "任务描述 + 1 个示例 + 问题", "否", "1 条", PROMPT, True),
        ("Zero-shot", "只有任务描述 + 问题", "否", "0 条", PROMPT, True)]
for i, (name, inp, upd, data, col, ours) in enumerate(rows):
    y = ty + 46 + i * 46
    P.append(text(x1 + 24, y + 20, name, 15, weight=700, fill=INK))
    P.append(text(x1 + 150, y + 20, inp, 14, fill=INK))
    P.append(chip(x1 + 420, y + 2, 60, 28, upd, PANEL2 if upd == "是" else LM_LL, MUTED if upd == "是" else LM,
                  INK if upd == "是" else LM, 14, 700))
    P.append(text(x1 + 560, y + 20, data, 14, fill=INK))
    P.append(line(x1 + 16, y + 38, x1 + w1 - 16, y + 38, "#EEF2F7", 1))
P.append(text(x1 + 24, y1 + 314, ["本文只研究下面三种（模型完全相同，差别只在输入）；GPT-3 原则上也能微调，留作以后。",
                                  "作者认为 one-shot / zero-shot 才是和人类最公平的比较；few-shot 结果最接近 SOTA，所以重点报告。"],
                 13, fill=MUTED, lh=1.55))

# ======================= bottom-right: how it is evaluated =======================
x2, w2 = 940, 600
P.append(rect(x2, y1, w2, h1, "#FFFFFF", LINE, 1.2, 12))
P.append(step_badge(x2 + 24, y1 + 30, 3))
P.append(text(x2 + 46, y1 + 36, "怎么评测（Section 2.4）", 17, weight=700))
items = [("示例从哪来", "每道题都从该任务的训练集里随机抽 K 条，用 1–2 个换行分隔"),
         ("K 取多少", "在开发集上试几个 K，最好的一个用到测试集"),
         ("选择题", "比较每个候选答案的似然（按 token 数归一化）"),
         ("二分类", "选项改成有意义的词（True / False），再按选择题处理"),
         ("生成题", "beam search（宽 4，长度惩罚 0.6），按 F1 / BLEU / EM 打分")]
for i, (k, v) in enumerate(items):
    y = y1 + 70 + i * 52
    P.append(chip(x2 + 24, y, 118, 34, k, PROMPT_LL, PROMPT, PROMPT, 14, 700))
    P.append(text(x2 + 156, y + 23, v, 13, fill=INK))
P.append(text(x2 + 24, y1 + 336, "整个过程只有前向计算：同一份 175B 参数服务所有任务", 13, fill=LM, weight=700))

P.append(footer(1))
render("01-method-overview", "".join(P))
