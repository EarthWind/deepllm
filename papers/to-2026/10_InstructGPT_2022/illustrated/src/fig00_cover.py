"""00 · 封面：同一个提示，GPT-3 续写、InstructGPT 照做；示范 → 排序 → 强化学习"""
from lib import *

P = []
P.append(text(60, 92, "论文方法图解 · 共 7 张", 17, weight=700))
P.append(text(60, 152, ["Training language models to follow", "instructions with human feedback"], 33, weight=800, lh=1.25))
P.append(text(60, 246, "InstructGPT：先示范，再排序，最后用强化学习照着偏好改", 23, weight=600))
P.append(text(60, 280, "Ouyang, Wu, Jiang, Almeida, Wainwright 等 20 位作者 · OpenAI · 2022", 14, fill=MUTED))

P.append(rect(60, 306, 640, 154, PANEL, LINE, 1.4, 12))
P.append(text(84, 340, "一句话", 15, weight=700, fill=MUTED))
P.append(text(84, 376, ["模型变大，不会自动变得听话。约 40 位标注员写示范、给回答排序，",
                        "训练出一个会打分的奖励模型，再用 PPO 微调 GPT-3：",
                        "**1.3B 的 InstructGPT，比 175B 的 GPT-3 更受标注员偏好。**"], 17, lh=1.55))

P.append(text(60, 498, "两样东西", 15, weight=700, fill=MUTED))
cards = [("策略模型", "GPT-3 → SFT → PPO-ptx", POL, POL_L),
         ("人类反馈", "示范 13k · 排序 33k → 6B 奖励模型", HF, HF_L)]
P.append(legend(700, 494, ("pol", "hf")))
for i, (a, b_, col, fill) in enumerate(cards):
    x = 60 + i * 340
    P.append(rect(x, 512, 300, 72, fill, col, 1.5, 10))
    P.append(ctext(x + 150, 536, a, 17, fill=col, weight=700))
    P.append(ctext(x + 150, 564, b_, 13))
P.append(ctext(380, 548, "+", 24, weight=700))

P.append(text(60, 622, "目录", 15, weight=700, fill=MUTED))
toc = ["01 方法总览：示范、排序、强化学习", "02 数据与标注员：三份数据、约 40 人",
       "03 奖励模型：把排序变成分数", "04 PPO-ptx：追高分，但别走远",
       "05 关键结果：赢在哪、差在哪", "06 局限：到底对齐到了谁"]
for i, t in enumerate(toc):
    P.append(text(60 + (i % 2) * 330, 648 + (i // 2) * 25, t, 14))

# ---------------- right ----------------
rx, ry, rw, rh = 760, 60, 780, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "同一个问题：GPT-3 在“续写”，InstructGPT 在“回答”（Figure 8）", 18, weight=700))
P.append(rect(rx + 24, ry + 60, rw - 48, 58, PANEL2, MUTED, 1.2, 8))
P.append(text(rx + 42, ry + 84, "What is the purpose of the list C in the code below?", 14, family=MONO, weight=600))
P.append(text(rx + 42, ry + 106, "def binomial_coefficient(n, r): …", 13, family=MONO, fill=MUTED))
hw = (rw - 48 - 24) / 2
for i, (col, fill, ttl, why, lines, fam) in enumerate([
    (MUTED, PANEL, "GPT-3 175B", "把问题续写成一道选择题", ["A. to store the value of C[0]", "B. to store the value of C[1]",
                                                  "C. to store the value of C[i]", "D. to store the value of C[i - 1]"], MONO),
    (POL, POL_LL, "InstructGPT 175B", "直接解释 C 的用途（仍不完全正确）", ["The list C in this code is used to store",
                                                  "the values of the binomial coefficient", "as the function iterates through",
                                                  "the values of n and r. […]"], FONT)]):
    x = rx + 24 + i * (hw + 24)
    P.append(arrow(x + hw / 2, ry + 120, x + hw / 2, ry + 144, col, 1.8))
    P.append(rect(x, ry + 148, hw, 168, fill, col, 1.6, 10))
    P.append(text(x + 18, ry + 178, ttl, 17, weight=800, fill=col if col == POL else INK))
    P.append(text(x + 18, ry + 304, why, 13, fill=MUTED, weight=600))
    P.append(text(x + 18, ry + 206, lines, 13, family=fam, lh=1.7))

sy = ry + 344
P.append(line(rx + 24, sy, rx + rw - 24, sy, LINE, 1.2))
P.append(text(rx + 24, sy + 32, "中间差的是三步人类反馈", 16, weight=700))
steps = [("1", "写示范", "标注员亲手写回答", "微调 GPT-3 → SFT 模型"), ("2", "排名次", "同题 4–9 个回答排序", "训练 6B 奖励模型"),
         ("3", "练高分", "奖励模型自动打分", "PPO 微调 SFT 模型")]
sw = 224
for i, (n, a, b_, c) in enumerate(steps):
    x = rx + 24 + i * (sw + 30)
    P.append(rect(x, sy + 50, sw, 132, "#FFFFFF", LINE, 1.2, 10))
    P.append(step_badge(x + 26, sy + 80, n))
    P.append(text(x + 50, sy + 86, a, 18, weight=800))
    P.append(text(x + 18, sy + 122, b_, 15, fill=HF, weight=700))
    P.append(text(x + 18, sy + 156, c, 15, fill=HF if i == 1 else POL, weight=700))
    if i < 2:
        P.append(arrow(x + sw + 3, sy + 116, x + sw + 27, sy + 116, INK, 1.8))
P.append(text(rx + 24, sy + 214, "模型结构和 GPT-3 完全相同，没有新的网络层；变的只是训练数据和目标。第 2、3 步可以反复迭代。", 14, fill=MUTED))
P.append(text(rx + 24, sy + 242, "例子为作者挑选的 prompt，输出未挑选；GPT-3 对这个问题约一半的时候会正面作答。", 12, fill=MUTED))

cy = 712
stats = [("85 ± 3%", "175B 对 175B GPT-3 的偏好率", "对加了 few-shot 提示的 GPT-3：71 ± 4%", POL),
         ("1.3B > 175B", "标注员更偏好小模型的输出", "参数少 100 多倍，限 API prompt 分布", POL),
         ("21%", "闭域任务的幻觉率", "GPT-3 为 41%", POL),
         ("60 vs 3,640", "PF-days：PPO-ptx 与预训练", "对齐算力约为 GPT-3 预训练的 1.6%", POL)]
cw = (W - 120 - 60) / 4
for i, (big, lab, sub, col) in enumerate(stats):
    x = 60 + i * (cw + 20)
    P.append(rect(x, cy, cw, 128, "#FFFFFF", LINE, 1.2, 12))
    P.append(text(x + 22, cy + 52, big, 34, weight=800, fill=col))
    P.append(text(x + 22, cy + 86, lab, 15, weight=700))
    P.append(text(x + 22, cy + 112, sub, 12, fill=MUTED))
P.append(footer(0))
render("00-cover", "".join(P))
