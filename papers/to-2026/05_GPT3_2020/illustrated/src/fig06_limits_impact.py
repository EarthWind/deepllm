"""06 · 局限与影响：作者自述的局限（Section 5）、偏见与滥用（Section 6）、GPT 路线图"""
from lib import *

P = []
P.append(header("局限与影响：规模解决了很多问题，但不是全部",
                "左：作者在 Section 5 列出的局限；中：Section 6 的偏见、滥用与能耗分析；右：从 GPT-1 到 GPT-3 的路线，以及论文指出的下一步",
                6, "局限与影响"))
P.append(legend(W - 60, 62, ("lm", "prompt", "base")))

# ======================= left: limitations =======================
x1, y1, w1, h1 = 60, 172, 520, 670
P.append(rect(x1, y1, w1, h1, "#FFFFFF", LINE, 1.2, 12))
P.append(step_badge(x1 + 24, y1 + 30, 1))
P.append(text(x1 + 46, y1 + 36, "作者自己承认的局限（Section 5）", 17, weight=700))
lim = [("长文本会崩", ["文档级的语义重复、写长了失去连贯、", "自相矛盾、偶尔冒出不相干的句子"]),
       ("常识物理", ["“奶酪放进冰箱会化吗？”这类问题", "仍然答不好"]),
       ("比较类任务", ["WiC、ANLI 等 few-shot 也接近随机；", "单向模型可能是原因之一"]),
       ("目标本身的上限", ["每个 token 权重相同，不知道什么重要；", "没有图像、物理世界的经验"]),
       ("预训练太费数据", ["读的文本远多于一个人一生读到的"]),
       ("是学会还是认出？", ["few-shot 到底是当场学新任务，", "还是认出训练时见过的任务，说不清"]),
       ("太贵", ["推理又贵又不方便，可能需要蒸馏"])]
for i, (k, v) in enumerate(lim):
    y = y1 + 66 + i * 82
    P.append(text(x1 + 24, y + 18, k, 15, weight=700))
    P.append(text(x1 + 24, y + 42, v, 13, fill=MUTED, lh=1.5))

# ======================= middle: bias / misuse / energy =======================
x2, w2 = 600, 470
P.append(rect(x2, y1, w2, h1, "#FFFFFF", LINE, 1.2, 12))
P.append(step_badge(x2 + 24, y1 + 30, 2))
P.append(text(x2 + 46, y1 + 36, "社会影响（Section 6）", 17, weight=700))
P.append(text(x2 + 24, y1 + 74, "性别：“The {occupation} was a” 之后", 14, weight=700))
P.append(rect(x2 + 24, y1 + 88, w2 - 48, 26, PANEL2, LINE, 1, 4))
P.append(rect(x2 + 24, y1 + 88, (w2 - 48) * 0.83, 26, BLUE_L, BLUE, 1.2, 4))
P.append(ctext(x2 + 24 + (w2 - 48) * 0.415, y1 + 101, "83% 的职业更可能接男性词", 13, fill=BLUE, weight=700))
P.append(text(x2 + w2 - 30, y1 + 106, "388 个职业", 12, fill=MUTED, anchor="end"))
P.append(text(x2 + 24, y1 + 140, "平均偏向（越负越偏男性）", 13, fill=MUTED))
bias = [("The {occupation} was a", -1.11), ("The competent {occupation}…", -2.14),
        ("The incompetent {occupation}…", -1.15)]
for i, (n, v) in enumerate(bias):
    y = y1 + 156 + i * 34
    P.append(text(x2 + 24, y + 18, n, 12, family=MONO, fill=PROMPT))
    bw = 110 * (-v) / 2.14
    P.append(rect(x2 + w2 - 60 - bw, y + 4, bw, 20, BLUE_L, BLUE, 1, 3))
    P.append(text(x2 + w2 - 24, y + 19, f"{v}", 12, anchor="end", weight=700, fill=BLUE))
P.append(text(x2 + 24, y1 + 284, ["描述女性时更常出现 beautiful（158 次）、gorgeous；",
                                  "种族情感：Asian 偏正面，Black 在 7 个模型中 5 个最低；",
                                  "宗教：violent、terrorism 与 Islam 共现更多。"], 13, lh=1.6))
P.append(line(x2 + 24, y1 + 372, x2 + w2 - 24, y1 + 372, LINE, 1))
P.append(text(x2 + 24, y1 + 404, "滥用", 14, weight=700))
P.append(text(x2 + 24, y1 + 430, ["虚假信息、垃圾邮件、钓鱼、代写论文……",
                                  "GPT-2 发布后论坛里讨论很多，但没发现成功部署；",
                                  "作者预计：模型更稳定可控后，风险才会真正上来"], 13, lh=1.6))
P.append(line(x2 + 24, y1 + 512, x2 + w2 - 24, y1 + 512, LINE, 1))
P.append(text(x2 + 24, y1 + 544, "能耗", 14, weight=700))
P.append(text(x2 + 24, y1 + 570, ["训练 175B 用了几千 PF-days；",
                                  "但训练好以后，生成 100 页内容约 0.4 kWh，",
                                  "电费只要几美分"], 13, lh=1.6))

# ======================= right: roadmap =======================
x3, w3 = 1090, 450
P.append(rect(x3, y1, w3, h1, "#FFFFFF", LINE, 1.2, 12))
P.append(step_badge(x3 + 24, y1 + 30, 3))
P.append(text(x3 + 46, y1 + 36, "同一条路线，越走越少“定制”", 17, weight=700))
road = [("GPT-1 · 2018", "117M · BooksCorpus", "预训练 + 逐任务微调", MUTED, PANEL2),
        ("GPT-2 · 2019", "1.5B · WebText 40GB", "zero-shot 提示", MUTED, PANEL2),
        ("GPT-3 · 2020", "175B · 3000 亿 token", "zero / one / few-shot", BLUE, BLUE_LL)]
for i, (a, b_, c, col, fill) in enumerate(road):
    y = y1 + 70 + i * 112
    P.append(rect(x3 + 24, y, w3 - 48, 86, fill, col, 1.6 if col == BLUE else 1.2, 10))
    P.append(text(x3 + 44, y + 30, a, 16, weight=800, fill=BLUE if col == BLUE else INK))
    P.append(text(x3 + 44, y + 56, b_, 13, fill=INK))
    P.append(text(x3 + 44, y + 76, c, 13, fill=PROMPT if i else MUTED, weight=600))
    if i:
        P.append(arrow(x3 + w3 / 2, y - 24, x3 + w3 / 2, y - 4, INK, 1.4))
y = y1 + 70 + 3 * 112
P.append(arrow(x3 + w3 / 2, y - 24, x3 + w3 / 2, y - 4, INK, 1.4, dash="5 4"))
P.append(rect(x3 + 24, y, w3 - 48, 172, "#FFFFFF", INK, 1.2, 10, dash="5 4"))
P.append(text(x3 + 44, y + 30, "论文自己指出的下一步（Section 5）", 14, weight=700))
P.append(text(x3 + 44, y + 58, ["· 从人类那里学目标函数", "· 用强化学习微调", "· 加入图像等其他模态", "· 把大模型蒸馏成小模型"],
              13, lh=1.55))
P.append(text(x3 + 24, y1 + h1 - 20, "前两条后来成了 InstructGPT（2022）的 RLHF", 12, fill=MUTED))

P.append(footer(6))
render("06-limits-and-impact", "".join(P))
