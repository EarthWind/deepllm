"""00 · 封面：一句话贡献 + “五个实验维度各自的结论”作为视觉锚点"""
from lib import *

P = []
# ---------------- left: title block ----------------
P.append(text(60, 92, "论文方法图解 · 共 10 张", 17, fill=MUTED, weight=700))
P.append(text(60, 156, ["Exploring the Limits of Transfer Learning", "with a Unified Text-to-Text Transformer"], 29,
              weight=800, lh=1.25))
P.append(text(60, 252, "T5：所有 NLP 任务都写成文本到文本，再系统比一遍", 26, weight=600))
P.append(text(60, 284, "Raffel, Shazeer, Roberts, Lee 等 9 位作者 · Google · arXiv 2019-10-23 · JMLR 2020", 14, fill=MUTED))

P.append(rect(60, 310, 660, 150, PANEL, LINE, 1.4, 12))
P.append(text(84, 344, "一句话", 15, weight=700))
P.append(text(84, 380, ["用**统一的 text-to-text 格式**把分类、问答、翻译、摘要放进同一个模型和损失，",
                        "再固定一个基线、**每次只改一个因素**，比较架构、目标、数据、训练方式和规模；",
                        "最后把结论合起来，配上 **C4** 语料放大到 110 亿参数。"], 16.5, lh=1.6))

P.append(text(60, 490, "研究方法的三步", 15, weight=700, fill=MUTED))
parts = [("统一格式", "任务前缀 + 文本输出", ORANGE, ORANGE_L),
         ("逐项消融", "基线 2.2 亿参数 · 34B token", BLUE, BLUE_L),
         ("合并放大", "1T token · 最大 110 亿参数", ORANGE, ORANGE_LL)]
for i, (a, b_, col, fill) in enumerate(parts):
    x = 60 + i * 222
    P.append(rect(x, 502, 210, 68, fill, col, 1.5, 10))
    P.append(ctext(x + 105, 524, a, 16, fill=col, weight=700))
    P.append(ctext(x + 105, 551, b_, 12.5, fill=INK))
    if i:
        P.append(arrow(x - 11, 536, x - 1, 536, INK, 2))

P.append(text(60, 606, "目录", 15, weight=700, fill=MUTED))
toc = ["01 Text-to-text：统一格式", "02 受控基线与训练配置",
       "03 架构对比", "04 预训练目标",
       "05 C4 语料与数据实验", "06 训练策略与多任务",
       "07 4 倍算力怎么花", "08 最终配方与五种规模", "09 关键结果"]
for i, t in enumerate(toc):
    col, row = i % 3, i // 3
    P.append(text(60 + col * 236, 632 + row * 24, t, 14))

# ---------------- right: five axes ----------------
rx, ry, rw, rh = 760, 60, 780, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "五个维度，各选一个答案", 18, weight=700))
P.append(text(rx + 24, ry + 64, "灰 = 比较过的其他选项；橙 = 论文结论，也是最终 T5 的选择（§3.2–§3.7）", 13.5, fill=MUTED))
axes = [("架构", "LM · Prefix LM · 共享参数 · 6+6 层", "标准 Encoder–Decoder"),
        ("预训练目标", "Prefix LM · BERT 式 · 打乱 · MASS 式", "span corruption（长 3，15%）"),
        ("预训练数据", "未过滤 · 新闻 · WebText · 维基 · 维基+书", "C4：大、干净、不重复"),
        ("迁移方式", "Adapter · 逐层解冻 · 纯多任务", "多任务预训练 + 全参数微调"),
        ("扩展规模", "多训 · 大批量 · 集成", "更大模型 + 更多 token")]
for i, (k, others, pick) in enumerate(axes):
    y = ry + 88 + i * 100
    P.append(rect(rx + 16, y, rw - 32, 88, PANEL if i % 2 == 0 else "#FFFFFF", "none", 0, 8))
    P.append(step_badge(rx + 44, y + 44, i + 1, INK, 13))
    P.append(text(rx + 70, y + 36, k, 16, weight=700))
    P.append(text(rx + 70, y + 64, others, 12.5, fill=MUTED))
    P.append(arrow(rx + 400, y + 44, rx + 430, y + 44, ORANGE, 2))
    P.append(rect(rx + 438, y + 22, rw - 32 - 438 + 16 - 16, 44, ORANGE_LL, ORANGE, 1.4, 8))
    P.append(ctext(rx + 438 + (rw - 32 - 438) / 2, y + 44, pick, 14.5, fill=ORANGE, weight=700))
P.append(text(rx + 24, ry + 600, "Text-to-text 让这五组比较能用同一个模型、损失和解码来做", 13, fill=MUTED))

# ---------------- bottom stat cards ----------------
cy = 716
stats = [("18 / 24", "任务刷新纪录", "翻译 3 项未赢", ORANGE),
         ("90.3", "GLUE 测试平均", "此前最好 89.4", BLUE),
         ("88.9", "SuperGLUE 测试平均", "此前 84.6，人类 89.8", ORANGE),
         ("91.26", "SQuAD EM（验证集）", "此前最好 90.1", BLUE)]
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
