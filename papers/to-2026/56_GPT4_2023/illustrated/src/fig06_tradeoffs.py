"""06 · 后训练的收益与代价：事实性（Figure 6）、TruthfulQA（Figure 7）、校准（Figure 8）、用户偏好（§4）、局限（§5）"""
from lib import *

P = []
P.append(header("后训练的收益与代价：更有用、更少幻觉，但校准变差",
                "橙 = 后训练（RLHF）带来的变化；蓝 = 预训练 base 模型；灰 = GPT-3.5（§4–§5，Figure 6–8；校准曲线为示意）",
                6, "实验结果 · 可靠性"))

top = 172
cw = (W - 120 - 2 * 20) / 3

# ---------- card 1: factuality + TruthfulQA ----------
x1 = 60
P.append(rect(x1, top, cw, 400, "#FFFFFF", LINE, 1.4, 14))
P.append(text(x1 + 22, top + 32, "收益 ①：事实性", 17, weight=700))
P.append(text(x1 + 22, top + 54, "9 类内部对抗性事实评测（Figure 6）", 12.5, fill=MUTED))
P.append(text(x1 + 22, top + 120, "+19", 64, weight=800, fill=ORANGE))
P.append(text(x1 + 170, top + 96, "个百分点", 18, weight=700, fill=ORANGE))
P.append(text(x1 + 170, top + 120, "GPT-4 相对最新 GPT-3.5", 14, fill=MUTED))
P.append(line(x1 + 22, top + 150, x1 + cw - 22, top + 150, LINE, 1))
P.append(text(x1 + 22, top + 180, "TruthfulQA（mc1，Figure 7）", 15, weight=700))
tq = [("GPT-4 base 相对 GPT-3.5 base", "只略好", BLUE), ("GPT-4 RLHF 相对 GPT-4 base", "明显提升", ORANGE)]
for i, (k, v, c) in enumerate(tq):
    y = top + 200 + i * 52
    P.append(rect(x1 + 22, y, cw - 44, 42, BLUE_LL if c == BLUE else ORANGE_LL, c, 1.3, 8))
    P.append(text(x1 + 38, y + 27, k, 13.5))
    P.append(text(x1 + cw - 38, y + 27, v, 15, weight=800, fill=c, anchor="end"))
P.append(text(x1 + 22, top + 336, ["后训练改变的是“面对诱导性错误时选什么”；", "RLHF 数据未做 TruthfulQA 污染检查。"], 13, lh=1.55, fill=MUTED))

# ---------- card 2: calibration ----------
x2 = x1 + cw + 20
P.append(rect(x2, top, cw, 400, "#FFFFFF", LINE, 1.4, 14))
P.append(text(x2 + 22, top + 32, "代价：校准变差（Figure 8）", 17, weight=700))
P.append(text(x2 + 22, top + 54, "MMLU 子集；横轴 = 模型置信度，纵轴 = 实际正确率", 12.5, fill=MUTED))


def reliability(x, y, s, pts, col, title, ece):
    out = [rect(x, y, s, s, PANEL, LINE, 1, 4), line(x, y + s, x + s, y, FAINT, 1.4, dash="5 4")]
    n = len(pts)
    bw = s / n
    for i, v in enumerate(pts):
        out.append(rect(x + i * bw + 2, y + s * (1 - v), bw - 4, s * v, col, "none", 0, 2, opacity=0.85))
    out.append(text(x + s / 2, y - 12, title, 13.5, weight=700, anchor="middle", fill=col))
    out.append(text(x + s / 2, y + s + 26, f"ECE = {ece}", 16, weight=800, anchor="middle", fill=col))
    return "".join(out)


s = 170
pre = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
post = [0.25, 0.30, 0.38, 0.45, 0.50, 0.58, 0.62, 0.70, 0.78, 0.92]
P.append(reliability(x2 + 30, top + 102, s, pre, BLUE, "预训练 base", "0.007"))
P.append(reliability(x2 + cw - 30 - s, top + 102, s, post, ORANGE, "PPO 后训练", "0.074"))
P.append(text(x2 + 22, top + 336, ["base 几乎贴着对角线；后训练后误差约扩大 10 倍。", "报告给出现象，没有给出因果消融。"], 13, lh=1.55, fill=MUTED))

# ---------- card 3: preference ----------
x3 = x2 + cw + 20
P.append(rect(x3, top, cw, 400, "#FFFFFF", LINE, 1.4, 14))
P.append(text(x3 + 22, top + 32, "收益 ②：用户偏好（§4）", 17, weight=700))
P.append(text(x3 + 22, top + 54, "5,214 个 ChatGPT / API 真实 prompt，盲评两两比较", 12.5, fill=MUTED))
bx, by, bw = x3 + 22, top + 86, cw - 44
P.append(rect(bx, by, bw * 0.702, 48, ORANGE, "none", 0, 6))
P.append(rect(bx + bw * 0.702, by, bw * 0.298, 48, LINE, "none", 0, 6))
P.append(ctext(bx + bw * 0.351, by + 24, "GPT-4 70.2%", 17, fill="#FFFFFF", weight=800))
P.append(ctext(bx + bw * 0.851, by + 24, "GPT-3.5", 14, fill=INK, weight=600))
P.append(text(x3 + 22, top + 176, "这个数字测的是什么", 14.5, weight=700))
P.append(text(x3 + 22, top + 204, ["✓ 指令遵循与回答质量的**相对**偏好",
                                   "✗ 不是准确率：每个模型只采样一个回答",
                                   "✗ 过滤了违规、敏感、个人信息、过短的 prompt",
                                   "✗ 长度、语气、格式都可能影响偏好",
                                   "✗ 绑定 2023 年初的产品流量分布"], 13.5, lh=1.75))
P.append(text(x3 + 22, top + 370, "相对偏好测可用性，替代不了事实性与任务成功率", 13, weight=600, fill=ORANGE))

# ---------- bottom: limitations ----------
ly = top + 400 + 16
P.append(rect(60, ly, W - 120, 860 - ly, ORANGE_LL, ORANGE, 1.5, 14))
P.append(text(84, ly + 34, "§5 Limitations：报告自己列出的问题——能力更强，不等于更可靠", 17, weight=700, fill=ORANGE))
lims = [("幻觉", "生成看似合理但错误的事实"), ("推理失误", "犯与整体能力不相称的简单错误"),
        ("轻信前提", "接受用户给出的明显错误陈述"), ("代码漏洞", "可能在生成代码中引入安全漏洞"),
        ("知识截止", "多数预训练数据截至 2021 年 9 月"), ("不会从经验学习", "不从对话中持续更新"),
        ("过度自信", "可能自信地错，不复核高风险答案"), ("偏见", "输出中仍有多种社会偏见")]
gw = (W - 120 - 44 - 3 * 16) / 4
for i, (k, v) in enumerate(lims):
    col, row = i % 4, i // 4
    x = 84 + col * (gw + 16)
    y = ly + 58 + row * 92
    P.append(rect(x, y, gw, 78, "#FFFFFF", ORANGE, 1.2, 10))
    P.append(text(x + 18, y + 32, k, 16, weight=700, fill=ORANGE))
    P.append(text(x + 18, y + 58, v, 13.5))
P.append(text(84, 846, "高风险场景：人工复核、检索 / 工具核验、在留出集上重新校准，并分别测能力、事实性、拒答正确率与校准——不能压成一个总分。", 13.5, weight=600))

P.append(footer(6))
render("06-posttraining-tradeoffs", "".join(P))
