"""04 · 考试成绩（Table 1、Figure 4）与评测协议（附录 A、C）"""
from lib import *

P = []
P.append(header("考试成绩：多数考试进入人类前列，但分数必须连同评测协议一起读",
                "条长 = 考生百分位（区间取下界，与 Figure 4 相同）；橙 = GPT-4，灰 = GPT-3.5；括号内为原始分（Table 1）",
                4, "实验结果 · 考试"))

top = 172
lw = 930
P.append(rect(60, top, lw, 860 - top, "#FFFFFF", LINE, 1.4, 14))
P.append(text(84, top + 32, "精选 14 项考试（共 30 余项，按 GPT-4 百分位从高到低）", 17, weight=700))
P.append(text(84, top + 54, "GPT-4 为 RLHF 后模型，含视觉输入；“<5” 表示低于第 5 百分位，条长按 0 画", 12.5, fill=MUTED))

exams = [
    ("GRE Verbal", 99, "169/170", 63, "154"),
    ("USABO 半决赛 2020", 99, "87/150", 31, "43"),
    ("SAT 阅读与写作", 93, "710/800", 87, "670"),
    ("Uniform Bar Exam", 90, "298/400", 10, "213"),
    ("SAT Math", 89, "700/800", 70, "590"),
    ("LSAT", 88, "163", 40, "149"),
    ("GRE Quantitative", 80, "163/170", 25, "147"),
    ("AP Chemistry", 71, "4", 22, "2"),
    ("GRE Writing", 54, "4/6", 54, "4/6"),
    ("AMC 12", 45, "60/150", 4, "30"),
    ("AP Calculus BC", 43, "4", 0, "1"),
    ("AP English Language", 14, "2", 14, "2"),
    ("AMC 10", 6, "30/150", 10, "36"),
    ("Codeforces Rating", 0, "392", 0, "260"),
]
bx = 300
bw = 470
y0 = top + 78
rowh = 38
for t in range(0, 101, 25):
    xx = bx + bw * t / 100
    P.append(line(xx, y0 - 6, xx, y0 + rowh * len(exams), LINE, 1, dash="3 4"))
    P.append(text(xx, y0 + rowh * len(exams) + 18, f"{t}", 12, fill=MUTED, anchor="middle"))
for i, (nm, g4, s4, g3, s3) in enumerate(exams):
    y = y0 + i * rowh
    P.append(text(bx - 14, y + 24, nm, 14, anchor="end", weight=600))
    P.append(rect(bx, y + 4, max(bw * g4 / 100, 2), 16, ORANGE, "none", 0, 3))
    P.append(rect(bx, y + 22, max(bw * g3 / 100, 2), 12, LINE, "none", 0, 3))
    lab4 = "<5" if g4 == 0 else f"{g4}"
    lab3 = "<5" if g3 == 0 and nm == "Codeforces Rating" else f"{g3}"
    P.append(text(bx + bw + 14, y + 18, f"{lab4}（{s4}）", 13, fill=ORANGE, weight=700))
    P.append(text(bx + bw + 14, y + 35, f"{lab3}（{s3}）", 12, fill=MUTED))
P.append(text(84, 848, "AMC 10 是 GPT-4 低于 GPT-3.5 的少数例外；Leetcode hard 仅 3/45，竞赛编程仍很弱", 13, weight=600))

# ---------------- right ----------------
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(rect(rx, top, rw, 330, ORANGE_LL, ORANGE, 1.5, 14))
P.append(text(rx + 22, top + 32, "评测合同：分数 = f(快照, prompt, 采样, 阅卷, 映射)", 16, weight=700, fill=ORANGE))
items = [("多选题", "few-shot 示例含标准解释；先以 **T = 0.3** 采样解释，再提取选项字母"),
         ("留出卷", "每科一套 nonholdout 调方法，一套 holdout 只跑一次出分"),
         ("自由作答", "简单指令 prompt，**T = 0.6** 只采样一次；作文由第三方评分"),
         ("图像", "多模态模型把图嵌入 prompt；纯文本模型只见 IMAGE: 占位符"),
         ("百分位", "按官方分数分布换算；AP 5 分档很宽，满分也可能只显示约 85th")]
for i, (k, v) in enumerate(items):
    y = top + 62 + i * 52
    P.append(tag(rx + 22, y, k, ORANGE, size=13))
    P.append(text(rx + 112, y + 17, v, 13))
P.append(text(rx + 22, top + 318, "律师考试 UBE 由 CaseText 与 Stanford CodeX 合作完成（附录 A.1）", 12.5, fill=MUTED))

cy = top + 346
P.append(rect(rx, cy, rw, 860 - cy, "#FFFFFF", LINE, 1.4, 14))
P.append(text(rx + 22, cy + 32, "污染检查（附录 C）：50 字符子串匹配", 16, weight=700))
flow = [["去掉空格", "与符号"], ["随机取 3 段", "50 字符子串"], ["任一段出现在", "训练样本中"], ["标记污染", "删题重算"]]
fx = rx + 22
fw = (rw - 44 - 3 * 14) / 4
for i, s in enumerate(flow):
    x = fx + i * (fw + 14)
    P.append(box(x, cy + 52, fw, 56, s, 13.5, BLUE_LL, BLUE, 1.4, 8, color=BLUE, weight=600))
    if i < 3:
        P.append(arrow(x + fw + 1, cy + 80, x + fw + 13, cy + 80, INK, 1.4))
P.append(text(rx + 22, cy + 140, ["结论：删去污染题后重算，多数考试分数变化很小。", "但改写、OCR 变体会**漏报**；常见模板会**误报**；RLHF 数据没有显式检查。",
                                  "检查中发现 BIG-bench 部分混入训练集，因此**不报告** BIG-bench 结果。"], 13, lh=1.6))
P.append(text(rx + 22, cy + 260, ["“no vision” 列：去掉图像后 UBE 不变、LSAT 163→161、",
                                  "AMC 10 反而 30→36——视觉并非每题都帮忙。"], 13, lh=1.6, fill=MUTED))

P.append(footer(4))
render("04-exams-protocol", "".join(P))
