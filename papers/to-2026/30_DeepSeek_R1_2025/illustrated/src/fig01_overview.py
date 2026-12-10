"""01 · 方法总览：V3-Base → R1-Zero；V3-Base → 冷启动 → 推理 RL → 拒绝采样 SFT → 全场景 RL → R1；800k → 蒸馏"""
from lib import *

P = []
P.append(header("方法总览：同一个 V3-Base，三条路线",
                "橙 = RL 阶段；蓝 = SFT / 数据；灰 = 起点与基座。实线是训练，虚线是“用这个模型生成数据”",
                1, "全流程 · §2"))

# ---------------- base column ----------------
bx, bw = 60, 190
P.append(rect(bx, 250, bw, 420, PANEL2, LINE, 1.2, 12))
P.append(text(bx + 20, 290, "起点", 15, weight=700, fill=MUTED))
P.append(text(bx + 20, 330, "DeepSeek-V3-Base", 18, weight=800))
P.append(text(bx + 20, 366, ["MoE，671B 总参数", "37B 激活参数（表 4）", "", "只做过预训练，", "没有任何 SFT"], 14.5, lh=1.55))

# ---------------- row 1: R1-Zero ----------------
y1 = 180
P.append(text(300, y1 - 6, "路线 ①  R1-Zero：纯 RL（§2.2）", 17, weight=800, fill=ORANGE))
P.append(rect(300, y1 + 10, 760, 112, ORANGE_LL, ORANGE, 1.6, 12))
P.append(text(320, y1 + 44, "大规模 RL（数千步）", 18, weight=800, fill=ORANGE))
P.append(text(320, y1 + 74, "GRPO · 准确性奖励 + 格式奖励 · 模板只规定 <think> / <answer> 结构", 14.5))
P.append(text(320, y1 + 100, "不用神经奖励模型，不用任何监督数据", 14.5, fill=MUTED))
P.append(rect(1090, y1 + 10, 450, 112, "#FFFFFF", ORANGE, 2, 12))
P.append(text(1110, y1 + 46, "DeepSeek-R1-Zero", 20, weight=800, fill=ORANGE))
P.append(text(1110, y1 + 76, "AIME 2024：15.6% → 71.0%", 14.5))
P.append(text(1110, y1 + 102, "缺点：可读性差、语言混杂", 14.5, fill=MUTED))
P.append(poly_arrow([(bx + bw, 300), (275, 300), (275, y1 + 66), (300, y1 + 66)], ORANGE, 2))
P.append(arrow(1060, y1 + 66, 1088, y1 + 66, ORANGE, 2))

# ---------------- row 2: R1 four stages ----------------
y2 = 392
P.append(text(300, y2 - 16, "路线 ②  R1（§2.3）", 17, weight=800, fill=ORANGE))
stages = [
    ("阶段 1", "冷启动 SFT", BLUE, BLUE_LL, ["数千条长 CoT", "可读格式：", "推理过程 + summary"]),
    ("阶段 2", "推理导向 RL", ORANGE, ORANGE_LL, ["同 R1-Zero 的 RL", "+ 语言一致性奖励", "训到推理任务收敛"]),
    ("阶段 3", "拒绝采样 + SFT", BLUE, BLUE_LL, ["600k 推理", "+ 200k 非推理 = 800k", "回到 V3-Base 训 2 轮"]),
    ("阶段 4", "全场景 RL", ORANGE, ORANGE_LL, ["推理：规则奖励", "通用：奖励模型", "有用性 + 无害性"]),
]
sw_, sg = 220, 36
for i, (k, name, col, fl, items) in enumerate(stages):
    x = 300 + i * (sw_ + sg)
    P.append(rect(x, y2, sw_, 170, fl, col, 1.6, 12))
    P.append(text(x + 16, y2 + 30, k, 13.5, weight=700, fill=col))
    P.append(text(x + 16, y2 + 60, name, 18, weight=800, fill=col))
    P.append(text(x + 16, y2 + 94, items, 14, lh=1.6))
    if i < 3:
        P.append(arrow(x + sw_ + 2, y2 + 85, x + sw_ + sg - 2, y2 + 85, INK, 1.8))
P.append(rect(1318, y2, 222, 170, "#FFFFFF", ORANGE, 2, 12))
P.append(text(1334, y2 + 36, "DeepSeek-R1", 20, weight=800, fill=ORANGE))
P.append(text(1334, y2 + 68, ["AIME 2024 79.8%", "（o1-1217：79.2%）", "MATH-500 97.3%", "Codeforces 2029 分"], 13.5, lh=1.55))
P.append(poly_arrow([(bx + bw, y2 + 85), (300, y2 + 85)], BLUE, 2))
last_x = 300 + 3 * (sw_ + sg) + sw_
P.append(arrow(last_x + 2, y2 + 85, 1316, y2 + 85, ORANGE, 2))
# dashed: stage2 checkpoint generates the data of stage 3
s2x = 300 + 1 * (sw_ + sg) + sw_ / 2
s3x = 300 + 2 * (sw_ + sg) + sw_ / 2
P.append(path(f"M{s2x},{y2 + 170} C{s2x},{y2 + 210} {s3x},{y2 + 210} {s3x},{y2 + 174}", BLUE, 1.6, arrow=True, dash="6 5"))
P.append(ctext((s2x + s3x) / 2, y2 + 214, "用阶段 2 的 checkpoint 拒绝采样出推理数据", 13, fill=BLUE, weight=600))
# dashed: R1-Zero outputs feed cold start
P.append(path(f"M1200,{y1 + 122} C1200,{y1 + 160} 500,{y1 + 150} 500,{y2 - 4}", MUTED, 1.4, arrow=True, dash="5 5"))
P.append(text(960, y1 + 190, "冷启动数据的来源之一：整理成可读格式的 R1-Zero 输出 + 人工后处理", 13, fill=MUTED))

# ---------------- row 3: distillation ----------------
y3 = 700
P.append(text(300, y3 - 10, "路线 ③  蒸馏：只做 SFT（§2.4）", 17, weight=800, fill=BLUE))
P.append(rect(300, y3 + 4, 760, 130, BLUE_LL, BLUE, 1.6, 12))
P.append(text(320, y3 + 38, "用 R1 整理出的同一份 800k 样本，直接微调开源模型", 16, weight=700, fill=BLUE))
P.append(text(320, y3 + 68, "Qwen2.5-Math-1.5B / Math-7B / 14B / 32B · Llama-3.1-8B · Llama-3.3-70B-Instruct", 14.5))
P.append(text(320, y3 + 96, "不加 RL 阶段：论文说加 RL 还能明显提升，但这里只为证明蒸馏本身有效", 14, fill=MUTED))
P.append(rect(1090, y3 + 4, 450, 130, "#FFFFFF", BLUE, 2, 12))
P.append(text(1110, y3 + 42, "DeepSeek-R1-Distill × 6", 20, weight=800, fill=BLUE))
P.append(text(1110, y3 + 74, ["Qwen-32B：AIME 72.6%（o1-mini 63.6%）", "Qwen-7B：55.5%，超过 QwQ-32B-Preview"], 14.5, lh=1.6))
P.append(arrow(1060, y3 + 70, 1088, y3 + 70, BLUE, 2))
P.append(path(f"M{s3x},{y2 + 228} L{s3x},{y3 - 34}", BLUE, 1.6, arrow=True, dash="6 5"))
P.append(text(s3x + 10, y3 - 38, "800k", 13, fill=BLUE, weight=700))

P.append(footer(1))
render("01-method-overview", "".join(P))
