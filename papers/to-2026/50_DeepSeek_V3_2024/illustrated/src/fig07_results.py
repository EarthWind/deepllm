"""07 · 结果与成本：Base（表 3）、Chat（表 6、表 7）、成本与稳定性（表 1、§1）、局限（§6）"""
from lib import *

P = []
P.append(header("结果与成本：开源最强的 Base，Chat 接近 GPT-4o / Claude-3.5-Sonnet",
                "黑 = DeepSeek-V3；灰 = 对照模型；每行最高分加粗（差距 ≤ 0.3 论文视为同一水平，这里只按数值标）；橙 = 成本与部署",
                7, "结果 · 表 1 · 表 3 · 表 6 · 表 7 · §6"))

top, bot = 172, 852

def table(x, y, w, title, sub, heads, rows, colx, best_fn, notes):
    out = [rect(x, top, w, bot - top, "#FFFFFF", LINE, 1.2, 12), text(x + 20, top + 32, title, 16, weight=700),
           text(x + 20, top + 56, sub, 12, fill=MUTED)]
    hy = top + 92
    for k, (h1, h2) in enumerate(heads):
        col = INK if k == len(heads) - 1 else MUTED
        out.append(text(colx[k + 1], hy, h1, 12.5, weight=700, fill=col, anchor="end"))
        out.append(text(colx[k + 1], hy + 18, h2, 11.5, fill=col, anchor="end"))
    out.append(line(x + 14, hy + 28, x + w - 14, hy + 28, LINE, 1))
    for j, r in enumerate(rows):
        yy = hy + 56 + j * 41
        if j % 2 == 0:
            out.append(rect(x + 12, yy - 26, w - 24, 40, PANEL, PANEL, 0, 4))
        out.append(text(colx[0], yy, r[0], 14.5))
        vals = r[1:]
        b = best_fn(j, vals)
        for k, v in enumerate(vals):
            last = k == len(vals) - 1
            out.append(text(colx[k + 1], yy, v, 14.5, family=MONO, anchor="end",
                            weight=700 if k in b else 400, fill=INK if last or k in b else MUTED))
    ny = hy + 56 + len(rows) * 41 - 2
    out.append(text(x + 20, ny, notes, 13, fill=MUTED, lh=1.5))
    return "".join(out)

def best_max(j, vals):
    nums = [float(v) for v in vals]
    m = max(nums)
    return {k for k, v in enumerate(nums) if v == m}

# ---------------- left: Base ----------------
lx, lw = 60, 500
base_rows = [("BBH", "78.8", "79.8", "82.9", "87.5"), ("MMLU", "78.4", "85.0", "84.4", "87.1"),
             ("MMLU-Pro", "51.4", "58.3", "52.8", "64.4"), ("DROP (F1)", "80.4", "80.6", "86.0", "89.0"),
             ("HumanEval", "43.3", "53.0", "54.9", "65.2"), ("LiveCodeBench-Base", "11.6", "12.9", "15.5", "19.4"),
             ("GSM8K", "81.6", "88.3", "83.5", "89.3"), ("MATH", "43.4", "54.4", "49.0", "61.6"),
             ("C-Eval", "81.4", "89.2", "72.5", "90.1"), ("CMMLU", "84.0", "89.5", "73.7", "88.8"),
             ("MMMLU-非英语", "64.0", "74.8", "73.8", "79.4")]
P.append(table(lx, top, lw, "① Base 模型（表 3 节选）", "同一内部评测框架；V2-Base 分数与当初报告略有出入",
               [("V2", "21B 激活"), ("Qwen2.5", "72B"), ("LLaMA-3.1", "405B"), ("V3", "37B 激活")],
               base_rows, [lx + 20, lx + 268, lx + 340, lx + 412, lx + 480], best_max,
               ["数学、代码优势最大；CMMLU 不如 Qwen2.5 72B。", "激活参数约为 LLaMA-3.1 405B 的 1/11。"]))

# ---------------- middle: Chat ----------------
mx, mw = 580, 500
chat_rows = [("MMLU", "87.2", "88.3", "88.5"), ("MMLU-Pro", "72.6", "78.0", "75.9"), ("GPQA-Diamond", "49.9", "65.0", "59.1"),
             ("SimpleQA", "38.2", "28.4", "24.9"), ("MATH-500", "74.6", "78.3", "90.2"), ("AIME 2024", "9.3", "16.0", "39.2"),
             ("Codeforces 百分位", "23.6", "20.3", "51.6"), ("LiveCodeBench (CoT)", "33.4", "36.3", "40.5"),
             ("SWE-bench Verified", "38.8", "50.8", "42.0"), ("C-SimpleQA", "59.3", "51.3", "64.8"),
             ("Arena-Hard（表 7）", "80.4", "85.2", "85.5")]
P.append(table(mx, top, mw, "② Chat 模型（表 6 节选 + 表 7）", "所有模型输出上限 8K token；样本少于 1000 的基准多次采样",
               [("GPT-4o", "0513"), ("Claude-3.5", "Sonnet-1022"), ("DeepSeek", "V3")],
               chat_rows, [mx + 20, mx + 300, mx + 398, mx + 480], best_max,
               ["数学、算法编程领先；工程类（SWE-bench）落后 Claude，", "英文事实知识（SimpleQA）落后两者，中文反超。"]))

# ---------------- right: cost / stability / limits ----------------
rx, rw = 1100, W - 60 - 1100
P.append(rect(rx, top, rw, bot - top, ORANGE_LL, ORANGE, 1.4, 12))
P.append(text(rx + 20, top + 32, "③ 成本：2.788M H800 GPU 小时", 16, weight=700, fill=ORANGE))
bx, by, bw = rx + 20, top + 50, rw - 40
parts = [(2664, "预训练 2664K", ORANGE), (119, "扩展 119K", mix(ORANGE, "#FFFFFF", 0.45)), (5, "后训练 5K", INK)]
x = bx
for v, lab, col in parts:
    w = max(bw * v / 2788, 3)
    P.append(f'<rect x="{x:.1f}" y="{by}" width="{w:.1f}" height="28" fill="{col}"/>')
    x += w
P.append(ctext(bx + bw * 2664 / 2788 / 2, by + 14, "预训练 2664K（95.6%）", 13, weight=700, fill="#FFFFFF"))
P.append(text(bx + bw, by + 46, "扩展 119K（4.3%）· 后训练 5K（0.2%）", 12, fill=INK, anchor="end"))
P.append(text(bx, by + 72, ["百分比为自己算；按 $2 / GPU·小时合计 $5.576M。", "**只算正式训练**：不含此前在架构、算法、",
                            "数据上的研究与消融实验，也不含人员与集群本身。"], 13, lh=1.55))

sy = top + 196
P.append(rect(rx + 16, sy, rw - 32, 92, "#FFFFFF", ORANGE, 1.2, 10))
P.append(text(rx + 32, sy + 28, "训练稳定性（§1）", 14.5, weight=800))
P.append(text(rx + 32, sy + 56, ["整个训练过程没有不可恢复的 loss spike，", "也没有做过任何回滚"], 13, lh=1.5))

dy = sy + 108
P.append(rect(rx + 16, dy, rw - 32, 120, "#FFFFFF", LINE, 1.2, 10))
P.append(text(rx + 32, dy + 28, "R1 蒸馏的代价（表 9，基于 V2.5）", 14.5, weight=800))
P.append(text(rx + 32, dy + 56, ["MATH-500：74.6 → 83.2，", "平均长度 769 → 1510 token", "LiveCodeBench：31.1 → 37.4（长度 718 → 783）"], 13, lh=1.5))

ly = dy + 136
P.append(rect(rx + 16, ly, rw - 32, bot - 16 - ly, "#FFFFFF", LINE, 1.2, 10))
P.append(text(rx + 32, ly + 28, "局限（§6，论文自述）", 14.5, weight=800))
P.append(text(rx + 32, ly + 56, ["① 推荐部署单元偏大（prefill 32 卡、", "　decode 320 卡），小团队负担重", "② 端到端生成速度已是 V2 的 2 倍多，", "　但仍有提升空间", "", "论文认为这两点会随更先进的硬件", "自然缓解；后续方向包括更高效的架构、", "更多训练信号、更深的思考能力"], 13, lh=1.55))

P.append(footer(7))
render("07-results-cost", "".join(P))
