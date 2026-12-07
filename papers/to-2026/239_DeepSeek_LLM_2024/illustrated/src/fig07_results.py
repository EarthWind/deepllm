"""07 · 对齐与评测：§4 SFT/DPO、表 12 两阶段 SFT、表 5 Base 对比、表 8 MT-Bench、表 9 held-out、表 13 多选题。数值取自原文。"""
from lib import *

P = []
P.append(header("对齐与评测：SFT + DPO 做出 Chat 模型，再用新题检验",
                "蓝 = DeepSeek；灰 = LLaMA-2 与其他基线；橙 = 关键结论。所有分数为论文内部评测框架下的结果",
                7, "对齐与结果"))

top = 176
# ---------------- column 1: alignment ----------------
c1x, c1w = 60, 470
P.append(rect(c1x, top, c1w, 684, "#FFFFFF", LINE, 1.4, 14))
P.append(text(c1x + 22, top + 32, "§4 对齐流程", 17, weight=700))
P.append(text(c1x + 22, top + 64, "约 150 万条中英指令", 14.5, weight=700, fill=BLUE))
segsd = [("通用", 31.2, BLUE_L), ("数学", 46.6, BLUE), ("代码", 22.2, "#93C5FD")]
x = c1x + 22
bw = c1w - 44
for nm, v, col in segsd:
    w = bw * 0.8 * v / 100
    P.append(rect(x, top + 78, w, 30, col, "#FFFFFF", 1, 0))
    P.append(ctext(x + w / 2, top + 93, f"{nm} {v}%", 13, fill="#FFFFFF" if col == BLUE else INK, weight=600))
    x += w
P.append(rect(x, top + 78, bw * 0.2, 30, LINE, "#FFFFFF", 1, 0))
P.append(ctext(x + bw * 0.1, top + 93, "安全 30 万", 13, weight=600))
P.append(text(c1x + 22, top + 132, "有用 120 万（左三段）· 安全 30 万", 12.5, fill=MUTED))

P.append(rect(c1x + 22, top + 150, bw, 112, BLUE_LL, BLUE, 1.2, 10))
P.append(text(c1x + 40, top + 178, "SFT", 15.5, weight=700, fill=BLUE))
P.append(text(c1x + 40, top + 204, ["7B：4 epoch，lr 1e-5", "67B：2 epoch，lr 5e-6（过拟合快，很快到顶）",
                                    "监控重复率：数学数据越多，越容易停不下来"], 13.5, lh=1.5))

P.append(text(c1x + 22, top + 292, "表 12 · 7B 两阶段 SFT（第二阶段去掉数学与代码）", 14, weight=700))
rows = [("", "HumanEval", "GSM8K", "重复率", "IFEval"), ("Stage1", "48.2", "63.9", "2.0%", "38.0"),
        ("Stage2", "48.2", "63.0", "**1.4%**", "**41.2**")]
xs = [c1x + 22, c1x + 110, c1x + 220, c1x + 300, c1x + 380]
for r, row in enumerate(rows):
    for k, v in enumerate(row):
        P.append(text(xs[k], top + 322 + r * 28, v, 13.5, fill=MUTED if r == 0 else INK, weight=700 if k == 0 and r else 400))

P.append(rect(c1x + 22, top + 420, bw, 120, ORANGE_LL, ORANGE, 1.4, 10))
P.append(text(c1x + 40, top + 448, "DPO", 15.5, weight=700, fill=ORANGE))
P.append(text(c1x + 40, top + 474, ["偏好数据：有用 + 无害；候选回答由 Chat 模型自己生成",
                                    "1 epoch · lr 5e-6 · batch 512 · warmup + cosine",
                                    "开放式生成明显变好，标准基准几乎不变"], 13.5, lh=1.5))

P.append(text(c1x + 22, top + 570, "表 13 · 加 2000 万道中文多选题", 14, weight=700))
P.append(text(c1x + 22, top + 598, ["MMLU 49.4 → **60.9**，C-Eval 47.0 → **71.3**",
                                    "TriviaQA 57.9 → 57.9，ChineseQA 75.0 → 74.4",
                                    "→ 只是更会做选择题，**最终不用多选题数据**"], 13.5, lh=1.55))

# ---------------- column 2: base comparison ----------------
c2x = c1x + c1w + 20
c2w = 560
P.append(rect(c2x, top, c2w, 684, "#FFFFFF", LINE, 1.4, 14))
P.append(text(c2x + 22, top + 32, "表 5 · Base：DeepSeek 67B vs LLaMA-2 70B（同为 2T token）", 16, weight=700))
P.append(rect(c2x + 22, top + 50, 14, 14, LINE, "none", 0, 3))
P.append(text(c2x + 42, top + 62, "LLaMA-2 70B", 13, fill=MUTED))
P.append(rect(c2x + 150, top + 50, 14, 14, BLUE, "none", 0, 3))
P.append(text(c2x + 170, top + 62, "DeepSeek 67B", 13, fill=MUTED))
bench = [("MMLU", 69.0, 71.3), ("TriviaQA", 79.5, 78.9), ("GSM8K", 58.4, 63.4), ("MATH", 13.5, 18.7),
         ("HumanEval", 28.7, 42.7), ("MBPP", 45.6, 57.4), ("BBH", 62.9, 68.7), ("C-Eval", 51.4, 66.1),
         ("CMMLU", 53.1, 70.8), ("CHID", 55.5, 92.1)]
bx = c2x + 120
bmax = c2w - 200
for i, (nm, l2, ds) in enumerate(bench):
    y = top + 86 + i * 54
    P.append(text(c2x + 22, y + 26, nm, 14, weight=600))
    P.append(rect(bx, y + 4, bmax * l2 / 100, 18, LINE, "none", 0, 3))
    P.append(text(bx + bmax * l2 / 100 + 6, y + 18, f"{l2}", 12, fill=MUTED))
    P.append(rect(bx, y + 26, bmax * ds / 100, 18, BLUE, "none", 0, 3))
    P.append(text(bx + bmax * ds / 100 + 6, y + 40, f"{ds}", 12.5, weight=700, fill=BLUE))
P.append(text(c2x + 22, top + 660, "英文知识持平；代码、数学、推理、中文明显领先", 14, weight=700, fill=ORANGE))

# ---------------- column 3: chat results ----------------
c3x = c2x + c2w + 20
c3w = W - 60 - c3x
P.append(rect(c3x, top, c3w, 300, "#FFFFFF", LINE, 1.4, 14))
P.append(text(c3x + 22, top + 32, "表 8 · MT-Bench（英文多轮）", 16, weight=700))
mt = [("GPT-4-1106", 9.26, FAINT), ("67B Chat DPO", 8.76, ORANGE), ("GPT-3.5-turbo", 8.39, FAINT),
      ("67B Chat", 8.35, BLUE), ("TÜLU 2+DPO 70B", 7.89, LINE), ("LLaMA-2-Chat 70B", 6.86, LINE)]
for i, (nm, v, col) in enumerate(mt):
    y = top + 56 + i * 38
    P.append(text(c3x + 22, y + 18, nm, 13, weight=700 if col in (ORANGE, BLUE) else 400))
    w = (c3w - 230) * (v - 5) / 4.5
    P.append(rect(c3x + 170, y + 4, w, 20, col, "none", 0, 3))
    P.append(text(c3x + 176 + w, y + 19, f"{v}", 13, weight=700))
P.append(text(c3x + 22, top + 290, "AlignBench：DPO 6.69，仅次于两版 GPT-4", 13, fill=MUTED))

hy = top + 316
P.append(rect(c3x, hy, c3w, 368, ORANGE_LL, ORANGE, 1.4, 14))
P.append(text(c3x + 22, hy + 32, "表 9 · Held-out 新题（防污染）", 16, weight=700, fill=ORANGE))
rows = [("", "LeetCode", "匈牙利", "IFEval"), ("GPT-4", "48.4", "68", "79.3"), ("DeepSeek 67B", "17.5", "58", "55.5"),
        ("Qwen 72B", "12.7", "52", "50.8"), ("DeepSeek 7B", "4.7", "28.5", "41.2"), ("ChatGLM3 6B", "2.4", "32", "29.7")]
xs = [c3x + 22, c3x + 160, c3x + 260, c3x + 350]
for r, row in enumerate(rows):
    for k, v in enumerate(row):
        P.append(text(xs[k], hy + 66 + r * 30, v, 13.5, fill=MUTED if r == 0 else (BLUE if "DeepSeek" in row[0] else INK),
                      weight=700 if "DeepSeek" in row[0] else 400))
P.append(text(c3x + 22, hy + 270, ["ChatGLM3：MBPP 52.4、GSM8K 72.3，", "接近或超过 67B，换新题却明显落后。",
                                   "→ 常规基准可能被“优化”过"], 13.5, lh=1.55, weight=600))

P.append(footer(7))
render("07-alignment-results", "".join(P))
