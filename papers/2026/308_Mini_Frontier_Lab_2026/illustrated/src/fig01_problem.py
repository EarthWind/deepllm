"""01 · 问题：RSI 的说法 + 已有基准离前沿实验室太远（§1、图 2、表 1、表 5）"""
from lib import *

P = []
P.append(header("问题：要测 RSI，已有的基准离真实的 LLM 研发太远",
                "§1、§2.1、§5。前沿实验室在多卡节点上训练几十亿参数的模型；已有基准大多只给 0–1 张卡、不碰大模型。灰 = 已有基准；橙 = Mini-Frontier-Lab",
                1, "动机 · §1"))

ty = 172
# ---------- left: RSI framing ----------
lw = 720
P.append(card(60, ty, lw, 330, "RSI：递归自我改进", "Recursive self-improvement；摘要第一句"))
P.append(rect(84, ty + 76, lw - 48, 78, ORANGE_LL, ORANGE, 1.2, 10))
P.append(text(104, ty + 108, ["“AI systems are becoming increasingly capable of building their successors,",
                              "turning recursive self-improvement (RSI) from an idea into a measurable capability.”"],
              14.5, fill=INK, italic=True, lh=1.5))
items = ["论文关注的是 LLM 研发：端到端地训练和部署 LLM，像前沿实验室那样做（§1）。",
         "要测的不是“改一个 bug”，而是：给一个起点和算力预算，Agent 能把一个 held-out 指标推多远。",
         "可靠性框架（OpenAI、Anthropic、Google DeepMind）都把“能自动化 AI 研究”列为需要更强防护的能力（附录 D）；在沙箱里先测，风险还看得见。"]
s, _ = bullets(84, ty + 186, items, lw - 40, size=14.5, lh=1.5, gap=8)
P.append(s)

# ---------- right: Table 1 ----------
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(card(rx, ty, rw, 330, "软件任务 vs Mini-Frontier-Lab 任务（表 1）"))
rows = [("", "软件任务", "MFL 任务"),
        ("起点", "代码库 + issue", "checkpoint、训练栈、数据"),
        ("目标", "让测试通过", "提高一个 held-out 指标"),
        ("算力", "只有 CPU", "8×H100/H200，3–14 h"),
        ("评分", "通过 / 不通过", "连续：基线 → Frontier"),
        ("参照", "golden patch", "golden recipe：一项纪录"),
        ("门槛", "固定", "专家设定，可以上调"),
        ("要做的决定", "bug 在哪里", "试什么、何时收手交付")]
c0, c1, c2 = rx + 20, rx + 150, rx + 150 + (rw - 170) * 0.42
for k, (a, b, c) in enumerate(rows):
    y = ty + 52 + k * 34
    if k == 0:
        P.append(text(c1, y + 22, b, 14, weight=800, fill=MUTED))
        P.append(text(c2, y + 22, c, 14, weight=800, fill=ORANGE))
        continue
    P.append(rect(rx + 16, y, rw - 32, 30, PANEL if k % 2 else "#FFFFFF", "none", 0, 6))
    P.append(text(c0 + 4, y + 21, a, 14, weight=700))
    P.append(text(c1, y + 21, b, 14, fill=MUTED))
    P.append(text(c2, y + 21, c, 14, weight=600))

# ---------- bottom: Table 5 excerpt ----------
by = ty + 350
bh = H - 60 - by
P.append(rect(60, by, W - 120, bh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(84, by + 32, "已有 AI 研究 / RSI 基准给 Agent 多少算力（表 5 节选，按各基准 2026 年 11–12 月的公开版本）", 16.5, weight=800))
bench = [("RE-Bench", "7", "最多 8 H100", "8 h"),
         ("PostTrainBench", "24", "1 H100", "10 h"),
         ("PreTrainBench", "1", "16 H100", "24 h"),
         ("Singularity-Bench", "6", "1–16 GB300", "4–12 h"),
         ("FantasticML", "48", "0–6 H100/H200", "6–30 h"),
         ("FrontierRSI", "27", "1–2 H100; 1 A100", "0.75–8 h"),
         ("RSI Bench (Scale AI)", "45", "0–2 H100（中位 1）", "1.5–12 h"),
         ("Mini-Frontier-Lab", "29", "8 H100 或 8 H200", "3–14 h")]
hx = [84, 300, 380, 560]
hy = by + 64
for j, hd in enumerate(["基准", "任务数", "每任务 GPU", "时限"]):
    P.append(text(hx[j], hy, hd, 13.5, weight=700, fill=MUTED))
for k, (a, b, c, d) in enumerate(bench):
    y = hy + 10 + k * 26
    me = k == len(bench) - 1
    if me:
        P.append(rect(76, y, 600, 24, ORANGE_LL, ORANGE, 1, 5))
    col = ORANGE if me else INK
    wt = 800 if me else 500
    for j, v in enumerate((a, b, c, d)):
        P.append(text(hx[j], y + 17, v, 13.5, fill=col, weight=wt))

# stats on right of bottom card
sx = 720
stats = [("17", "个近期基准、687 个任务", MUTED),
         ("多数", "任务只给 Agent 1 张卡或不给卡", MUTED),
         ("8", "个任务要求处理 9B 以上的模型", ORANGE)]
for k, (big, lab, col) in enumerate(stats):
    x = sx + k * 270
    P.append(rect(x, by + 56, 250, 118, PANEL, LINE, 1, 10))
    P.append(text(x + 18, by + 102, big, 30, weight=800, fill=col))
    P.append(text(x + 18, by + 132, wrap(lab, 214, 14), 14, weight=600, lh=1.4))
P.append(text(sx, by + 206, wrap("论文的判断：这些基准要么大规模 LLM 研发的任务很少，要么只覆盖一个研究阶段的一小块（§1、§5）。Mini-Frontier-Lab 的取舍：一台完整的 8 卡节点、9–36B 的 checkpoint、真实训练栈，再用环境链把单个任务连成完整流程。", W - 120 - (sx - 60) - 30, 14), 14, lh=1.5))

P.append(footer(1))
render("01-problem", "".join(P))
