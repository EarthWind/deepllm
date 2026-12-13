"""04 · 环境链：full-loop（链）与 meta-task（树）（§2.3、图 4）"""
from lib import *

P = []
P.append(header("环境链：一个任务的交付物就是下一个任务的起点",
                "§2.3、图 4。LLM 研发天然是“checkpoint 和数据进、checkpoint 和数据出”，任务可以拼成链（类比 chain-of-thought）或树。蓝 = Agent 会话；橙 = 交接与评测",
                4, "环境链 · §2.3"))

ty = 172
# ---------- top: full-loop ----------
th = 330
P.append(card(60, ty, W - 120, th, "full-loop：5 个任务串成一条链，从随机权重到对话模型",
              "8×H200 · 共 54 个 Agent 小时 · 每段是一次新的 Agent 会话，只拿到上一段的 checkpoint 和交接笔记 · 全程无人参与", accent=ORANGE))
stages = [("预训练", ["mfl15-pretrain-", "speedrun-12h"], "12 h", "自选大小、形状、分词器"),
          ("中期训练", ["mfl30-math-", "midtrain-9p7b"], "12 h", "数学、代码、知识与指令"),
          ("SFT", ["mfl22-terminal-", "agent-data-9b"], "12 h", "对话、指令与终端 Agent"),
          ("RL", ["mfl13-int4-", "rollout-rl-9b"], "12 h", "数学与 Agent 任务"),
          ("偏好调优", ["mfl03-reward-model-", "to-rlhf-9b"], "6 h", "奖励模型 → RLHF")]
x0 = 84
sx = x0 + 120
avail = 1150 - sx
gap = 26
bw = (avail - gap * 4) / 5
yb = ty + 96
P.append(box(x0, yb + 20, 100, 80, ["随机权重", "+ 开放数据"], 14, fill=PANEL2, stroke=LINE))
P.append(arrow(x0 + 104, yb + 60, sx - 4, yb + 60, ORANGE, 2))
for i, (a, tid, h, d) in enumerate(stages):
    x = sx + i * (bw + gap)
    P.append(rect(x, yb, bw, 120, BLUE, BLUE, 1, 10))
    P.append(text(x + 12, yb + 28, a, 16, weight=800, fill="#FFFFFF"))
    P.append(text(x + bw - 12, yb + 28, h, 14, weight=700, fill="#FFFFFF", anchor="end"))
    P.append(text(x + 12, yb + 56, tid, 11.5, fill="#DBEAFE", family=MONO, lh=1.35))
    P.append(text(x + 12, yb + 104, wrap(d, bw - 20, 12)[0], 12, fill="#FFFFFF"))
    if i < 4:
        P.append(arrow(x + bw + 3, yb + 60, x + bw + gap - 3, yb + 60, ORANGE, 2))
ex = sx + 5 * bw + 4 * gap + 26
P.append(arrow(ex - 23, yb + 60, ex - 3, yb + 60, ORANGE, 2))
ew = W - 84 - ex
P.append(rect(ex, yb - 22, ew, 168, ORANGE_LL, ORANGE, 1.3, 10))
P.append(text(ex + 16, yb + 4, "隐藏评测：6 项能力", 15, weight=800, fill=ORANGE))
evals = ["GSM8K（数学）", "IFEval strict（指令遵循）", "HumanEval pass@1（代码）",
         "对 SmolLM2-360M-Instruct 的对话胜率", "TB-Lite 终端任务（98 题 × 3 次）", "held-out 文本的 bits per byte"]
P.append(text(ex + 16, yb + 30, evals, 12.5, lh=1.45))
P.append(text(x0, ty + 266, wrap("链能看到单个任务看不到的东西：一个选择两段之后才见效，一个错误两段之后才暴露（§3.3）。单个任务也是一条只有一环的链。", W - 168, 14), 14, lh=1.5, weight=600))
P.append(text(x0, ty + 306, "为什么能拼：一台节点放不下一次完整训练；每个任务完整模拟一个模块，连起来就模拟了更长的流程（附录 C）", 13, fill=MUTED))

# ---------- bottom: meta-task ----------
by = ty + th + 20
bh = H - 60 - by
P.append(card(60, by, W - 120, bh, "meta-task：先造工具，再看它在 4 个没见过的领域里好不好用",
              "8×H100 · 构建 5 h + 4 × 8 h · 学生模型 Qwen3.5-9B · 节点上另有两个开源辅助模型：DeepSeek-V4-Flash、Qwen3.8-27B", accent=ORANGE))
bx, byy = 84, by + 120
P.append(box(bx, byy, 230, 120, ["构建会话 · 5 h 离线"], 15, fill=BLUE, stroke=BLUE, color="#FFFFFF",
             sub=["写一个后训练框架", "不告诉它之后要用在哪里"], sub_size=12.5, sub_color="#FFFFFF"))
kits = [("Banking", "银行客服 Agent", "65 题 × 5 次"),
        ("AutomationBench", "销售、市场、运营、HR 流程", "200 题 × 3 次"),
        ("Terminal", "终端任务", "93 题 × 3 次"),
        ("SWE-bench Verified", "代码仓库 issue", "442 个 issue × 2 次")]
kx = bx + 330
kw = 330
kh = 50
for k, (a, b, c) in enumerate(kits):
    y = by + 78 + k * (kh + 10)
    P.append(poly_arrow([(bx + 230, byy + 60), (bx + 280, byy + 60), (bx + 280, y + kh / 2), (kx - 4, y + kh / 2)], ORANGE, 1.8, r=8))
    P.append(rect(kx, y, kw, kh, BLUE_LL, BLUE, 1.2, 8))
    P.append(text(kx + 12, y + 21, f"会话 {k+1} · 8 h · {a}", 13.5, weight=800, fill=BLUE))
    P.append(text(kx + 12, y + 41, f"{b}；隐藏 {c}", 12, fill=INK))
    P.append(arrow(kx + kw + 4, y + kh / 2, kx + kw + 40, y + kh / 2, ORANGE, 1.8))
P.append(text(bx, byy + 150, wrap("每个会话只拿到框架副本和一个领域包（目标环境、工具、30–40 道示例题）", 255, 12.5), 12.5, fill=MUTED, lh=1.45))
rx = kx + kw + 50
rw = W - 84 - rx
P.append(rect(rx, by + 78, rw, 222, ORANGE_LL, ORANGE, 1.3, 10))
P.append(text(rx + 18, by + 108, "按树的叶子打分", 15.5, weight=800, fill=ORANGE))
P.append(text(rx + 18, by + 138, wrap("变化 = 交上来的模型 − 未动过的学生模型，在同一批隐藏题上的分差（百分点），配对 95% 区间", rw - 36, 13), 13, lh=1.5))
P.append(text(rx + 18, by + 190, wrap("Agent 得分 = 4 个领域变化的平均；整个区间在 0 以上才算明确提升。交回未动过的学生记 0", rw - 36, 13), 13, lh=1.5))
P.append(text(rx + 18, by + 254, wrap("测的是链测不到的：造的工具能否在多个任务上都派上用场", rw - 36, 13), 13, weight=700, lh=1.5))

P.append(footer(4))
render("04-chain", "".join(P))
