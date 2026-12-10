"""07 · 结果与失败尝试（§3.1 表 4、§4.2、§5）：R1 vs o1-1217 等；PRM、MCTS 为什么没成；局限"""
from lib import *

P = []
P.append(header("结果与教训：推理追平 o1-1217，PRM 和 MCTS 没走通",
                "橙 = DeepSeek-R1；灰 = 对照模型。分数取自表 4；失败尝试取自 §4.2，局限取自 §5",
                7, "实验与讨论 · §3 / §4.2 / §5"))

# ---------------- left: table 4 subset ----------------
lx, ly, lw, lh = 60, 180, 900, 448
P.append(rect(lx, ly, lw, lh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 24, ly + 34, "① 表 4 节选", 17, weight=700))
cols = ["基准", "Claude-3.5", "GPT-4o", "V3", "o1-mini", "o1-1217", "R1"]
xs = [lx + 24, lx + 300, lx + 405, lx + 500, lx + 580, lx + 680, lx + 790]
P.append(rect(lx + 14, ly + 52, lw - 28, 32, PANEL2, "none", 0, 6))
for x, c in zip(xs, cols):
    P.append(text(x, ly + 74, c, 13.5, weight=700, fill=ORANGE if c == "R1" else MUTED))
rows = [("AIME 2024 (pass@1)", ["16.0", "9.3", "39.2", "63.6", "79.2", "79.8"]),
        ("MATH-500 (pass@1)", ["78.3", "74.6", "90.2", "90.0", "96.4", "97.3"]),
        ("Codeforces (rating)", ["717", "759", "1134", "1820", "2061", "2029"]),
        ("LiveCodeBench (pass@1)", ["38.9", "32.9", "36.2", "53.8", "63.4", "65.9"]),
        ("GPQA Diamond (pass@1)", ["65.0", "49.9", "59.1", "60.0", "75.7", "71.5"]),
        ("MMLU (pass@1)", ["88.3", "87.2", "88.5", "85.2", "91.8", "90.8"]),
        ("SWE Verified (resolved)", ["50.8", "38.8", "42.0", "41.6", "48.9", "49.2"]),
        ("AlpacaEval 2.0 (LC)", ["52.0", "51.1", "70.0", "57.8", "–", "87.6"]),
        ("ArenaHard (GPT-4-1106)", ["85.2", "80.4", "85.5", "92.0", "–", "92.3"])]
for j, (name, vals) in enumerate(rows):
    y = ly + 116 + j * 34
    if j % 2:
        P.append(rect(lx + 14, y - 22, lw - 28, 34, PANEL, "none", 0, 4))
    P.append(text(xs[0], y, name, 14))
    for k, (x, v) in enumerate(zip(xs[1:], vals)):
        r1 = k == 5
        P.append(text(x, y, v, 14.5, weight=700 if r1 else 400, fill=ORANGE if r1 else INK))
P.append(text(lx + 24, ly + lh - 16, "“–”= 原表未报告。前 5 行偏推理，MMLU 是知识，SWE 是工程，最后 2 行是开放式生成（以 LLM 作评委）", 12.5, fill=MUTED))

# ---------------- right: failed attempts ----------------
rx = lx + lw + 20
rw = W - 60 - rx
P.append(text(rx, ly + 6, "② 没走通的两条路（§4.2）", 17, weight=700))
def fail(y, title, pts, keep):
    out = [rect(rx, y, rw, 196, PANEL2, LINE, 1.2, 12),
           text(rx + 22, y + 34, title, 18, weight=800, fill=INK)]
    out.append(text(rx + 22, y + 68, pts, 14, lh=1.62))
    out.append(text(rx + 22, y + 178, keep, 13.5, fill=MUTED))
    return "".join(out)
P.append(fail(ly + 22, "过程奖励模型 PRM", ["① 一般推理里很难定义“一步”的粒度", "② 很难判断中间某一步对不对：自动标注效果差，", "　 人工标注不能规模化", "③ 一引入神经 PRM 就有 reward hacking，还要重训"],
              "仍有用：给 top-N 回答重排序，或辅助引导搜索"))
P.append(fail(ly + 236, "蒙特卡洛树搜索 MCTS", ["① token 级搜索空间是指数级的；给每个节点设扩展", "　 上限后，容易困在局部最优", "② 价值模型决定搜索质量，但细粒度的价值模型", "　 本身很难训练，没法像 AlphaGo 那样迭代提升"],
              "推理时配合预训练价值模型能提升效果，但自我迭代提升没做成"))

# ---------------- bottom: limitations ----------------
by = ly + lh + 24
P.append(text(60, by, "③ 论文自己承认的局限（§5）", 17, weight=700))
cw = (W - 120 - 3 * 16) / 4
lim = [("通用能力", ["函数调用、多轮对话、角色扮演、", "JSON 输出不如 DeepSeek-V3"]),
       ("语言混杂", ["针对中英文优化；问其他语言时，", "可能用英文推理和回答"]),
       ("对提示敏感", ["few-shot 提示会让效果变差；", "建议 zero-shot 直接描述问题"]),
       ("软件工程", ["评估太慢，大规模 RL 用得少；", "SWE 基准上比 V3 提升不大"])]
for i, (t, ls) in enumerate(lim):
    x = 60 + i * (cw + 16)
    P.append(rect(x, by + 16, cw, 104, PANEL2, LINE, 1.2, 10))
    P.append(text(x + 20, by + 48, t, 16, weight=800))
    P.append(text(x + 20, by + 78, ls, 13.5, lh=1.6))

P.append(footer(7))
render("07-results-and-failures", "".join(P))
