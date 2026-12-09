"""05 · Thinking in Tool-Use（§3.2.1–3.2.2，图 4，附录表 6–8）：思考保留的上下文规则 + 冷启动 prompt"""
from lib import *

P = []
P.append(header("工具调用中的思考：思考跨工具调用保留，只在新用户消息到来时丢弃",
                "橙 = 思考内容与后训练做法；浅橙 = 工具调用 / 结果 / 回答；灰 = 系统与用户消息、对照做法。左图按论文图 4 重画",
                5, "核心机制 B · §3.2"))

# ================= left: context timeline =================
lx, ly, lw, lh = 60, 178, 940, 660
P.append(rect(lx, ly, lw, lh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 22, ly + 34, "① 思考保留机制（图 4）：每一步送进模型的上下文", 17, weight=700))

KIND = {"T": ("Tools", PANEL2, LINE, MUTED), "U": ("User message", PANEL2, "#94A3B8", INK),
        "H": ("Thinking", ORANGE, ORANGE, "#FFFFFF"), "C": ("Tool call", ORANGE_LL, ORANGE_L, INK),
        "R": ("Tool result", ORANGE_LL, ORANGE_L, INK), "A": ("Answer", "#FFFFFF", ORANGE, ORANGE),
        "D": ("…", "#FFFFFF", LINE, MUTED)}
turns = [
    ("Turn 1.1", [("T", ""), ("U", " 1")], [("H", " 1.1"), ("C", " 1.1")]),
    ("Turn 1.2", [("T", ""), ("U", " 1"), ("H", " 1.1"), ("C", " 1.1"), ("R", " 1.1")], [("H", " 1.2"), ("C", " 1.2")]),
    ("Turn 1.3", [("T", ""), ("U", " 1"), ("H", " 1.1"), ("C", " 1.1"), ("R", " 1.1"), ("H", " 1.2"), ("C", " 1.2"), ("R", " 1.2")],
     [("H", " 1.3"), ("A", " 1")]),
    ("Turn 2.1", [("T", ""), ("U", " 1"), ("C", " 1.1"), ("R", " 1.1"), ("C", " 1.2"), ("R", " 1.2"), ("A", " 1"), ("U", " 2")],
     [("H", " 2.1"), ("D", "")]),
]
xs = [lx + 30, lx + 240, lx + 450, lx + 710]
iw, ih, st = 180, 26, 31
top = ly + 100
out_y = top + 8 * st + 44
P.append(rect(lx + 18, ly + 62, xs[2] + iw + 12 - (lx + 18), out_y + 2 * st + 10 - (ly + 62), "none", ORANGE, 1.6, 12, dash="5 5"))
P.append(text(lx + 34, ly + 82, "同一条用户消息内（Turn 1.x）：思考一直保留", 13.5, weight=700, fill=ORANGE))
for k, (name, inp, outp) in enumerate(turns):
    x = xs[k]
    P.append(text(x + iw / 2, top + 6, name, 14, weight=800, anchor="middle"))
    for j, (kd, suf) in enumerate(inp):
        lab, fl, stc, col = KIND[kd]
        y = top + 16 + j * st
        P.append(rect(x, y, iw, ih, fl, stc, 1.3, 6))
        P.append(ctext(x + iw / 2, y + ih / 2, lab + suf, 12.5, fill=col, weight=600))
    P.append(text(x, out_y - 8, "输出", 12.5, fill=MUTED, weight=700))
    for j, (kd, suf) in enumerate(outp):
        lab, fl, stc, col = KIND[kd]
        y = out_y + j * st
        P.append(rect(x, y, iw, ih, fl, stc, 1.3, 6, dash="4 3" if kd == "D" else None))
        P.append(ctext(x + iw / 2, y + ih / 2, lab + suf, 12.5, fill=col, weight=600))
    if k < 2:
        P.append(arrow(x + iw + 4, top + 60, xs[k + 1] - 6, top + 60, MUTED, 1.4))
P.append(arrow(xs[2] + iw + 4, top + 60, xs[3] - 6, top + 60, INK, 1.8))
P.append(text((xs[2] + iw + xs[3]) / 2, top + 30, ["新用户", "消息"], 12.5, weight=700, anchor="middle", lh=1.3))

# legend + note under the 2.1 column
P.append(text(xs[3], out_y + 2 * st + 22, ["Turn 2.1：历史 Thinking 被丢弃，", "Tool call / result 仍保留"], 12.5, fill=INK, lh=1.45))

# R1 contrast
ry = ly + 530
P.append(rect(lx + 18, ry, lw - 36, 108, PANEL, LINE, 1.2, 10))
P.append(text(lx + 38, ry + 30, "对照：照搬 DeepSeek-R1 的做法", 14.5, weight=700, fill=MUTED))
P.append(text(lx + 38, ry + 58, ["第二轮消息一到就丢弃思考 → 每次新的工具调用都得把整个问题重新推理一遍，token 效率很差。",
                                 "V3.2 改为只在“新的用户消息”到来时才丢思考；工具输出等工具类消息追加时，思考一直保留。"], 13.5, lh=1.6))

# ================= right =================
rx, rw = 1020, 520
# A: rules
P.append(rect(rx, 178, rw, 176, ORANGE_LL, ORANGE, 1.4, 12))
P.append(text(rx + 22, 210, "② 两条规则（§3.2.1）", 16.5, weight=700, fill=ORANGE))
P.append(text(rx + 22, 244, ["· 只有新的 user message 进入对话，才丢弃历史思考；",
                             "　 只追加工具输出等工具消息时，思考全程保留。",
                             "· 思考被移除时，工具调用及其结果仍留在上下文里。"], 14, lh=1.65))
P.append(text(rx + 22, 338, "目的：避免每次工具调用都重新推理", 12.5, fill=MUTED))

# B: caveat
P.append(rect(rx, 368, rw, 150, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 22, 400, "③ 注意：用 user 消息模拟工具的框架", 16.5, weight=700))
P.append(text(rx + 22, 430, ["Roo Code、Terminus 等把工具交互写成 user 消息，",
                             "按上述规则思考会被反复丢掉 → 论文建议用 non-thinking 模式。",
                             "例：Terminal Bench 2.0 的 46.4 用 Claude Code 框架（thinking）；",
                             "Terminus 框架 + non-thinking 为 39.3（§4.1）。"], 13, lh=1.6))

# C: cold start
cy = 532
P.append(rect(rx, cy, rw, 306, PANEL, LINE, 1.2, 12))
P.append(text(rx + 22, cy + 32, "④ 冷启动：用 system prompt 把两类数据拼起来（§3.2.2）", 16.5, weight=700))
rows = [("表 6 · 推理数据", "先推理再作答，推理写在 <think></think> 里", "#FFFFFF", LINE, INK),
        ("表 7 · 非推理 Agent 数据", "给工具描述与调用格式，多轮工具调用后作答", "#FFFFFF", LINE, INK),
        ("表 8 · 思考中调用工具", "在 <think> 里可多次调用 Python，最多 20 次执行", ORANGE_LL, ORANGE, ORANGE)]
for j, (a, b, fl, stc, col) in enumerate(rows):
    y = cy + 50 + j * 62
    P.append(rect(rx + 22, y, rw - 44, 52, fl, stc, 1.3, 8))
    P.append(text(rx + 38, y + 22, a, 13.5, weight=800, fill=col))
    P.append(text(rx + 38, y + 42, b, 12.5, fill=INK))
P.append(text(rx + 22, cy + 254, ["表 8 还要求：尽早调用工具、能用代码就别用语言推理、最终解答里不再调用工具。",
                                  "轨迹不一定稳，但偶尔能产出想要的样子，作为后续 RL 的起点。"], 12.5, lh=1.55))

P.append(footer(5))
render("05-thinking-in-tool-use", "".join(P))
