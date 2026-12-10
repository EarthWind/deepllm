"""06 · 大规模 Agent 任务合成（§3.2.3，表 1，§4.3 表 5 / 图 5）：四类任务、通用 Agent 合成流程、搜索与代码 Agent、合成数据是否有用"""
from lib import *

P = []
P.append(header("大规模 Agent 任务合成：环境真实或合成，任务“难解易验”，再拿来做 RL",
                "橙 = 合成流程与 V3.2 的 RL 数据；灰 = 对照模型 / 对照训练；标“≈”的是从论文图 5 读出的数值",
                6, "核心机制 C · §3.2.3 · §4.3"))

# ================= row 1 left: Table 1 =================
tx, ty, tw, th = 60, 178, 460, 342
P.append(rect(tx, ty, tw, th, "#FFFFFF", LINE, 1.2, 12))
P.append(text(tx + 22, ty + 34, "① 四类 RL Agent 任务（表 1）", 17, weight=700))
hdr = [("任务", tx + 22), ("任务数", tx + 152), ("环境", tx + 330), ("prompt", tx + 392)]
for h_, x in hdr:
    P.append(text(x, ty + 68, h_, 13, weight=700, fill=MUTED))
rows = [("code agent", 24667, "真实", "抽取"), ("search agent", 50275, "真实", "合成"),
        ("general agent", 4417, "合成", "合成"), ("code interpreter", 5908, "真实", "抽取")]
for i, (n, v, env, pr) in enumerate(rows):
    y = ty + 84 + i * 50
    hi = n == "general agent"
    if hi:
        P.append(rect(tx + 12, y - 4, tw - 24, 44, ORANGE_LL, "none", 0, 6))
    P.append(text(tx + 22, y + 22, n, 14, weight=700, fill=ORANGE if hi else INK))
    bw = 100 * v / 50275
    P.append(rect(tx + 152, y + 8, bw, 20, ORANGE if hi else "#CBD5E1", "none", 0, 3))
    P.append(text(tx + 158 + bw, y + 23, f"{v:,}", 13.5, weight=700, fill=ORANGE if hi else INK))
    P.append(text(tx + 330, y + 22, env, 14, fill=ORANGE if env == "合成" else INK, weight=700 if env == "合成" else 400))
    P.append(text(tx + 392, y + 22, pr, 14, fill=ORANGE if pr == "合成" else INK, weight=700 if pr == "合成" else 400))
P.append(text(tx + 22, ty + 286, ["真实环境 = 真的搜索 API、编码工具、Jupyter Notebook；", "prompt 来自网络抽取或合成，不来自真实用户。", "四类合计 85,267（自己算），即 §1 的约 85,000 条。"], 12.5, fill=MUTED, lh=1.55))

# ================= row 1 right: general agent synthesis =================
gx, gy, gw, gh = 540, 178, 1000, 342
P.append(rect(gx, gy, gw, gh, "#FFFFFF", ORANGE, 1.4, 12))
P.append(text(gx + 22, gy + 34, "② 通用 Agent：环境合成 Agent 自动造 <环境, 工具, 任务, 验证器>", 17, weight=700, fill=ORANGE))
steps = [("给定任务类别", ["+ 沙箱（bash + 搜索）", "例：规划旅行行程"], PANEL2, LINE, INK),
         ("1 · 造数据", ["用工具生成或检索数据，", "存进沙箱数据库"], ORANGE_LL, ORANGE, ORANGE),
         ("2 · 造工具", ["合成一组任务专用工具，", "每个工具是一个函数"], ORANGE_LL, ORANGE, ORANGE),
         ("3 · 造任务", ["简单任务 + Python 解函数", "+ 验证函数，解须通过验证"], ORANGE_LL, ORANGE, ORANGE),
         ("RL 过滤", ["用 V3.2 做 RL，只留", "pass@100 > 0 的实例"], "#FFFFFF", INK, INK)]
sw_, sg = 172, 20
fy = gy + 56
for i, (t, sub, fl, stc, col) in enumerate(steps):
    x = gx + 22 + i * (sw_ + sg)
    P.append(rect(x, fy, sw_, 92, fl, stc, 1.5, 10))
    P.append(text(x + 14, fy + 28, t, 15, weight=800, fill=col))
    P.append(text(x + 14, fy + 54, sub, 12.5, lh=1.5))
    if i < 4:
        P.append(arrow(x + sw_ + 2, fy + 46, x + sw_ + sg - 2, fy + 46, INK, 1.6))
# loop on step 3
lx3 = gx + 22 + 3 * (sw_ + sg)
P.append(path(f"M{lx3 + sw_ - 30},{fy + 94} C{lx3 + sw_ - 30},{fy + 124} {lx3 + 30},{fy + 124} {lx3 + 30},{fy + 98}",
              ORANGE, 1.6, arrow=True))
P.append(text(lx3 + sw_ / 2, fy + 140, "逐步加难；工具不够就扩充工具集", 12, fill=ORANGE, weight=700, anchor="middle"))
P.append(text(gx + 22, fy + 140, "解函数只能调用工具函数或做逻辑计算，不能直接读数据库 → 任务只能经工具接口求解", 12.5, fill=INK))
# result chip
rx_ = gx + 22 + 4 * (sw_ + sg)
P.append(rect(rx_, fy + 110, sw_, 44, ORANGE, ORANGE, 1, 22))
P.append(ctext(rx_ + sw_ / 2, fy + 132, "1,827 环境 · 4,417 任务", 13.5, weight=800, fill="#FFFFFF"))

# trip example
ey = gy + 216
P.append(rect(gx + 22, ey, 470, 112, PANEL, LINE, 1.2, 10))
P.append(text(gx + 38, ey + 26, "合成任务示例：旅行规划（难解易验）", 14, weight=700))
P.append(text(gx + 38, ey + 52, ["杭州出发 3 天（2025-10-01 至 10-03），城市、酒店、景点、餐厅都不重复；",
                                 "第 2 天酒店 ≥ 800 元则两餐合计 < 350 元、两家评分都 ≥ 4.0、门票 < 120 元……",
                                 "配 15 个工具：查城市 / 酒店 / 景点 / 交通 / 天气，submit_result 提交"], 12, lh=1.6))
# Table 5 bars
bx = gx + 512
P.append(text(bx, ey + 14, "够不够难？50 个随机合成任务的 Pass@1（表 5）", 13.5, weight=700))
t5 = [("DeepSeek-V3.2-Exp", 12, 26, ORANGE), ("Sonnet-4.5", 34, 62, "#94A3B8"),
      ("Gemini-3.0 Pro", 51, 74, "#94A3B8"), ("GPT-5-Thinking", 62, 82, "#94A3B8")]
for i, (n, v1, v4, c) in enumerate(t5):
    y = ey + 22 + i * 19
    P.append(text(bx, y + 14, n, 12, fill=ORANGE if c == ORANGE else MUTED, weight=700 if c == ORANGE else 400))
    P.append(rect(bx + 132, y + 3, 260 * v1 / 100, 15, c, "none", 0, 2))
    P.append(text(bx + 138 + 260 * v1 / 100, y + 15, f"{v1}%", 12, weight=700, fill=ORANGE if c == ORANGE else INK))
P.append(text(bx, ey + 110, "同顺序 Pass@4：26% / 62% / 74% / 82%", 11.5, fill=MUTED))

# ================= row 2: three cards =================
ry = 540
cw = (W - 120 - 40) / 3
chh = 298

# search agent
x = 60
P.append(rect(x, ry, cw, chh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(x + 22, ry + 32, "③ 搜索 Agent：多 Agent 造题", 16, weight=700))
chain = [("长尾实体", "从大规模网页语料里采样，覆盖多领域"),
         ("出题 Agent", "按可配深度 / 广度搜索，整理成 QA 对"),
         ("作答 Agent × 多个", "不同 checkpoint、system prompt 各答一遍"),
         ("验证 Agent", "带搜索、多轮核验所有答案")]
for i, (a, b) in enumerate(chain):
    y = ry + 50 + i * 46
    P.append(rect(x + 22, y, 132, 34, ORANGE_LL, ORANGE, 1.3, 7))
    P.append(ctext(x + 88, y + 17, a, 13, weight=700, fill=ORANGE))
    P.append(text(x + 166, y + 22, b, 12.5))
    if i < 3:
        P.append(arrow(x + 88, y + 35, x + 88, y + 45, ORANGE, 1.4))
P.append(rect(x + 22, ry + 236, cw - 44, 48, ORANGE, ORANGE, 1, 8))
P.append(text(x + 36, ry + 256, "只留：标准答案正确，且所有候选答案都可验证地错", 13, weight=700, fill="#FFFFFF"))
P.append(text(x + 36, ry + 276, "另混入有用性数据，用多维 rubric 的生成式奖励模型打分", 12, fill="#FFFFFF"))

# code agent
x = 60 + cw + 20
P.append(rect(x, ry, cw, chh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(x + 22, ry + 32, "④ 代码 Agent：从 GitHub 搭可执行环境", 16, weight=700))
P.append(text(x + 22, ry + 64, ["挖出数百万个 issue–PR 对，用启发式规则 + LLM 过滤：",
                                "要有合理的 issue 描述、对应的 gold patch 和 test patch。",
                                "环境搭建 Agent（由 V3.2 驱动）装包、解依赖、跑测试，",
                                "测试结果统一输出为 JUnit 格式。"], 13, lh=1.6))
P.append(rect(x + 22, ry + 150, cw - 44, 52, ORANGE_LL, ORANGE, 1.4, 8))
P.append(ctext(x + cw / 2, ry + 168, "环境有效 ⇔ 打上 gold patch 后 F2P > 0 且 P2F = 0", 13.5, weight=800, fill=ORANGE))
P.append(ctext(x + cw / 2, ry + 189, "（issue 被修好，且没有引入回归）", 12, fill=INK))
P.append(text(x + 22, ry + 230, ["结果：数万个可复现环境，8 种语言：", "Python、Java、JavaScript、TypeScript、C、C++、Go、PHP"], 13, lh=1.6))
P.append(text(x + 22, ry + 284, "代码解释器任务：Jupyter，数学 / 逻辑 / 数据科学题", 12, fill=MUTED))

# generalization
x = 60 + 2 * (cw + 20)
P.append(rect(x, ry, cw, chh, ORANGE_LL, ORANGE, 1.4, 12))
P.append(text(x + 22, ry + 32, "⑤ 合成数据能迁移吗？（图 5）", 16, weight=700, fill=ORANGE))
P.append(text(x + 22, ry + 62, ["从 V3.2-SFT 出发，只用合成的通用 Agent 任务做 RL",
                                "（non-thinking 模式，排除长 CoT 与其他 RL 数据）"], 12.5, lh=1.55))
P.append(text(x + 22, ry + 112, "τ²-bench 总分（图中读数）", 13, weight=700))
bars = [("V3.2-SFT", 0.55, "#94A3B8"), ("V3.2-Exp", 0.46, "#94A3B8"), ("合成数据 RL", 0.83, ORANGE)]
for i, (n, v, c) in enumerate(bars):
    y = ry + 124 + i * 30
    P.append(text(x + 22, y + 17, n, 12.5, fill=ORANGE if c == ORANGE else MUTED, weight=700 if c == ORANGE else 400))
    P.append(rect(x + 120, y + 4, 260 * v, 18, c, "none", 0, 3))
    P.append(text(x + 126 + 260 * v, y + 18, f"≈{v:.2f}", 12.5, weight=700, fill=ORANGE if c == ORANGE else INK))
P.append(text(x + 22, ry + 236, ["τ²-bench、MCP-Mark、MCP-Universe 都明显提升；", "只在代码 + 搜索上 RL 的 V3.2-Exp 在这些基准上没有提升。"], 12.5, lh=1.55))

P.append(footer(6))
render("06-agentic-task-synthesis", "".join(P))
