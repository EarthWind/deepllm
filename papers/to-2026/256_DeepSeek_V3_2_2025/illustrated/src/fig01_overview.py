"""01 · 方法总览：V3.1-Terminus（§2.1.1）→ Dense warm-up → Sparse training → 专家蒸馏 → 混合 RL（§3）→ V3.2 / Speciale"""
from lib import *

P = []
P.append(header("方法总览：从 V3.1-Terminus 出发，两段继续预训练 + 两步后训练",
                "灰 = 起点；蓝 = DSA 的继续预训练（§2.1.1）；橙 = 后训练（§3）；底部是两个最终模型与它们的区别",
                1, "全流程"))

x0, y0 = 60, 182
cols = [
    ("① 起点", "§2.1.1", MUTED, PANEL2, LINE,
     ["DeepSeek-V3.1-Terminus", "（V3.1 的最后一版）", "已扩展到 **128K** 上下文", "MLA + DeepSeekMoE",
      "注意力仍是 dense", "", "继续预训练的数据分布与", "其 128K 长上下文扩展", "数据完全一致"], "base checkpoint"),
    ("② Dense warm-up", "§2.1.1", BLUE, BLUE_LL, BLUE,
     ["保持 dense 注意力", "冻结其他参数，**只训 indexer**", "目标：KL 对齐主注意力分布", "lr = 10^{−3}",
      "1000 步 × 16 条 × 128K", "= **2.1B** token", "", "作用：给 indexer", "一个好的初始化"], "indexer 初始化"),
    ("③ Sparse training", "§2.1.1", BLUE, BLUE_LL, BLUE,
     ["打开 top-k 选择（k = **2048**）", "**全部参数**一起训练", "indexer 仍做 KL 对齐（只在选中集合）", "lr = 7.3 × 10^{−6}",
      "15000 步 × 480 条 × 128K", "= **943.7B** token", "", "得到 DSA 版 base", "（= V3.2-Exp 的架构）"], "V3.2 base"),
    ("④ 专家蒸馏", "§3", ORANGE, ORANGE_LL, ORANGE,
     ["从同一个 V3.2 base 微调专家", "6 个领域：数学、编程、", "通用逻辑推理、通用 Agent、", "Agent 编程、Agent 搜索",
      "+ 写作、通用问答", "均支持 thinking / non-thinking", "每个专家都用大规模 RL 训", "专家生成数据 → 训最终模型",
      "差距很小，后续 RL 补齐"], "SFT checkpoint"),
    ("⑤ 混合 RL", "§3 · §3.1", ORANGE, ORANGE_LL, ORANGE,
     ["算法：GRPO（+ 四个稳定器）", "推理 + Agent + 人类对齐", "合并成**一个** RL 阶段", "避免多阶段的灾难性遗忘",
      "推理 / Agent：规则结果奖励、", "  长度惩罚、语言一致性奖励", "通用任务：生成式奖励模型，", "  每条 prompt 自带 rubric",
      "持续 RL 数千步"], "最终 checkpoint"),
]
gap = 22
cw = (W - 120 - 4 * gap) / 5
for i, (ttl, sec, col, fl, st, items, out) in enumerate(cols):
    x = x0 + i * (cw + gap)
    P.append(rect(x, y0, cw, 56, col, col, 1, 10))
    P.append(text(x + 16, y0 + 37, ttl, 19, weight=800, fill="#FFFFFF"))
    P.append(text(x + cw - 14, y0 + 37, sec, 13.5, weight=600, fill="#FFFFFF", anchor="end"))
    P.append(rect(x, y0 + 68, cw, 372, fl, st, 1.4 if st != LINE else 1.2, 10))
    for j, it in enumerate(items):
        P.append(text(x + 16, y0 + 102 + j * 38, it, 14.5))
    P.append(rect(x + 16, y0 + 452, cw - 32, 44, "#FFFFFF", col if col != MUTED else INK, 1.6, 22))
    P.append(ctext(x + cw / 2, y0 + 474, out, 15, weight=700, fill=col if col != MUTED else INK))
    if i < 4:
        xa = x + cw
        P.append(arrow(xa + 2, y0 + 474, xa + gap - 2, y0 + 474, INK, 1.8))


# ---------- bottom: two final models + note ----------
by = 752
P.append(text(60, by - 14, "两个最终模型（同一架构，区别在 RL 数据与长度约束）", 16, weight=700))
cw3 = (W - 120 - 2 * 20) / 3
cards = [("DeepSeek-V3.2（正式版）", INK, PANEL,
          ["专家蒸馏得到的推理 + Agent + 对齐数据，持续 RL 数千步；", "训练中加了更严的 token 约束，兼顾性能与成本"]),
         ("DeepSeek-V3.2-Speciale（高算力实验版）", ORANGE, ORANGE_LL,
          ["**只用推理数据**，RL 中**减小长度惩罚**；", "并入 DeepSeekMath-V2 的数据与奖励方法，强化数学证明"]),
         ("架构说明", BLUE, BLUE_LL,
          ["V3.2 与 V3.2-Exp 架构完全相同；相对 V3.1-Terminus，", "**唯一**的结构改动是 DSA；后训练也用同样的稀疏注意力"])]
for i, (t, col, fl, s) in enumerate(cards):
    x = 60 + i * (cw3 + 20)
    P.append(rect(x, by, cw3, 92, fl, col, 1.5, 10))
    P.append(text(x + 18, by + 32, t, 17, weight=800, fill=col))
    P.append(text(x + 18, by + 60, s, 13.5, fill=INK, lh=1.45))

P.append(footer(1))
render("01-method-overview", "".join(P))
