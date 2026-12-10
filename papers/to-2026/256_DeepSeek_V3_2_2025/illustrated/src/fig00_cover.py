"""00 · 封面：一句话贡献 + 三根支柱（DSA / 可扩展 RL / 大规模 Agent 任务合成）作为视觉锚点"""
from lib import *

P = []
# ---------------- left: title block ----------------
P.append(text(60, 92, "论文方法图解 · 共 8 张", 17, fill=MUTED, weight=700))
P.append(text(60, 152, "DeepSeek-V3.2", 46, weight=800))
P.append(text(60, 210, "注意力变稀疏，后训练加算力，Agent 数据靠合成", 27, weight=600))
P.append(text(60, 244, "DeepSeek-AI · arXiv 2025-12-02（v1）· Pushing the Frontier of Open Large Language Models", 13.5, fill=MUTED))

P.append(rect(60, 272, 660, 196, PANEL, LINE, 1.4, 12))
P.append(text(84, 306, "一句话", 15, weight=700))
P.append(text(84, 342, ["从 DeepSeek-V3.1-Terminus 继续训练，架构上只加了一个 **DSA**：",
                        "轻量的 lightning indexer 给历史 token 打分，每个 query 只取 2048 个",
                        "KV 做注意力，长序列成本大降。后训练把 RL 算力提到预训练成本的",
                        "10% 以上，并合成 1,800+ 个环境、85,000 条 Agent prompt。",
                        "推理与 GPT-5-High 相当；高算力版 Speciale 拿下 IMO / IOI 金牌。"], 16.5, lh=1.6))

P.append(text(60, 500, "目录", 15, weight=700, fill=MUTED))
toc = ["01 方法总览：继续预训练 + 后训练", "02 DSA：lightning indexer + top-k",
       "03 DSA 怎么训、省了多少", "04 把 GRPO 规模化：四个稳定器",
       "05 工具调用中的思考：上下文管理", "06 大规模 Agent 任务合成",
       "07 结果：V3.2 与 Speciale"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 340, 528 + row * 26, t, 14.5))

# ---------------- right: three pillars ----------------
rx, ry, rw, rh = 770, 60, 770, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "针对开源模型的三处短板，各给一个办法（§1）", 18, weight=700))
P.append(text(rx + 24, ry + 64, "蓝 = DSA（注意力侧，管效率）；橙 = 后训练（RL 与 Agent 数据）；灰 = 问题 / 基线", 13.5, fill=MUTED))

pillars = [
    ("短板 ① 架构", ["vanilla 注意力", "在长序列上太慢"], "DSA：DeepSeek Sparse Attention", BLUE, BLUE_LL,
     ["lightning indexer 打分 → 每 query 只选 top-2048 个 KV",
      "核心注意力 O(L²) → O(Lk)；128K 下推理成本明显下降",
      "基于 MLA 的 MQA 模式实现；能力与 V3.1-Terminus 持平"]),
    ("短板 ② 资源", ["后训练阶段", "投入的算力不够"], "可扩展 RL：后训练算力 > 预训练成本 10%", ORANGE, ORANGE_LL,
     ["GRPO + 无偏 KL、离策略序列屏蔽",
      "Keep Routing、Keep Sampling Mask，保证大规模 RL 稳定",
      "推理、Agent、人类对齐合并成一个 RL 阶段"]),
    ("短板 ③ Agent", ["泛化与指令遵循", "明显落后闭源"], "大规模 Agent 任务合成", ORANGE, ORANGE_LL,
     ["思考与工具调用合并：上下文管理 + 冷启动 prompt",
      "1,800+ 环境、85,000 条 prompt（§1）",
      "通用 Agent：1,827 个合成环境、4,417 个任务"]),
]
py = ry + 90
for i, (k, prob, sol, col, fl, items) in enumerate(pillars):
    y = py + i * 172
    # problem chip (gray)
    P.append(rect(rx + 24, y, 200, 152, PANEL2, LINE, 1.2, 10))
    P.append(text(rx + 40, y + 34, k, 16, weight=800, fill=MUTED))
    P.append(text(rx + 40, y + 66, prob, 14.5, fill=INK, lh=1.5))
    P.append(arrow(rx + 228, y + 76, rx + 262, y + 76, col, 1.8))
    P.append(rect(rx + 266, y, rw - 290, 152, fl, col, 1.6, 10))
    P.append(text(rx + 286, y + 34, sol, 17, weight=800, fill=col))
    for j, it in enumerate(items):
        P.append(text(rx + 286, y + 68 + j * 28, "· " + it, 14.5))

# ---------------- bottom stat cards ----------------
cy = 716
stats = [("top-2048", "每个 query 选中的 KV 数", "128K 上下文；核心注意力 O(L²) → O(Lk)", BLUE),
         ("> 10%", "后训练算力 / 预训练成本", "RL 预算持续增加，性能持续提升（§4.1）", ORANGE),
         ("1,827 / 4,417", "合成通用 Agent 环境 / 任务", "只留 pass@100 > 0 的任务（§3.2.3）", ORANGE),
         ("4 金", "Speciale：IMO / CMO / IOI / ICPC", "IMO 35/42 · IOI 第 10 · ICPC WF 第 2", INK)]
cw = (W - 120 - 3 * 20) / 4
for i, (big, lab, sub, col) in enumerate(stats):
    x = 60 + i * (cw + 20)
    P.append(rect(x, cy, cw, 124, "#FFFFFF", LINE, 1.2, 12))
    P.append(text(x + 22, cy + 52, big, 34, weight=800, fill=col))
    P.append(text(x + 22, cy + 84, lab, 15, weight=600))
    P.append(text(x + 22, cy + 110, sub, 13, fill=MUTED))

P.append(text(60, H - 22, SOURCE, 13, fill=FAINT))
P.append(text(W - 60, H - 22, f"00 / {TOTAL_PAGES:02d}", 15, fill=MUTED, weight=600, anchor="end"))
render("00-cover", "".join(P))
