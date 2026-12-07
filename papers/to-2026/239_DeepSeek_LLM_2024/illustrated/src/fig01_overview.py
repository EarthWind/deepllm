"""01 · 方法总览：数据（§2.1）→ 缩放律（§3）→ 预训练（§2.2–2.4）→ 对齐（§4）→ 评测（§5）"""
from lib import *

P = []
P.append(header("方法总览：缩放律研究夹在数据和预训练之间，决定了怎样训练",
                "蓝 = DeepSeek 的流程；橙 = 本文核心（§3 缩放律）；箭头 = 每一步把什么交给下一步",
                1, "全流程"))

cols = [
    ("① 数据", "§2.1", BLUE, BLUE_LL,
     ["Common Crawl **跨 91 个 dump** 去重", "单 dump 去重率 22.2%", "91 dump 去重率 **89.8%**",
      "过滤：语言学 + 语义质量", "重混：补足少数领域", "BBPE 分词，数字拆成单字",
      "词表 100,015 → 训练用 102,400"], "2T 中英 token"),
    ("② 缩放律", "§3（核心）", ORANGE, ORANGE_LL,
     ["**超参数**：1e17–2e19 FLOPs 网格", "  拟合 η_{opt}(C)、B_{opt}(C)", "**规模表示**：用 M 代替 6N",
      "**分配**：8 个预算 1e17–3e20", "  每个预算约 10 种分配", "  拟合 M_{opt}、D_{opt} 与 loss 曲线",
      "**数据**：三份数据对比指数"], "超参数 + 规模 + 预测"),
    ("③ 预训练", "§2.2–2.4", BLUE, BLUE_LL,
     ["LLaMA 式：Pre-Norm RMSNorm", "SwiGLU（8/3·d）+ RoPE", "**7B**：30 层，4096 宽，MHA",
      "**67B**：95 层，8192 宽，GQA", "AdamW，multi-step 学习率", "HAI-LLM：DP+TP+SP+1F1B",
      "ZeRO-1、bf16、5 分钟存档"], "Base 7B / 67B"),
    ("④ 对齐", "§4", BLUE, BLUE_LL,
     ["约 150 万条中英指令", "有用 120 万：通用 31.2%", "  数学 46.6%、代码 22.2%",
      "安全 30 万", "SFT：7B 4 epoch，67B 2 epoch", "7B 两阶段 SFT 降重复",
      "DPO：1 epoch，lr 5e-6"], "Chat 7B / 67B"),
    ("⑤ 评测", "§5", BLUE, BLUE_LL,
     ["公开基准：中英 20+ 个", "开放式：AlignBench、MT-Bench", "Held-out：LeetCode 新题",
      "  匈牙利高考、IFEval", "安全：2400 道人工题", "  + Do-Not-Answer",
      "讨论：多选题、system prompt"], "对比 LLaMA-2 / GPT-3.5"),
]
x0, y0 = 60, 190
cw, gap = 278, 22
for i, (ttl, sec, col, fl, items, out) in enumerate(cols):
    x = x0 + i * (cw + gap)
    P.append(rect(x, y0, cw, 64, col, col, 1, 10))
    P.append(text(x + 18, y0 + 40, ttl, 21, weight=800, fill="#FFFFFF"))
    P.append(text(x + cw - 16, y0 + 40, sec, 14, weight=600, fill="#FFFFFF", anchor="end"))
    P.append(rect(x, y0 + 76, cw, 360, fl, col, 1.4, 10))
    for j, it in enumerate(items):
        P.append(text(x + 18, y0 + 116 + j * 46, it, 14.5))
    P.append(rect(x + 18, y0 + 452, cw - 36, 44, "#FFFFFF", col, 1.6, 22))
    P.append(ctext(x + cw / 2, y0 + 474, out, 15, weight=700, fill=col))
    if i < 4:
        P.append(arrow(x + cw + 2, y0 + 474, x + cw + gap - 2, y0 + 474, INK, 1.8))

# feedback arrow: scaling laws -> pretraining hyperparameters
fx1 = x0 + 1 * (cw + gap) + cw / 2
fx2 = x0 + 2 * (cw + gap) + cw / 2
P.append(poly_arrow([(fx1, y0 + 500), (fx1, y0 + 540), (fx2, y0 + 540), (fx2, y0 + 502)], ORANGE, 2.0))
P.append(text((fx1 + fx2) / 2, y0 + 562, "表 2 的学习率、batch 由公式 (1) 给出；7B / 67B 的 loss 由缩放曲线提前预测", 14,
              anchor="middle", fill=ORANGE, weight=600))

# bottom strip
by = 790
P.append(rect(60, by - 14, W - 120, 70, PANEL, "none", 0, 12))
P.append(segs(84, by + 28, [("读法：", INK, 700),
                            ("模型结构几乎不新，", MUTED, 400),
                            ("新的是“训练之前先把规律拟合清楚”：", INK, 600),
                            ("超参数、规模度量、分配比例、数据质量，四件事都在 §3。", ORANGE, 700)], 16))

P.append(footer(1))
render("01-method-overview", "".join(P))
