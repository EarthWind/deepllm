"""00 · 封面：一句话贡献 + “同一架构、两套配方”的对照表作为视觉锚点"""
from lib import *

P = []
# ---------------- left: title block ----------------
P.append(text(60, 92, "论文方法图解 · 共 8 张", 17, fill=MUTED, weight=700))
P.append(text(60, 156, ["RoBERTa: A Robustly Optimized", "BERT Pretraining Approach"], 38, weight=800, lh=1.22))
P.append(text(60, 252, "RoBERTa：结构不动，把 BERT 的预训练配方重新调一遍", 26, weight=600))
P.append(text(60, 284, "Liu, Ott, Goyal, Du 等 10 位作者 · Facebook AI & 华盛顿大学 · arXiv 2019-07-26", 14, fill=MUTED))

P.append(rect(60, 310, 640, 150, PANEL, LINE, 1.4, 12))
P.append(text(84, 344, "一句话", 15, weight=700))
P.append(text(84, 380, ["这是一篇 BERT **复现研究**：结构和 MLM 目标都不换，逐项测量训练选择，",
                        "发现 BERT **明显训练不足**。动态掩码、去掉 NSP、大批量、更多数据、",
                        "训得更久，就能追平甚至超过此后所有新方法。"], 17, lh=1.55))

P.append(text(60, 490, "研究方法的三步", 15, weight=700, fill=MUTED))
parts = [("固定结构", "BERT_{BASE} / BERT_{LARGE}", BLUE, BLUE_L),
         ("逐项消融", "掩码、输入、批量、词表", ORANGE, ORANGE_L),
         ("累加放大", "160GB 数据 · 500K 步", ORANGE, ORANGE_LL)]
for i, (a, b_, col, fill) in enumerate(parts):
    x = 60 + i * 216
    P.append(rect(x, 502, 204, 68, fill, col, 1.5, 10))
    P.append(ctext(x + 102, 524, a, 16, fill=col, weight=700))
    P.append(ctext(x + 102, 551, b_, 13, fill=INK))
    if i:
        P.append(arrow(x - 11, 536, x - 1, 536, INK, 2))

P.append(text(60, 606, "目录", 15, weight=700, fill=MUTED))
toc = ["01 方法总览：一次只动一个变量", "02 静态掩码 vs 动态掩码",
       "03 输入格式与 NSP", "04 大批量与 byte-level BPE",
       "05 更多数据、训得更久", "06 最终配方与微调设置",
       "07 关键结果：GLUE / SQuAD / RACE"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 330, 630 + row * 22, t, 14))

# ---------------- right: same model, two recipes ----------------
rx, ry, rw, rh = 760, 60, 780, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "同一个 24 层 Encoder，两套预训练配方", 18, weight=700))
P.append(text(rx + 24, ry + 64, "蓝 = 两者相同；橙 = RoBERTa 改动的地方（数值取自原文 §2、§4、§5 与附录表 9）", 13.5, fill=MUTED))

c1, c2, c3 = rx + 24, rx + 250, rx + 510
P.append(text(c2, ry + 104, "BERT_{LARGE}", 16, weight=700, fill=MUTED))
P.append(text(c3, ry + 104, "RoBERTa", 16, weight=700, fill=ORANGE))
rows = [("结构", "24 层 · 1024 维 · 16 头", "完全相同", True),
        ("主目标", "MLM（15%，80/10/10）", "完全相同", True),
        ("掩码时机", "预处理时生成，复制 10 份", "每次喂入时重新生成", False),
        ("辅助目标", "NSP 二分类", "去掉 NSP", False),
        ("输入", "两段拼接，常有短序列", "连续整句塞满 512", False),
        ("批量 × 步数", "256 × 1M", "8K × 500K", False),
        ("词表", "30K WordPiece", "50K byte-level BPE", False),
        ("语料", "16GB（书 + 维基）", "160GB（再加 3 个）", False),
        ("Adam β_{2}", "0.999", "0.98（大批量更稳）", False)]
for i, (k, a, b_, same) in enumerate(rows):
    y = ry + 120 + i * 52
    P.append(rect(rx + 16, y, rw - 32, 46, BLUE_LL if same else (ORANGE_LL if i % 2 else "#FFFFFF"),
                  "none", 0, 8))
    P.append(text(c1 + 4, y + 29, k, 15, weight=700))
    P.append(text(c2, y + 29, a, 14.5, fill=INK if same else MUTED))
    P.append(text(c3, y + 29, b_, 14.5, fill=BLUE if same else ORANGE, weight=700))
P.append(text(rx + 24, ry + 600, "参数量 3.55 亿：比 BERT_{LARGE} 多约 2000 万，几乎全来自更大的词表 embedding", 13, fill=MUTED))

# ---------------- bottom stat cards ----------------
cy = 716
stats = [("88.5", "GLUE 官方榜平均", "当时最高，未用多任务微调", ORANGE),
         ("9 / 9", "GLUE dev 单模型", "9 个任务开发集全部最好", BLUE),
         ("89.4", "SQuAD 2.0 dev F1", "只用 SQuAD 数据，比 XLNet +0.6", BLUE),
         ("83.2", "RACE 测试准确率", "初高中两档均为当时最好", BLUE)]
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
