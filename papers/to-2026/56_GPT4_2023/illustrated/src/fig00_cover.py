"""00 · 封面：一句话贡献 + “小模型预测 → 多模态基础模型 → 后训练与安全 → 评测”主线作为视觉锚点"""
from lib import *

P = []
# ---------------- left: title block ----------------
P.append(text(60, 92, "论文方法图解 · 共 8 张", 17, fill=MUTED, weight=700))
P.append(text(60, 152, "GPT-4 Technical Report", 44, weight=800))
P.append(text(60, 212, "GPT-4 技术报告：不公开架构，公开了什么证据", 26, weight=600))
P.append(text(60, 246, "OpenAI · arXiv 2023-03-15（本地 PDF 为 v6，2024-03-04）· 正文 14 页 + 附录 + System Card，共 100 页", 13.5, fill=MUTED))

P.append(rect(60, 272, 660, 196, PANEL, LINE, 1.4, 12))
P.append(text(84, 306, "一句话", 15, weight=700))
P.append(text(84, 342, ["GPT-4 是能读**图像 + 文本**、写**文本**的大规模 Transformer。报告不公开",
                        "参数、架构、数据与算力，但给出三类可检验的证据：用**小 1,000–10,000 倍**",
                        "的模型**提前预测**大模型的 loss 与部分能力；在考试和基准上附带**评测协议**",
                        "与污染检查；用 RLHF、规则奖励模型和 50 多位专家红队**降低部署风险**，",
                        "并承认幻觉、校准下降与越狱仍然存在。"], 16.5, lh=1.6))

P.append(text(60, 500, "目录", 15, weight=700, fill=MUTED))
toc = ["01 披露边界：公开了什么，没公开什么", "02 可预测扩展：先小后大",
       "03 多模态输入与后训练管线", "04 考试成绩与评测协议",
       "05 传统基准与多语言 MMLU", "06 后训练的收益与代价",
       "07 System Card：从模型安全到系统安全"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 340, 528 + row * 26, t, 14.5))

# ---------------- right: pipeline ----------------
rx, ry, rw, rh = 770, 60, 770, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "全文主线：先预测，再训练，再约束，再评测", 18, weight=700))
P.append(text(rx + 24, ry + 64, "蓝 = 报告公开的基础模型信息；橙 = 报告的方法贡献与结果；虚线灰 = 未公开", 13.5, fill=MUTED))

steps = [
    ("①", "小规模运行", ["计算量 ≤ GPT-4 的 1/1,000–1/10,000", "拟合 L(C) = aC^{b} + c，提前注册预测"], ORANGE, ORANGE_LL),
    ("②", "GPT-4 基础模型", ["Transformer-style，预测文档中的下一个 token", "输入：任意交错的图像与文本；输出：文本"], BLUE, BLUE_LL),
    ("③", "后训练与安全", ["SFT → 奖励模型 → PPO（RLHF）", "+ 规则奖励模型 RBRM + 专家红队"], ORANGE, ORANGE_LL),
    ("④", "能力与风险评测", ["模拟考试、学术基准、26 种语言 MMLU", "事实性、校准、违规内容、毒性"], ORANGE, ORANGE_LL),
]
by = ry + 88
bh = 84
for i, (n, ttl, sub, col, fl) in enumerate(steps):
    y = by + i * (bh + 18)
    P.append(rect(rx + 40, y, 470, bh, fl, col, 1.8, 10))
    P.append(step_badge(rx + 70, y + bh / 2, i + 1, col))
    P.append(text(rx + 98, y + 30, ttl, 18, weight=700, fill=col))
    P.append(text(rx + 98, y + 56, sub[0], 13.5, fill=INK))
    P.append(text(rx + 98, y + 76, sub[1], 13.5, fill=MUTED))
    if i < 3:
        P.append(arrow(rx + 275, y + bh + 2, rx + 275, y + bh + 16, INK, 1.8))

# undisclosed column
ux = rx + 535
P.append(rect(ux, by, 200, 4 * bh + 3 * 18, PANEL, FAINT, 1.4, 10, dash="6 5"))
P.append(text(ux + 100, by + 30, "未公开", 17, weight=700, fill=MUTED, anchor="middle"))
hidden = ["参数量 / 层数 / 宽度", "是否 MoE", "视觉编码与融合方式", "训练数据组成", "训练算力与硬件",
          "优化器与超参数", "数据集构造方法"]
for i, h in enumerate(hidden):
    P.append(text(ux + 22, by + 68 + i * 40, "■", 11, fill=FAINT))
    P.append(text(ux + 40, by + 68 + i * 40, h, 14, fill=MUTED))

P.append(rect(rx + 24, ry + 512, rw - 48, 84, PANEL, "none", 0, 10))
P.append(text(rx + 44, ry + 544, "阅读问题不是“GPT-4 有多少参数”，而是：", 15, weight=600))
P.append(text(rx + 44, ry + 576, "核心模型仍是黑箱时，报告给出了哪些可验证证据？能支持多强的结论？", 15, fill=ORANGE, weight=700))

# ---------------- bottom stat cards ----------------
cy = 716
stats = [("298/400", "模拟律师考试 UBE", "约前 10%；GPT-3.5 为 213（约后 10%）", ORANGE),
         ("86.4%", "MMLU（5-shot）", "GPT-3.5 70.0%；此前最好 75.2%", ORANGE),
         ("67.0%", "HumanEval（0-shot pass@1）", "GPT-3.5 48.1%", ORANGE),
         ("82%", "违规内容响应率降低", "相对 GPT-3.5；内部挑战集", ORANGE)]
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
