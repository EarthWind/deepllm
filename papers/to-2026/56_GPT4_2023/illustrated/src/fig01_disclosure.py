"""01 · 披露边界：§2 公开 / 未公开的内容，以及“模型 → 快照 → 产品”四个对象"""
from lib import *

P = []
P.append(header("披露边界：报告说了 GPT-4 是什么，但没说怎样造出来",
                "蓝 = 报告公开的事实；虚线灰 = §2 明确不披露的内容；橙 = 报告把篇幅给了哪里（§1–§2、附录、System Card）",
                1, "读法总览"))

# ---------------- left: disclosed vs undisclosed ----------------
lx, ly, lw = 60, 178, 900
P.append(text(lx, ly + 10, "§2 Scope and Limitations of this Technical Report", 16, weight=700))
P.append(text(lx, ly + 34, "原因：“竞争格局与大规模模型的安全影响”。下表按维度整理", 13.5, fill=MUTED))

rows = [
    ("模型类型", "Transformer-style 模型，多模态", True),
    ("训练目标", "预训练：预测文档中的下一个 token", True),
    ("输入 / 输出", "任意交错的图像与文本 → 文本", True),
    ("数据来源", "公开数据（如互联网）+ 第三方授权数据", True),
    ("后训练", "RLHF；System Card 补充 SFT、RM、PPO、RBRM", True),
    ("模型规模", "参数量、层数、宽度、是否 MoE", False),
    ("多模态结构", "视觉编码器、图文融合方式", False),
    ("训练资源", "硬件、训练算力（FLOPs）、成本", False),
    ("数据与配方", "数据集构造、token 数、配比、优化器、超参数", False),
]
ty = ly + 56
rh = 46
for i, (k, v, pub) in enumerate(rows):
    y = ty + i * (rh + 6)
    if pub:
        P.append(rect(lx, y, lw, rh, BLUE_LL, BLUE, 1.4, 8))
        P.append(text(lx + 20, y + 29, k, 15, weight=700, fill=BLUE))
        P.append(text(lx + 170, y + 29, v, 15))
        P.append(tag(lx + lw - 96, y + 11, "公开", BLUE))
    else:
        P.append(rect(lx, y, lw, rh, PANEL, FAINT, 1.4, 8, dash="6 5"))
        P.append(text(lx + 20, y + 29, k, 15, weight=700, fill=MUTED))
        P.append(text(lx + 170, y + 29, v, 15, fill=MUTED))
        P.append(tag(lx + lw - 110, y + 11, "未公开", FAINT))

ny = ty + 9 * (rh + 6) + 8
P.append(rect(lx, ny, lw, 850 - ny, ORANGE_LL, ORANGE, 1.5, 12))
P.append(text(lx + 22, ny + 30, "“未公开”不等于“没有技术内容”", 15.5, weight=700, fill=ORANGE))
P.append(text(lx + 22, ny + 56, ["网上流传的参数量、MoE 专家数都是外部推测，不能写成“论文架构”。报告真正可讨论的是：",
                                 "可预测扩展、评测协议、污染检查、后训练对能力与校准的影响、安全管线。",
                                 "因此本套图解只画报告给出的信息；凡是网络内部结构，一律不画。"], 13.5, lh=1.55))

# ---------------- right: page budget + four objects ----------------
rx = lx + lw + 30
rw = W - 60 - rx
P.append(rect(rx, ly, rw, 300, "#FFFFFF", LINE, 1.4, 14))
P.append(text(rx + 22, ly + 32, "100 页 PDF 的篇幅去了哪里", 17, weight=700))
P.append(text(rx + 22, ly + 54, "arXiv v6：p1–14 正文，p15–23，p24–40，p41–100", 12.5, fill=MUTED))
parts = [("正文 §1–§7", 14, BLUE, "能力、扩展、限制、风险"),
         ("贡献者、参考文献", 9, FAINT, ""),
         ("附录 A–H", 17, BLUE_L, "考试方法、污染、多语言、示例"),
         ("System Card", 60, ORANGE, "风险、红队、缓解、部署")]
bx, bw = rx + 22, rw - 44
x = bx
for nm, pg, col, _ in parts:
    w = bw * pg / 100
    P.append(rect(x, ly + 72, w, 34, col, "#FFFFFF", 1.5, 3))
    x += w
for i, (nm, pg, col, d) in enumerate(parts):
    y = ly + 136 + i * 38
    P.append(rect(bx, y - 13, 16, 16, col, "none", 0, 3))
    P.append(text(bx + 26, y, f"{nm} ≈ {pg} 页", 14, weight=600))
    if d:
        P.append(text(bx + 230, y, d, 13, fill=MUTED))
P.append(text(bx, ly + 286, "重心是“能力证据 + 扩展方法 + 评测审计 + 部署安全”，不是网络结构与消融", 12.5, fill=INK, weight=600))

oy = ly + 318
P.append(rect(rx, oy, rw, 850 - oy, "#FFFFFF", LINE, 1.4, 14))
P.append(text(rx + 22, oy + 32, "四个对象不要混为一谈", 17, weight=700))
objs = [("GPT-4 基础模型", "next-token 预训练得到", BLUE, BLUE_LL),
        ("论文评测用的快照", "多选题多用 2023-03-01 快照；自由作答用 02-23；USABO 用 2022-12-16", ORANGE, ORANGE_LL),
        ("2023 年发布的产品", "+ 系统提示、分类器、监控、使用政策", ORANGE, ORANGE_LL),
        ("后续迭代", "GPT-4 Turbo、更新快照等：分数不能沿用", FAINT, PANEL)]
for i, (nm, d, col, fl) in enumerate(objs):
    y = oy + 52 + i * 78
    P.append(rect(rx + 22, y, rw - 44, 58, fl, col, 1.5, 8, dash="6 5" if col == FAINT else None))
    P.append(text(rx + 40, y + 24, nm, 15, weight=700, fill=INK if col == FAINT else col))
    P.append(text(rx + 40, y + 46, d, 12, fill=MUTED))
    if i < 3:
        P.append(arrow(rx + rw / 2, y + 60, rx + rw / 2, y + 76, INK, 1.6))

P.append(footer(1))
render("01-disclosure-boundary", "".join(P))
