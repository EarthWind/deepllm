"""07 · 来龙去脉：从 GLU（2016）到现代 LLM 的标配 FFN"""
from lib import *

P = []
P.append(header("来龙去脉：一篇 5 页的论文，成了现代 LLM 的默认 FFN",
                "灰 = 前因；蓝 = 门控 FFN 的采用；橙 = 激活函数本身。论文之后的采用情况为背景知识，非论文内容",
                7, "历史位置 · 论文之外"))

# timeline
ty = 330
x0, x1 = 100, 1500
P.append(line(x0, ty, x1, ty, INK, 2.5))
years = [(2016, 100), (2017, 300), (2019, 500), (2020, 700), (2021, 900), (2022, 1080), (2023, 1260), (2024, 1440)]
for yv, x in years:
    P.append(circle(x, ty, 6, "#FFFFFF", INK, 2))
    P.append(text(x, ty + 34, str(yv), 15, weight=700, anchor="middle", family=MONO))

events = [
    (100, "up", "GLU", ["Dauphin 等", "门控卷积语言模型"], "#64748B"),
    (100, "down", "GELU", "Hendrycks & Gimpel", ORANGE),
    (300, "up", "Swish", ["Ramachandran 等", "搜索出的激活函数"], ORANGE),
    (500, "up", "T5", ["Raffel 等", "本文的实验平台"], "#64748B"),
    (700, "up", "★ 本文", ["GLU Variants", "把门控放进 FFN"], BLUE),
    (700, "down", "T5.1.1 / mT5", "FFN 改用 GEGLU", BLUE),
    (900, "up", "Narang 等", ["几十种改动的迁移性", "GLU 变体属少数能迁移的"], BLUE),
    (1080, "down", "PaLM", "SwiGLU", BLUE),
    (1260, "up", "LLaMA", ["SwiGLU", "d_{ff} ≈ (2/3)·4d"], BLUE),
    (1440, "down", "Gemma / Mistral / Qwen / DeepSeek", "GeGLU / SwiGLU", BLUE),
]
for x, pos, t, s, col in events:
    if pos == "up":
        yb = ty - 150 if x not in (100,) else ty - 150
        P.append(line(x, ty - 8, x, ty - 60, col, 1.6, dash="4 3"))
        P.append(text(x, ty - 124, t, 17, weight=800, anchor="middle", fill=col))
        P.append(text(x, ty - 98, s, 12.5, anchor="middle", fill=MUTED, lh=1.45))
    else:
        P.append(line(x, ty + 46, x, ty + 74, col, 1.6, dash="4 3"))
        P.append(text(x, ty + 100, t, 17, weight=800, anchor="middle" if x < 1400 else "end", fill=col))
        P.append(text(x, ty + 126, s, 12.5, anchor="middle" if x < 1400 else "end", fill=MUTED))

# modern block
bx, by = 60, 500
P.append(rect(bx, by, 700, 200, "#FFFFFF", LINE, 1.2, 12))
P.append(text(bx + 22, by + 34, "现代 decoder 块的三件套（2023 年后的常见组合）", 16, weight=700))
items = [("Pre-Norm + RMSNorm", "稳定训练", "#64748B"), ("RoPE", "位置编码", "#64748B"), ("SwiGLU FFN", "本文", BLUE)]
for i, (a, b, col) in enumerate(items):
    x = bx + 22 + i * 224
    P.append(rect(x, by + 62, 208, 100, BLUE_LL if col == BLUE else PANEL, col, 1.6 if col == BLUE else 1.1, 10))
    P.append(ctext(x + 104, by + 102, a, 17, weight=800, fill=col if col == BLUE else INK))
    P.append(ctext(x + 104, by + 132, b, 13, fill=MUTED))
P.append(text(bx + 22, by + 186, "本系列另有 Pre-LN（98）、RoPE 等篇目", 12.5, fill=MUTED))

rx = 780
P.append(rect(rx, by, W - 60 - rx, 200, PANEL, LINE, 1.2, 12))
P.append(text(rx + 22, by + 34, "为什么被广泛采用（读后的判断，不是论文结论）", 16, weight=700))
P.append(text(rx + 22, by + 66, ["· 改动极小：多一个矩阵、改一行前向，参数和 FLOPs 不变。",
                                 "· 收益稳定：表 1 的差距远大于运行噪声，后续独立复现也能迁移。",
                                 "· 不引入新超参数：论文沿用 T5 的全部训练设置，没有为门控单独调参。",
                                 "· 延续到 MoE：DeepSeek、Mixtral 等 MoE 模型里，每个专家本身也是一个 SwiGLU FFN。"], 14, lh=1.65))

by2 = 718
P.append(rect(60, by2, W - 120, 120, BLUE_LL, BLUE, 1.2, 12))
P.append(text(84, by2 + 34, "论文结尾的那句话", 15.5, weight=700, fill=BLUE))
P.append(text(84, by2 + 66, ["“我们无法解释这些架构为什么有效；我们把它们的成功，和其他一切一样，归功于神的眷顾（divine benevolence）。”",
                             "—— 没有理论，只有干净的对照实验：这正是它能被放心照搬的原因。"], 14.5, lh=1.65))
P.append(footer(7))
render("07-lineage", "".join(P))
