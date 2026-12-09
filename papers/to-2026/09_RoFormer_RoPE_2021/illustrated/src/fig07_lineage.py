"""07 · 来龙去脉与局限：从正弦位置编码到 RoPE，再到 RoPE 上的长上下文扩展；论文自述的局限（§4.5.5）"""
from lib import *

GRAY = "#64748B"
P = []
P.append(header("来龙去脉：位置编码从“加”到“转”，再到在旋转上做长上下文",
                "灰 = 加法式前因；蓝 = RoPE 与后续采用（非论文内容）；橙 = 在 RoPE 频率上做文章的长上下文扩展（非论文内容）",
                7, "历史位置 · 论文之外 + §4.5.5"))

ty = 360
x0, x1 = 100, 1500
P.append(line(x0, ty, x1, ty, INK, 2.5))
years = [(2017, 110), (2018, 300), (2019, 490), (2020, 680), (2021, 870), (2022, 1060), (2023, 1250), (2024, 1440)]
for yv, x in years:
    P.append(circle(x, ty, 6, "#FFFFFF", INK, 2))
    P.append(text(x, ty + 34, str(yv), 15, weight=700, anchor="middle", family=MONO))

events = [
    (110, "up", "正弦位置编码", ["Vaswani 等", "加到词向量上"], GRAY),
    (300, "up", "Shaw 等", ["相对位置向量", "距离截断"], GRAY),
    (300, "down", "可学习绝对位置", ["BERT、GPT：", "一张最大长度的位置表"], GRAY),
    (490, "up", "Transformer-XL", ["展开 q^{T}k 四项", "换成相对位置"], GRAY),
    (680, "up", "T5 偏置", ["分桶的相对位置", "标量偏置"], GRAY),
    (680, "down", "DeBERTa", ["内容–位置解耦", "的相对注意力"], GRAY),
    (870, "up", "★ RoPE / RoFormer", ["2021-03 科学空间博客首发", "2021-04 arXiv v1"], BLUE),
    (870, "down", "GPT-J", ["开源模型较早采用", "RoPE"], BLUE),
    (1060, "up", "GPT-NeoX · PaLM", ["后续采用", "（非论文内容）"], BLUE),
    (1250, "up", "LLaMA 家族", ["之后多数开源 LLM", "默认使用 RoPE"], BLUE),
    (1250, "down", "PI · NTK-aware · YaRN", ["位置插值 / 改 base /", "分频段缩放 → 长上下文"], ORANGE),
    (1440, "up", "DeepSeek-V2 MLA", ["解耦 RoPE：位置走", "单独的小维度 key"], BLUE),
]
for x, pos, t, s, col in events:
    anc = "middle" if x < 1400 else "end"
    tx = x if x < 1400 else x + 60
    if pos == "up":
        P.append(line(x, ty - 8, x, ty - 60, col, 1.6, dash="4 3"))
        P.append(text(tx, ty - 136, t, 17, weight=800, anchor=anc, fill=col))
        P.append(text(tx, ty - 108, s, 12.5, anchor=anc, fill=MUTED, lh=1.45))
    else:
        P.append(line(x, ty + 46, x, ty + 74, col, 1.6, dash="4 3"))
        P.append(text(tx, ty + 100, t, 17, weight=800, anchor=anc, fill=col))
        P.append(text(tx, ty + 126, s, 12.5, anchor=anc, fill=MUTED, lh=1.45))

# ---------- bottom left: why it spread ----------
by = 578
P.append(rect(60, by, 720, 266, "#FFFFFF", LINE, 1.2, 12))
P.append(text(84, by + 34, "为什么容易被采用（读后的判断，不是论文结论）", 16, weight=700))
P.append(text(84, by + 70, ["· 接口极小：只在 q、k 上乘 cos / sin，不加参数，不改 v、softmax 和 mask。",
                            "· 没有位置表：任意位置都能算出转角，能自然配合 KV Cache 逐 token 解码。",
                            "· 易进高性能内核：逐元素运算，可以和投影、FlashAttention 融合。",
                            "· 留了“旋钮”：base 和频率可以改，长上下文扩展大多就在这里动手。",
                            "· 但“能算任意位置”≠“能外推到任意长度”：超出训练长度仍需插值或继续训练。"], 14, lh=1.75))

# ---------- bottom right: limitations ----------
rx = 800
P.append(rect(rx, by, W - 60 - rx, 266, ORANGE_LL, ORANGE, 1.2, 12))
P.append(text(rx + 22, by + 34, "论文自述的局限（§4.5.5）", 16, weight=700, fill=ORANGE))
lims = [("1", "收敛更快，没有解释", ["相对位置被写成二维子空间的旋转，但为什么比", "其他位置编码收敛更快，缺少透彻的解释。"]),
        ("2", "长文本更好，没有解释", ["远程衰减性质与已有位置编码相近，", "为什么长文本表现更好，尚无可靠解释。"]),
        ("3", "需要预训练资源", ["RoFormer 建立在 Transformer 之上，", "预训练需要相应的硬件。"])]
for i, (n, t, ls) in enumerate(lims):
    y = by + 76 + i * 64
    P.append(step_badge(rx + 38, y - 5, n, ORANGE, 12))
    P.append(text(rx + 60, y, t, 14.5, weight=800))
    P.append(text(rx + 260, y, ls, 13, lh=1.5))
P.append(footer(7))
render("07-lineage", "".join(P))
