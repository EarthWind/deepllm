"""03 · 预训练的两个发现：代码先行有用（表 6、7），arXiv 没用（表 8、9）"""
from lib import *

P = []
P.append(header("预训练里的两个发现：先学代码对数学有帮助，arXiv 论文却没有",
                "§5.1，全部是 DeepSeek-LLM 1.3B 的控制实验（arXiv 一项另有 7B）。本节的 DeepSeekMath Corpus 指第 2 轮采集得到的 89B token 版本。蓝 = 本文采用的做法；灰 = 对照",
                3, "发现 · §5.1"))

ty = 176
lw = 960
P.append(card(60, ty, lw, 684, "代码训练对数学推理的影响（表 6、表 7）", "四种设置，数学阶段都是 150B token；“代码 → 数学”是 DeepSeekMath 的实际做法"))
settings = [
    ("通用 400B → 数学 150B", "两阶段", 19.1, 14.4, 14.3, 6.7, 12.8, 13.2, FAINT),
    ("代码 400B → 数学 150B", "两阶段", 21.9, 15.3, 17.4, 9.4, 12.2, 17.0, BLUE),
    ("只训数学 150B", "一阶段", 20.5, 13.1, 11.4, 6.5, 11.6, 13.2, FAINT),
    ("代码 400B + 数学 150B 混训", "一阶段", 17.6, 12.1, 19.7, 13.5, 29.3, 39.4, mix(BLUE, "#FFFFFF", 0.45)),
]
groups = [("不用工具（少样本 CoT）", [("GSM8K", 0, 25), ("MATH", 1, 18)]),
          ("用 Python（少样本 PoT）", [("GSM8K+Py", 2, 25), ("MATH+Py", 3, 18)]),
          ("代码能力（表 7）", [("HumanEval", 4, 45), ("MBPP", 5, 45)])]
gy = ty + 92
P.append(text(84, gy + 4, "训练设置", 13.5, weight=700, fill=MUTED))
for k, s in enumerate(settings):
    y = gy + 26 + k * 34
    P.append(rect(76, y - 4, 20, 20, s[8], "none", 0, 4))
    P.append(text(106, y + 12, s[0], 14, weight=700 if s[8] == BLUE else 500, fill=BLUE if s[8] == BLUE else INK))
    P.append(text(400, y + 12, s[1], 12.5, fill=MUTED))
# bar groups
for g, (gname, metrics) in enumerate(groups):
    x0 = 84 + g * 300
    y0 = gy + 180
    P.append(text(x0, y0, gname, 15, weight=800))
    for m, (mname, idx, mx) in enumerate(metrics):
        x = x0 + m * 140
        base_y = y0 + 240
        P.append(text(x + 52, base_y + 22, mname, 13, anchor="middle", weight=600))
        P.append(line(x, base_y, x + 110, base_y, LINE, 1.2))
        for k, s in enumerate(settings):
            v = s[2 + idx]
            hh = v / mx * 190
            bx = x + 4 + k * 26
            P.append(rect(bx, base_y - hh, 22, hh, s[8], "none", 0, 2))
            P.append(text(bx + 11, base_y - hh - 6, f"{v:.1f}", 10.5, anchor="middle", fill=BLUE if s[8] == BLUE else MUTED, weight=600))
P.append(rect(84, ty + 572, lw - 48, 96, PANEL, LINE, 1.2, 10))
P.append(text(104, ty + 600, [
    "· 先学代码再学数学：不用工具的 GSM8K / MATH 最好（21.9 / 15.3），用 Python 也明显好于“通用 → 数学”。",
    "· 但两阶段会**遗忘代码**：HumanEval / MBPP 从代码阶段的 25.0 / 40.0 掉到 12.2 / 17.0。",
    "· 混训保住了代码（29.3 / 39.4），工具数学最好，却伤了无工具数学；论文猜是 1.3B 容量不够同时吸收两种数据。"], 13.5, lh=1.6))

# right: arXiv
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(card(rx, ty, rw, 684, "arXiv 论文没带来提升（表 8、9）", "现成的两份 arXiv 语料，单独做数学训练"))
P.append(text(rx + 20, ty + 92, wrap("MathPile：8.9B token，85% 以上是 arXiv 论文。ArXiv-RedPajama：28.0B token，全部 arXiv LaTeX 去掉导言、注释、宏和参考文献。", rw - 40, 13), 13, lh=1.5, fill=MUTED))
P.append(text(rx + 20, ty + 176, "DeepSeek-Coder-Base-v1.5 7B，各训 40B token", 14, weight=700))
arx = [("GSM8K", 29.0, 23.6, 28.1, 35), ("MATH", 12.5, 11.5, 11.1, 15), ("miniF2F-test", 21.7, 16.4, 11.9, 25)]
for i, (m, a, b, c, mx) in enumerate(arx):
    y = ty + 206 + i * 116
    P.append(text(rx + 20, y + 14, m, 14, weight=700))
    for j, (lab, v, col) in enumerate([("不做数学训练", a, INK), ("+ MathPile", b, FAINT), ("+ ArXiv-RedPajama", c, FAINT)]):
        yy = y + 24 + j * 26
        P.append(text(rx + 20, yy + 14, lab, 12.5, fill=MUTED))
        P.append(hbar(rx + 160, yy + 2, rw - 240, 17, v / mx, col, f"{v}", 12.5, lcolor=col if col == INK else MUTED))
P.append(rect(rx + 20, ty + 566, rw - 40, 102, "#FFFFFF", LINE, 1.2, 10, dash="5 4"))
P.append(text(rx + 36, ty + 592, wrap("作者自己的保留：没测定理非形式化等任务、没测与其他数据混合、没测更大模型。最终 500B 配比里仍有 10% arXiv。", rw - 72, 13), 13, lh=1.5))

P.append(footer(3))
render("03-code-and-arxiv", "".join(P))
