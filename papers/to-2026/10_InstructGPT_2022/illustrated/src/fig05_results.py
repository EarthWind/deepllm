"""05 · 关键结果（Figure 1 读图近似；其余为正文数字）"""
from lib import *

P = []
P.append(header("关键结果：一步比一步更受偏好，但不是处处都赢",
                "左：Figure 1 的偏好曲线（读图近似值）；右：正文给出的数字；下：没变好、变差的部分（Section 4）", 5, "关键结果"))
P.append(legend(W - 60, 62, ("pol", "base")))
P.append(panel(60, 172, 740, 420, "对 175B SFT 的胜率（Figure 1，读图近似）", 1))
px, py, pw, ph = 130, 226, 500, 300
for t in (0.2, 0.4, 0.5, 0.6):
    y = py + ph - ph * t / 0.75
    P.append(line(px, y, px + pw, y, LINE if t == .5 else "#EEF2F7", 1.4 if t == .5 else 1, dash="5 4" if t == .5 else None))
    P.append(text(px - 10, y + 5, f"{t}", 12, fill=MUTED, anchor="end"))
P.append(line(px, py + ph, px + pw, py + ph, INK, 1.2))
xs = [px + 40, px + 190, px + 470]
for x, n in zip(xs, ("1.3B", "6B", "175B")):
    P.append(text(x, py + ph + 24, n, 14, weight=700, anchor="middle"))
curves = [("PPO-ptx", [.53, .555, .66], POL, 3.4, None, 0), ("PPO", [.525, .575, .625], "#60A5FA", 2.4, None, 6), ("SFT", [.35, .405, .50], "#60A5FA", 2.4, "6 4", 0),
          ("GPT-3 + few-shot 提示", [.23, .265, .41], MUTED, 2.4, None, 0), ("GPT-3", [.14, .19, .24], MUTED, 2.4, "6 4", 0)]
for n, v, col, sw, dash, dy in curves:
    pts = [(x, py + ph - ph * a / 0.75) for x, a in zip(xs, v)]
    P.append(path("M" + " L".join(f"{a:.0f},{b:.0f}" for a, b in pts), col, sw, dash=dash))
    for a, b in pts:
        P.append(circle(a, b, 5, col, col))
    P.append(text(px + pw - 14, pts[-1][1] + 5 + dy, n, 13, fill=col if col != "#60A5FA" else POL, weight=700))
a, b = xs[0], py + ph - ph * .53 / .75
P.append(circle(a, b, 11, "none", INK, 1.6))
P.append(circle(xs[2], py + ph - ph * .24 / .75, 11, "none", INK, 1.6))
P.append(text(84, 578, "两个圈：1.3B PPO-ptx（约 0.53）高于 175B GPT-3（约 0.24）。两者各自与 175B SFT 比较。", 13, fill=MUTED))

P.append(panel(820, 172, 720, 420, "正文里的硬数字", 2))
rows = [("175B 直接对比 GPT-3", "85 ± 3%", "偏好 InstructGPT 的比例"), ("对 GPT-3 + few-shot 提示", "71 ± 4%", "提示工程补不回来"),
        ("对 FLAN / T0 微调的 175B", "78 / 79 ± 4%", "公共 NLP 指令数据不像真实用法"), ("闭域任务幻觉率", "41% → 21%", "摘要、闭域问答里编造内容的比例"),
        ("按要求“礼貌”时的毒性输出", "约少 25%", "不加这句要求，优势消失"), ("算力（PF-days）", "60 vs 3,640", "PPO-ptx 175B 与 GPT-3 预训练；SFT 只要 4.9")]
for i, (k, v, s) in enumerate(rows):
    y = 222 + i * 60
    P.append(text(844, y + 24, k, 15, weight=700))
    P.append(text(844, y + 46, s, 13, fill=MUTED))
    P.append(text(1516, y + 36, v, 24, weight=800, fill=POL, anchor="end"))
    if i:
        P.append(line(844, y - 2, 1516, y - 2, "#EEF2F7", 1))

y2 = 612
cards = [("SFT 的幻觉反而最少", ["Figure 4 里 SFT 的幻觉率（约 8%）", "低于 PPO 和 PPO-ptx；", "但它更少遵守约束、更不受偏好"]),
         ("偏见没有改善", ["Winogender、CrowS-Pairs 上", "与 GPT-3 相近；被要求“礼貌”时", "PPO-ptx 的熵更低，偏见更高"]),
         ("更听话，也更听坏话", ["要求它尽量冒犯时（175B）：", "GPT-3 毒性 0.285", "PPO-ptx 毒性 0.400（Table 14）"]),
         ("真实性：1.3B 是例外", ["TruthfulQA 人工评测多数规模提升，", "1.3B PPO-ptx 略差于 GPT-3；", "自动指标会高估提升幅度"])]
for i, (t, ls) in enumerate(cards):
    x = 60 + i * 375
    P.append(rect(x, y2, 355, 170, "#FFFFFF", LINE, 1.2, 12))
    P.append(text(x + 22, y2 + 38, t, 17, weight=800))
    P.append(text(x + 22, y2 + 76, ls, 15, lh=1.75))
P.append(text(60, y2 + 208, "这些偏好只在论文的 API prompt 分布和标注规范下成立，不等于 1.3B 在知识、推理和公共基准上全面超过 175B。", 15, weight=700))
P.append(footer(5))
render("05-key-results", "".join(P))
