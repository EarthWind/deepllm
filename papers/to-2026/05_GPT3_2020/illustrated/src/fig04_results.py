"""04 · 关键结果：few-shot GPT-3 与微调 SOTA 的距离，强项和弱项各一栏（Table 3.2–3.8）"""
from lib import *

P = []
P.append(header("关键结果：一份参数、不做微调，有的追平 SOTA，有的接近瞎猜",
                "蓝点 = GPT-3 175B few-shot；灰点 = 该任务微调过的最好模型（论文表中的 SOTA）。分数都换算到 0–100 的同一把尺子上",
                4, "关键结果"))
P.append(legend(W - 60, 62, ("lm", "base")))


def panel(x, y, w, h, title, sub, rows):
    out = [rect(x, y, w, h, "#FFFFFF", LINE, 1.2, 12), text(x + 24, y + 36, title, 17, weight=700),
           text(x + 24, y + 60, sub, 13, fill=MUTED)]
    tx, tw = x + 250, w - 430
    for t in (0, 25, 50, 75, 100):
        xx = tx + tw * t / 100
        out.append(line(xx, y + 84, xx, y + h - 34, "#EEF2F7", 1))
        out.append(text(xx, y + h - 14, str(t), 11, fill=MUTED, anchor="middle"))
    for i, (name, metric, g, s, mark) in enumerate(rows):
        yy = y + 106 + i * 50
        out.append(text(x + 24, yy + 4, name, 14, weight=700))
        out.append(text(x + 24, yy + 22, metric, 11, fill=MUTED))
        gx, sx_ = tx + tw * g / 100, tx + tw * s / 100
        out.append(line(min(gx, sx_), yy, max(gx, sx_), yy, LINE, 4))
        out.append(circle(sx_, yy, 7, "#FFFFFF", MUTED, 2.5))
        out.append(circle(gx, yy, 7, BLUE, BLUE, 1))
        out.append(text(x + w - 24, yy + 5, f"{g:g} / {s:g}", 13, anchor="end", weight=700, fill=INK))
        if mark:
            out.append(text(x + w - 24, yy + 22, mark, 11, anchor="end", fill=MUTED))
    return "".join(out)


strong = [("LAMBADA", "补全最后一个词 · 准确率", 86.4, 68.0, "超过 SOTA 18 个点"),
          ("TriviaQA", "闭卷问答 · 准确率", 71.2, 68.0, "SOTA 为检索 + 微调（RAG）"),
          ("PIQA*", "物理常识 · 准确率", 82.8, 79.4, "* 可能有数据污染"),
          ("COPA", "因果推理 · 准确率", 92.0, 94.8, "SuperGLUE 子任务"),
          ("ReCoRD", "完形阅读 · 准确率", 90.2, 92.5, "SuperGLUE 子任务"),
          ("CoQA", "对话式阅读理解 · F1", 85.0, 90.7, "zero-shot 已有 81.5"),
          ("De→En", "翻译 · BLEU", 40.6, 40.2, "论文自己存疑该 SOTA")]
weak = [("WiC", "同一个词两句里同义吗 · 准确率", 49.4, 76.1, "≈ 随机（50）"),
        ("RTE", "句子蕴含 · 准确率", 69.0, 92.5, "≈ 微调的 BERT-Large"),
        ("QuAC", "对话阅读理解 · F1", 44.3, 74.4, "比 ELMo 基线还低 13 F1"),
        ("RACE-h", "高中英语阅读 · 准确率", 46.8, 90.0, "落后 SOTA 约 45%"),
        ("ARC-Challenge", "小学到初中科学题 · 准确率", 51.5, 78.5, "UnifiedQA 领先 27%"),
        ("Natural Questions", "闭卷问答 · 准确率", 29.9, 44.5, "细粒度维基知识"),
        ("En→Ro", "翻译 · BLEU", 21.0, 38.5, "英文为主的 BPE 拖后腿")]
P.append(panel(60, 172, 730, 470, "强项：接近或超过微调 SOTA", "GPT-3 / SOTA", strong))
P.append(panel(810, 172, 730, 470, "弱项：离 SOTA 很远", "GPT-3 / SOTA", weak))

# ======================= bottom: SuperGLUE + pattern =======================
y3, h3 = 660, 182
P.append(rect(60, y3, 730, h3, "#FFFFFF", LINE, 1.2, 12))
P.append(text(84, y3 + 34, "SuperGLUE 总分（Table 3.8，测试集，每个任务 32 个示例）", 16, weight=700))
sg = [("微调 SOTA", 89.0, MUTED, PANEL2), ("GPT-3 few-shot", 71.8, BLUE, BLUE_L), ("微调 BERT-Large", 69.0, MUTED, PANEL2)]
for i, (n, v, col, fill) in enumerate(sg):
    yy = y3 + 48 + i * 34
    P.append(text(84, yy + 19, n, 14, weight=700, fill=BLUE if col == BLUE else INK))
    P.append(rect(240, yy + 4, 440 * v / 100, 22, fill, col, 1.2, 4))
    P.append(text(240 + 440 * v / 100 + 8, yy + 20, f"{v}", 13, weight=700))
P.append(text(84, y3 + 164, "每个任务给不到 8 个示例，就超过了用 12.5 万条标注微调的 BERT-Large（Figure 3.8）", 12, fill=MUTED))

P.append(rect(810, y3, 730, h3, "#FFFFFF", LINE, 1.2, 12))
P.append(text(834, y3 + 34, "弱项有共同点", 16, weight=700))
P.append(text(834, y3 + 68, ["**比较两段文字**：WiC、RTE、CB、ANLI 都要判断两句话的关系；",
                             "**读长文、答短答案**：RACE、QuAC 要反复读一大段再给一个选项。",
                             "作者的解释：GPT-3 只能从左往右看，这类任务往往更需要双向结构；",
                             "比 GPT-3 小的模型在 ANLI 上全部接近随机（约 33%）。"], 14, lh=1.65))

P.append(footer(4))
render("04-key-results", "".join(P))
