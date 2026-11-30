"""04 · PPO-ptx 目标函数：三股力（Eq. 2；Appendix C.4, E.6, E.7）"""
from lib import *

P = []
P.append(header("PPO-ptx：追高分，但别走远，也别忘本",
                "目标函数由三项组成：奖励、KL 惩罚、预训练似然（Section 3.5, Eq. 2；Appendix C.4, E.6, E.7, E.11）", 4, "PPO-ptx"))
P.append(legend(W - 60, 62))

P.append(panel(60, 172, 1480, 176, "目标函数（Eq. 2）", 1))
terms = [(84, 330, HF, HF_LL, "r(x, y)", "追高分", "奖励模型给整段回答打分"),
         (500, 480, POL, POL_LL, "β · log[ π(y|x) / π^{SFT}(y|x) ]", "别走远", "每个 token 上惩罚偏离 SFT；β = 0.02"),
         (1066, 450, MUTED, PANEL2, "γ · log π(x_{pretrain})", "别忘本", "预训练文本的似然；γ = 27.8")]
for i, (x, w, col, fill, f, t, s) in enumerate(terms):
    P.append(rect(x, 226, w, 104, fill, col, 1.6, 10))
    P.append(ctext(x + w / 2, 256, f, 22, family=MATH, fill=INK if col == MUTED else col, weight=700))
    P.append(ctext(x + w / 2, 290, t, 16, weight=800))
    P.append(ctext(x + w / 2, 315, s, 13, fill=MUTED))
P.append(ctext(457, 276, "−", 30, weight=700))
P.append(ctext(1023, 276, "+", 30, weight=700))

y1 = 368
P.append(panel(60, y1, 800, 300, "一次更新里，谁在干什么", 2))
P.append(box(84, y1 + 104, 120, 70, "prompt x", 16, PANEL2, MUTED, 1.4, sub="来自用户", sub_size=13))
P.append(arrow(208, y1 + 139, 250, y1 + 139, INK, 1.8))
P.append(box(256, y1 + 92, 170, 94, "策略 π", 20, POL_LL, POL, 2.2, color=POL, sub="更新 · 生成回答 y", sub_size=13))
P.append(arrow(430, y1 + 120, 506, y1 + 84, INK, 1.8))
P.append(arrow(430, y1 + 139, 506, y1 + 156, INK, 1.8))
P.append(arrow(430, y1 + 158, 506, y1 + 232, INK, 1.8))
for i, (a, s, col, fill) in enumerate([("奖励模型 6B", "冻结 · 终局分数", HF, HF_LL), ("参照 SFT", "冻结 · 逐 token KL", POL, "#FFFFFF"),
                                       ("价值模型 6B", "更新 · 估计预期回报，从 RM 初始化", HF, "#FFFFFF")]):
    P.append(box(512, y1 + 52 + i * 78, 250, 64, a, 16, fill, col, 1.5, color=col, sub=s, sub_size=12, dash="5 3" if i == 1 else None))
P.append(poly_arrow([(764, y1 + 84), (806, y1 + 84), (806, y1 + 280), (341, y1 + 280), (341, y1 + 190)], INK, 1.8))
P.append(text(354, y1 + 246, ["优势 A", "PPO 更新 (clip 0.2)"], 13, weight=700, lh=1.5))
P.append(text(84, y1 + 222, ["环境是 bandit：", "一问一答就结束"], 13, fill=MUTED, lh=1.5))

P.append(panel(880, y1, 660, 300, "为什么非要预训练那一项（1.3B 消融，Appendix E.6）", 3))
for i, (t, col, fill, ls) in enumerate([
    ("只加大 KL 系数 β", MUTED, PANEL2, ["加到 2.0（默认值的 100 倍）", "SQuADv2 / DROP 仍恢复不了", "验证奖励大幅下降"]),
    ("混入预训练梯度 γ", POL, POL_LL, ["γ ≥ 20 时退化可以恢复", "验证奖励只小幅下降", "27.8 在三种规模上都好用"])]):
    x = 904 + i * 312
    P.append(rect(x, y1 + 58, 298, 136, fill, col, 1.4, 10))
    P.append(text(x + 18, y1 + 90, t, 16, weight=800, fill=INK if col == MUTED else POL))
    P.append(text(x + 18, y1 + 122, ["· " + s for s in ls], 14, lh=1.75))
P.append(text(904, y1 + 226, ["直觉：KL 只说“别离 SFT 太远”，没告诉模型哪些能力要保住；",
                             "预训练文本直接给出那些能力的梯度。",
                             "代价：训练时间约翻倍（预训练样本数 = 8 × RL episodes）"], 14, lh=1.65))

y2 = 688
P.append(panel(60, y2, 800, 154, "能力回退与恢复（Table 14，175B，few-shot）", 4))
hdr = [("", 84), ("GPT-3", 300), ("PPO", 440), ("PPO-ptx", 580), ("结论", 700)]
for t, x in hdr:
    P.append(text(x, y2 + 62, t, 13, weight=700, fill=MUTED))
for i, (n, a, b_, c, d) in enumerate([("SQuADv2 · F1", "69.75", "51.95", "69.93", "追平"), ("DROP · F1", "35.27", "27.78", "33.34", "仍略低"),
                                     ("法 → 英 · BLEU", "39.93", "26.58", "36.76", "仍低 3 分")]):
    y = y2 + 88 + i * 25
    for (t, x), v, col in zip(hdr, (n, a, b_, c, d), (INK, MUTED, "#60A5FA", POL, INK)):
        P.append(text(x, y, v, 14, fill=col, weight=700 if x in (84, 580) else 500))
P.append(panel(880, y2, 660, 154, "两个约束不是一回事"))
P.append(text(904, y2 + 70, ["**PPO clip**：限制这一步更新离“采样时的旧策略”多远",
                            "**KL 惩罚**：限制整个训练离“SFT 模型”多远",
                            "β 取 0 或 2 都不好，最佳约 0.01–0.02（按人工 Likert 评分，E.7）"], 14, lh=1.85))
P.append(footer(4))
render("04-ppo-ptx", "".join(P))
