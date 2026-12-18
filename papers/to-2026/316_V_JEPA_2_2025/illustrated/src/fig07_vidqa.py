"""07 · 视频问答（表 6、表 8）、前后脉络与局限"""
from lib import *

P = []
P.append(header("视频问答：没见过语言的视频编码器，接上 LLM 也能做到 8B 级最好",
                 "§7：LLaVA 式训练，编码器输出经 MLP 投影进 LLM；表 6 同一 LLM、同样数据只换编码器，表 8 用完整 8850 万条对齐数据",
                 7, "07 · 视频问答、脉络与局限"))
TOP = 176
bench = ["PerceptionTest", "MVP", "TempCompass", "TemporalBench", "TVBench", "TOMATO", "MVBench"]

# ---------------- table 6 ----------------
LW = 500
P.append(rect(60, TOP, LW, 330, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, TOP + 32, "① 只换编码器（表 6）", 16, weight=800))
P.append(text(80, TOP + 54, "Qwen2-7B、1800 万条数据、编码器冻结；7 项平均", 12.5, fill=MUTED))
enc = [("DINOv2 ViT-g", 45.7, False), ("SigLIP2 ViT-g", 48.1, False), ("PE ViT-G", 49.1, False), ("V-JEPA 2 ViT-g512", 52.3, True)]
for i, (m, v, ours) in enumerate(enc):
    y = TOP + 78 + i * 40
    P.append(text(80, y + 16, m, 13, weight=800 if ours else 400, fill=BLUE if ours else INK))
    P.append(rect(240, y + 3, (LW - 260) * (v - 40) / 14, 20, BLUE if ours else FAINT, "none", 0, 3))
    P.append(text(246 + (LW - 260) * (v - 40) / 14, y + 18, f"{v}", 12.5, weight=800 if ours else 500, fill=BLUE if ours else MUTED))
P.append(text(80, TOP + 252, wrap("7 项里 6 项最好，只有 PerceptionTest 略低（72.0 对 72.4）；涨得最多的是偏时间理解的 MVP、TemporalBench、TVBench。横轴从 40 起。", LW - 40, 12.5), 12.5, lh=1.45))

# ---------------- table 8 ----------------
MX = 60 + LW + 18
MW = 560
P.append(rect(MX, TOP, MW, 330, "#FFFFFF", LINE, 1.2, 12))
P.append(text(MX + 20, TOP + 32, "② 放大对齐数据后对比 PLM 8B（表 8）", 16, weight=800))
P.append(text(MX + 20, TOP + 54, "V-JEPA 2 ViT-g384 + Llama 3.1 8B 减去 PLM 8B", 12.5, fill=MUTED))
vj = [84.0, 44.5, 76.9, 36.7, 60.6, 40.3, 73.5]
plm = [82.7, 39.7, 72.7, 28.3, 63.5, 33.2, 77.1]
zx, sc = MX + 260, 22
for i, b in enumerate(bench):
    y = TOP + 76 + i * 30
    d = vj[i] - plm[i]
    P.append(text(MX + 20, y + 14, b, 12.5))
    if d >= 0:
        P.append(rect(zx, y + 2, d * sc, 16, BLUE, "none", 0, 2))
        P.append(text(zx + d * sc + 6, y + 15, f"+{d:.1f}", 12, fill=BLUE, weight=700))
    else:
        P.append(rect(zx + d * sc, y + 2, -d * sc, 16, ORANGE, "none", 0, 2))
        P.append(text(zx + d * sc - 6, y + 15, f"{d:.1f}", 12, fill=ORANGE, weight=700, anchor="end"))
P.append(line(zx, TOP + 72, zx, TOP + 76 + 7 * 30, INK, 1))
P.append(text(MX + 20, TOP + 300, wrap("平均 59.5 对 56.7。PerceptionTest 是测试集 SFT 后的数字，其他模型零样本；TVBench 上 InternVL-2.5（61.6）也比它高。", MW - 40, 12), 12, fill=MUTED, lh=1.4))

# ---------------- timeline ----------------
RX = MX + MW + 18
RW = W - 60 - RX
P.append(rect(RX, TOP, RW, 674, "#FFFFFF", LINE, 1.2, 12))
P.append(text(RX + 20, TOP + 32, "前后脉络（括号内为本仓库编号）", 16, weight=800))
tl = [("2022-06", "A Path Towards AMI（309）", "提出 JEPA，从观察学世界模型、用来规划", False),
      ("2023-01", "I-JEPA（310）", "图像上的 JEPA", False),
      ("2024-02", "V-JEPA（313）", "视频上的 JEPA；本文预训练目标的来源", False),
      ("2024-03", "Droid", "本文用的机器人数据", False),
      ("2025-01", "Cosmos", "视频生成世界模型；本文的对比方法", False),
      ("2025-02", "PLDM（315）", "潜空间动力学模型做规划", False),
      ("2025-06", "V-JEPA 2（316）", "放大预训练 + 动作条件预测器 + 规划", True),
      ("2025-11", "LeJEPA（318）", "用理论导出的正则代替 EMA、stop-grad", False),
      ("2026-03", "V-JEPA 2.1（322）", "视频自监督学稠密特征", False),
      ("2026-03", "LeWorldModel（321）", "从像素端到端训练 JEPA 世界模型", False)]
yy = TOP + 72
P.append(line(RX + 100, yy - 8, RX + 100, yy + 9 * 56 + 8, LINE, 1.6))
for d, nm, desc, hl in tl:
    P.append(text(RX + 20, yy + 5, d, 12, fill=MUTED, family=MONO))
    P.append(circle(RX + 100, yy, 6, BLUE if hl else "#FFFFFF", BLUE if hl else FAINT, 1.6))
    P.append(text(RX + 116, yy + 5, nm, 14, fill=BLUE if hl else INK, weight=800))
    P.append(text(RX + 116, yy + 25, wrap(desc, RW - 136, 12)[0], 12, fill=MUTED))
    yy += 56
P.append(text(RX + 20, TOP + 650, "第一次在真实机器人上走通“观察 → 世界模型 → 规划”", 12.5, fill=INK, weight=700))

# ---------------- limits ----------------
y2 = TOP + 348
BW = MX + MW - 60
P.append(rect(60, y2, BW, 326, PANEL, LINE, 1.2, 12))
P.append(text(80, y2 + 32, "局限", 16, weight=800))
lims = [("论文显示", "对相机位置敏感，要手动挑相机；长视野规划会累积误差，抓放靠人给的子目标图；目标只能是图片，不能用语言"),
        ("论文显示", "机器人每项 10 次试验、没有误差范围；外观类分类仍不如最好的图文模型；模型只放大到 1B"),
        ("论文显示", "内部数字有几处不一致：模型放大 +1.5 / +1.7；加速 8.4× / 最多 8×；图 5 图注的步数；“L1 球”与 13 cm"),
        ("我的判断", "官方 AC 配置用 8 帧（论文 16 帧）；预训练配置没有筛选后的 YT1B 和 ImageNet，完整复现论文编码器做不到"),
        ("我的判断", "Octo 一次前向出动作，V-JEPA 2-AC 每步搜索 16 秒，推理计算量不对等；任务都比较“贪心”，视野 1 就够")]
yy = y2 + 56
for t_, s in lims:
    P.append(chip(80, yy, 76, 26, t_, "#FFFFFF", LINE, MUTED, 11.5, 700))
    lines = wrap(s, BW - 140, 12.5)
    P.append(text(168, yy + 17, lines, 12.5, lh=1.35))
    yy += max(44, 17 * len(lines) + 20)
P.append(footer(7))
render("07-vidqa-and-legacy", "".join(P))
