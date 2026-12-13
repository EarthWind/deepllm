"""07 · 训练与结果：预训练设置（§4.2.2）、Base 对比（表 1、图 6）、后训练（§5.1）、表 3 节选、推理强度（图 9）、局限（§6）"""
from lib import *

P = []
P.append(header("训练与结果：更小的激活、更小的 KV，Base 追平 V4-Pro，Agent 任务追上闭源前沿",
                "橙 = 训练与后训练；蓝 = V4.1-Flash 的数值；灰 = 对照模型。分数均为论文报告（多数为论文自测），未经第三方复核",
                7, "结果 · §4 · §5 · 表 1 · 表 3 · 图 6 · 图 9 · §6"))

# ---------------- ① pretraining ----------------
P.append(rect(60, 172, 500, 300, "#FFFFFF", ORANGE, 1.4, 12))
P.append(text(82, 204, "① 预训练（§4.2.2）", 16, weight=800, fill=ORANGE))
px, py, pw, ph = 96, 236, 430, 100
Xt = lambda t: px + pw * t / 45
Yl = lambda lr: py + ph - ph * lr / 2.6e-4
pts = [(0, 0), (0.4, 2.6e-4), (28, 2.6e-4)]
for k in range(1, 25):
    t = 28 + 12 * k / 24
    lr = 2.6e-5 + (2.6e-4 - 2.6e-5) * 0.5 * (1 + math.cos(math.pi * k / 24))
    pts.append((t, lr))
pts += [(45, 2.6e-5)]
P.append(path("M" + " L".join(f"{Xt(t):.1f},{Yl(l):.1f}" for t, l in pts), ORANGE, 2.4))
P.append(line(px, py + ph, px + pw, py + ph, MUTED, 1.1))
for t in (0, 28, 34, 40, 45):
    P.append(text(Xt(t), py + ph + 16, f"{t}T", 11, fill=MUTED, anchor="middle"))
P.append(line(Xt(34), py - 4, Xt(34), py + ph, BLUE, 1.4, dash="4 3"))
P.append(text(Xt(34) - 6, py + 62, "34T：64K → 1M", 11.5, fill=BLUE, weight=700, anchor="end"))
P.append(text(px + 4, py - 6, "学习率 2.6e-4", 11.5, fill=ORANGE, weight=700))
P.append(text(Xt(45), Yl(2.6e-5) - 8, "2.6e-5", 11.5, fill=ORANGE, weight=700, anchor="end"))
facts = ["45T token 多模态语料，文本 : 多模态 = 7 : 1；全程无不稳定",
         "batch 固定 1.006 亿 token；前 2000 步线性 warmup",
         "从头就用稀疏注意力、64K 序列，没有 dense 预热阶段",
         "视觉编码器先冻结，到学习率衰减时再解冻、小学习率联合训"]
for j, s_ in enumerate(facts):
    P.append(text(82, 380 + j * 24, s_, 12.5))

# ---------------- ② base results ----------------
P.append(rect(580, 172, 500, 300, "#FFFFFF", LINE, 1.2, 12))
P.append(text(602, 204, "② Base 模型（表 1 节选、图 6）", 16, weight=800))
hdr = ["", "V4-Flash", "V4-Pro", "V4.1-Flash"]
rows = [("激活 / 骨干", "13B / 284B", "49B / 1.6T", "8B·16B / 552B"),
        ("MMLU-Pro", "68.3", "73.5", "74.1"),
        ("SimpleQA-Verified", "30.1", "55.2", "42.3"),
        ("HumanEval", "69.5", "76.8", "79.4"),
        ("MATH", "57.4", "64.5", "61.1"),
        ("LongBench-V2", "44.7", "51.5", "45.2")]
cols = [602, 790, 880, 980]
for j, h_ in enumerate(hdr):
    P.append(text(cols[j], 234, h_, 12, weight=800, fill=BLUE if j == 3 else MUTED))
for i, r_ in enumerate(rows):
    y = 260 + i * 25
    for j, c in enumerate(r_):
        P.append(text(cols[j], y, c, 12.5, weight=800 if j == 3 else (700 if j == 0 else 400),
                      fill=BLUE if j == 3 else INK))
P.append(text(602, 418, "内部留出集 BPB（越低越好，图 6）：V4-Flash / V4-Pro / V4.1-Flash", 12, weight=700))
P.append(text(602, 440, "内部文档 0.617 / 0.590 / 0.564 · 内部代码 0.156 / 0.149 / 0.144", 12, fill=INK))
P.append(text(602, 460, "学术材料 0.493 / 0.468 / 0.431：三项都是 V4.1-Flash 最低", 12, fill=INK))

# ---------------- ③ post-training ----------------
P.append(rect(1100, 172, 440, 300, ORANGE_LL, ORANGE, 1.4, 12))
P.append(text(1122, 204, "③ 后训练：算法不变，全押数据（§5）", 16, weight=800, fill=ORANGE))
steps = ["SFT", "异步 RL", "全词表 OPD"]
for j, s_ in enumerate(steps):
    x = 1122 + j * 136
    P.append(box(x, 222, 118, 40, s_, 13.5, fill="#FFFFFF", stroke=ORANGE, color=ORANGE, weight=800))
    if j < 2:
        P.append(arrow(x + 118, 242, x + 136, 242, ORANGE, 1.4))
pt = ["任务 = (问题, 环境, 验证系统)；用难度与正确性当奖励",
      "  训练模型自己造任务；多智能体搭建、自测、质检代码环境",
      "RL 同时扩算力与 scaffold 数（Claude Code、OpenCode 等）",
      "  多次 RL 之间用模型合并重新初始化",
      "最后一步 OPD 用 40 多个教师，全词表 logit",
      "DSec 沙箱：数百万并发实例，单节点 2,500+ 容器",
      "推理强度 b ∈ 1..100：惩罚系数 k(b) = k_{0}·exp(−(b − b_{min})/τ)",
      "  API：low / high / max = 50 / 75 / 100"]
for j, s_ in enumerate(pt):
    P.append(text(1122, 288 + j * 23, s_, 12, fill=MUTED if s_.startswith("  ") else INK))

# ---------------- ④ table 3 ----------------
P.append(rect(60, 488, 700, 300, "#FFFFFF", LINE, 1.2, 12))
P.append(text(82, 520, "④ 后训练模型（表 3 节选，均为 Max 推理强度）", 16, weight=800))
hdr = ["", "Opus-5", "GPT-5.6 Sol", "Kimi-K3", "V4-Flash", "V4.1-Flash"]
rows = [("DeepSWE v1.1", "74.0", "73.0", "67.5", "54.4", "74.2"),
        ("Terminal-Bench 2.1", "89.1", "88.8", "88.3", "82.7", "90.6"),
        ("Terminal-Bench 4.0", "51.8", "39.9", "12.6", "7.0", "31.2"),
        ("AutomationBench", "50.3", "45.8", "46.7", "37.7", "54.8"),
        ("Agents' Last Exam", "28.6", "26.7", "27.6", "25.2", "31.8"),
        ("Codeforces（rating）", "–", "–", "–", "3289", "3471"),
        ("HLE", "56.3", "44.5", "43.5", "37.8†", "36.8"),
        ("GPQA Diamond", "93.4", "94.1", "92.9", "89.9", "90.9")]
cols = [82, 300, 380, 480, 564, 660]
for j, h_ in enumerate(hdr):
    P.append(text(cols[j], 552, h_, 12, weight=800, fill=BLUE if j == 5 else MUTED))
for i, r_ in enumerate(rows):
    y = 580 + i * 24
    for j, c in enumerate(r_):
        P.append(text(cols[j], y, c, 12.5, weight=800 if j == 5 else (700 if j == 0 else 400),
                      fill=BLUE if j == 5 else (INK if j == 0 else MUTED)))
P.append(text(82, 778, "† 为 HLE 纯文本子集。V4.1-Flash 在科学类 Agent（TB 4.0）、HLE 上仍明显落后最强闭源模型", 11.5, fill=MUTED))

# ---------------- ⑤ effort ----------------
P.append(rect(780, 488, 380, 300, "#FFFFFF", ORANGE, 1.4, 12))
P.append(text(802, 520, "⑤ 推理强度 25 → 100（§5.3.2、图 9）", 15.5, weight=800, fill=ORANGE))
eff = [("8 项推理基准平均", 67.1, 76.3), ("DeepSWE v1.1", 66.0, 74.2), ("Terminal-Bench 2.1", 82.4, 90.6)]
for j, (k, a, b) in enumerate(eff):
    y = 552 + j * 68
    P.append(text(802, y, k, 13, weight=700))
    x0_, x1_ = 802, 1130
    X = lambda v: x0_ + (x1_ - x0_) * (v - 60) / 35
    P.append(line(x0_, y + 22, x1_, y + 22, LINE, 6))
    P.append(line(X(a), y + 22, X(b), y + 22, ORANGE, 6))
    P.append(circle(X(a), y + 22, 6, "#FFFFFF", ORANGE, 2))
    P.append(circle(X(b), y + 22, 6, ORANGE, ORANGE, 2))
    P.append(text(X(a), y + 44, f"{a}", 11.5, fill=MUTED, anchor="middle"))
    P.append(text(X(b), y + 44, f"{b}", 11.5, fill=ORANGE, weight=800, anchor="middle"))
P.append(text(802, 756, ["代价：输出 token 约多 2.5 倍；60–80 已拿回大部分精度，", "最后到 100 让 Agent 轨迹长 1.6–1.8 倍，收益很小"], 11.5, fill=MUTED, lh=1.5))

# ---------------- ⑥ limitations ----------------
P.append(rect(1180, 488, 360, 300, PANEL, LINE, 1.2, 12))
P.append(text(1202, 520, "⑥ 论文自述的局限（§6）", 15.5, weight=800))
lim = ["CSA2 的稀疏选择可能出错，SWA", "  Bounded Replay 是近似重建：在没测到的",
       "  边界情况下可能掉能力",
       "新架构的鲁棒性边界还没完全刻画；", "  将重点压测长上下文稀疏检索与缓存续接",
       "基准分数接近顶级闭源，但最难任务与", "  边缘情况上仍有差距，不等于能力持平",
       "后训练没有算法创新，收益几乎全来自", "  数据与环境管线"]
for j, s_ in enumerate(lim):
    P.append(text(1202, 554 + j * 24, s_, 12, fill=MUTED if s_.startswith("  ") else INK))

P.append(segs(60, 822, [("多智能体（§5.3.5，初步）：", INK, 700),
                         ("ProgramBench 8 小时 30.04% vs 单智能体 20.39%；FrontierSWE v2 20 小时 32.90% vs 28.20%", MUTED, 400),
                         ("    |    跨 scaffold：DeepSWE 65.5–74.2，TB 2.1 84.1–90.6（表 4）", MUTED, 400)], 13))

P.append(footer(7))
render("07-training-and-results", "".join(P))
