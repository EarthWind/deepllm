"""06 · 后训练：专家训练（§5.1.1）→ 多教师 OPD（§5.1.2，式 29）；三种推理模式（表 2–3）；思考保留（图 7）；FP4 QAT 与教师调度（§5.2）"""
from lib import *

P = []
P.append(header("后训练：先分领域训专家，再用多教师 on-policy 蒸馏合成一个模型",
                "橙 = 后训练（专家、GRM、OPD、FP4 QAT）；灰 = base 模型与 V3.2 的旧做法。V3.2 的混合 RL 阶段在 V4 中被 OPD 整个替换",
                6, "后训练 · §5.1 · §5.2"))

# ================= top flow =================
ty, th = 178, 300
P.append(rect(60, ty, W - 120, th, "#FFFFFF", LINE, 1.2, 12))
# base
P.append(box(84, ty + 104, 130, 92, ["V4 Base"], 16, PANEL2, FAINT, 1.3, 10, sub=["Pro / Flash", "预训练完"], sub_size=12.5))
# specialists
sx0, sy0 = 250, ty + 22
P.append(text(sx0, sy0 + 16, "① 专家训练（§5.1.1）：每个领域单独做 SFT → GRPO", 15, weight=800, fill=ORANGE))
doms = ["数学", "代码", "Agent", "指令遵循", "…"]
for i, d in enumerate(doms):
    y = sy0 + 32 + i * 46
    P.append(rect(sx0, y, 360, 38, ORANGE_LL if d != "…" else "#FFFFFF", ORANGE, 1.2, 8))
    P.append(text(sx0 + 14, y + 25, d, 14, weight=800, fill=ORANGE))
    if d != "…":
        P.append(text(sx0 + 110, y + 25, "SFT", 12.5))
        P.append(arrow(sx0 + 144, y + 20, sx0 + 168, y + 20, ORANGE, 1.4))
        P.append(text(sx0 + 174, y + 25, "GRPO（奖励按领域定制）", 12.5))
    P.append(arrow(214, ty + 150, sx0 - 4, y + 19, FAINT, 1.2))
# reward note
P.append(rect(sx0 + 380, sy0 + 32, 250, 222, ORANGE_LL, "none", 0, 10))
P.append(text(sx0 + 394, sy0 + 58, "奖励从哪来", 14, weight=800, fill=ORANGE))
P.append(text(sx0 + 394, sy0 + 86, ["易验证任务：规则验证器、测试用例", "难验证任务：带 rubric 的 RL 数据", "+ 生成式奖励模型 GRM", "", "GRM 就是 actor 自己：评判能力与", "生成能力一起被 RL 优化，只需", "少量多样的人工标注"], 12.5, lh=1.55))
# arrow to OPD
P.append(arrow(sx0 + 640, ty + 150, sx0 + 676, ty + 150, ORANGE, 2.2))
# OPD box
ox = sx0 + 680
ow = W - 60 - 24 - ox - 150
P.append(rect(ox, ty + 22, ow, 256, "#FFFFFF", ORANGE, 1.8, 10))
P.append(text(ox + 16, ty + 50, "② 多教师 On-Policy Distillation（§5.1.2）", 15, weight=800, fill=ORANGE))
P.append(text(ox + 16, ty + 88, "L_{OPD}(θ) = Σ_{i=1}^{N} w_{i} · D_{KL}(π_{θ} ‖ π_{Ei})", 16, family=MATH, weight=700))
P.append(text(ox + 16, ty + 120, ["反向 KL：轨迹从学生 π_{θ} 自己采样（on-policy）", "w_{i} 按专家的重要性定；共用了十多个教师",
                                  "全词表 logit 蒸馏：比逐 token 的 KL 估计", "方差小、训练更稳", "学生在数学题上自然向数学专家靠，代码题向代码专家靠"], 12.5, lh=1.6))
P.append(rect(ox + 16, ty + 226, ow - 32, 36, PANEL2, "none", 0, 8))
P.append(ctext(ox + ow / 2, ty + 244, "V3.2：多领域合并靠混合 RL　→　V4：改用 OPD 在 logit 层合并", 12.5, fill=MUTED, weight=600))
# unified model
ux = ox + ow + 16
P.append(arrow(ox + ow + 2, ty + 150, ux - 2, ty + 150, ORANGE, 2.2))
P.append(rect(ux, ty + 92, W - 84 - ux, 116, ORANGE, ORANGE, 1, 10))
P.append(ctext(ux + (W - 84 - ux) / 2, ty + 150, ["统一模型", "V4-Pro / Flash", "三种推理模式"], 13.5, fill="#FFFFFF", weight=700, lh=1.5))

# ================= bottom: modes =================
by = 496
P.append(rect(60, by, 520, 354, "#FFFFFF", LINE, 1.2, 12))
P.append(text(82, by + 32, "③ 三种推理模式（表 2、表 3、§5.3.1）", 15.5, weight=700))
hdrs = [("模式", 82), ("输出格式", 200), ("评测上下文", 470)]
for h_, x in hdrs:
    P.append(text(x, by + 66, h_, 12.5, weight=800, fill=MUTED, anchor="start" if x < 400 else "middle"))
modes = [("Non-think", ["</think> summary", "快速、凭直觉"], "8K"),
         ("Think High", ["<think> 思考 </think> summary", "有意识的逻辑分析"], "128K"),
         ("Think Max", ["system prompt 开头注入专门指令", "+ <think> 思考 </think> summary"], "384K")]
for i, (m, fmt, ctx) in enumerate(modes):
    y = by + 84 + i * 74
    P.append(rect(72, y, 496, 66, ORANGE_LL if i == 2 else PANEL, "none", 0, 8))
    P.append(text(82, y + 38, m, 14.5, weight=800, fill=ORANGE if i == 2 else INK))
    P.append(text(200, y + 26, fmt[0], 12.5, family=MONO if fmt[0].startswith("<") or fmt[0].startswith("</") else FONT))
    P.append(text(200, y + 48, fmt[1], 12, fill=MUTED))
    P.append(text(470, y + 40, ctx, 16, weight=800, anchor="middle", fill=ORANGE if i == 2 else INK))
P.append(text(82, by + 322, ["每种模式在 RL 时用不同的长度惩罚和上下文窗口单独训专家；", "Max 注入的指令要求“彻底思考、不走捷径”。"], 12, fill=MUTED, lh=1.5))

# ================= bottom: thinking retention =================
mx = 600
P.append(rect(mx, by, 460, 354, "#FFFFFF", LINE, 1.2, 12))
P.append(text(mx + 22, by + 32, "④ 思考什么时候保留（图 7，§5.1.1）", 15.5, weight=700))


def turn_row(y, label, keep_second, col):
    out = [text(mx + 22, y, label, 13.5, weight=800, fill=col)]
    x = mx + 22
    if keep_second:
        seq = [("U1", "user", True), ("T", "think", True), ("工具", "tool", True), ("T", "think", True),
               ("U2", "user", True), ("T", "think", True)]
    else:
        seq = [("U1", "user", True), ("T", "think", True), ("回答", "tool", True), ("U2", "user", True),
               ("T", "think", True)]
    yy = y + 14
    for j, (lab, kind, _) in enumerate(seq):
        w = 46 if kind != "tool" else 52
        dropped = (not keep_second) and kind == "think" and j < 3
        fl = {"user": PANEL2, "think": ORANGE_LL, "tool": "#FFFFFF"}[kind]
        st = {"user": FAINT, "think": ORANGE, "tool": INK}[kind]
        out.append(rect(x, yy, w, 30, fl, st, 1.2, 6, dash="3 3" if dropped else None, opacity=0.45 if dropped else None))
        out.append(ctext(x + w / 2, yy + 15, lab, 12, weight=700, fill=ORANGE if kind == "think" else INK))
        if dropped:
            out.append(line(x + 6, yy + 24, x + w - 6, yy + 6, MUTED, 1.5))
        x += w + 8
    return "".join(out)


P.append(turn_row(by + 70, "工具调用场景：全部保留（跨 user 轮也保留）", True, ORANGE))
P.append(turn_row(by + 150, "普通对话：新 user 消息到来时丢弃此前思考", False, MUTED))
P.append(text(mx + 22, by + 236, ["V3.2 在工具场景里，每来一条新 user 消息也会清空思考；", "V4 借 1M 上下文把它们留下，长程 Agent 任务不必从头推。",
                                  "用 user 消息模拟工具的框架（如 Terminus）走不到这条路径。"], 12.5, lh=1.6))
P.append(text(mx + 22, by + 330, "其他：工具调用改用 |DSML| 特殊 token + XML 格式", 12, fill=MUTED))

# ================= bottom: infra =================
ix = 1080
P.append(rect(ix, by, 460, 354, ORANGE_LL, ORANGE, 1.4, 12))
P.append(text(ix + 22, by + 32, "⑤ 让 OPD 跑得动的基础设施（§5.2）", 15.5, weight=700, fill=ORANGE))
blocks = [("FP4 量化感知训练（MXFP4）", ["对象：MoE 专家权重 + CSA indexer 的 QK 路径",
                                       "FP32 主权重 → FP4 → 反量化到 FP8，无损",
                                       "index score FP32 → BF16：top-k 快 2×，召回 99.7%",
                                       "rollout / 推理直接用原生 FP4 权重"]),
          ("全词表 OPD 的教师调度", ["教师权重放分布式存储，按需加载",
                                    "只缓存教师最后一层隐状态，用时过 head 重建 logit",
                                    "按教师排序样本：显存里最多一个教师 head"])]
y = by + 64
for t, its in blocks:
    P.append(text(ix + 22, y, t, 14, weight=800))
    for j, s_ in enumerate(its):
        P.append(text(ix + 22, y + 26 + j * 23, "· " + s_, 12.5))
    y += 26 + len(its) * 23 + 18
P.append(text(ix + 22, by + 334, "另有逐 token WAL 的可抢占 rollout、DSec 沙箱平台", 12, fill=MUTED))

P.append(footer(6))
render("06-post-training", "".join(P))
