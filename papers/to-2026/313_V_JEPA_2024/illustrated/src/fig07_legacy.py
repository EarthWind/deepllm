"""07 · 标签效率（表 7）、预测器可视化（§6，图 6）、前后脉络与局限"""
from lib import *

P = []
P.append(header("标签越少优势越大；预测器学到了连贯的运动",
                "左上：表 7 低样本冻结评估；左下：§6 的扩散解码器可视化（示意，不是论文原图）；右：JEPA 系列脉络与局限",
                7, "07 · 标签效率、可视化与脉络"))
TOP = 176
LW = 760

# ---------------- label efficiency ----------------
P.append(rect(60, TOP, LW, 360, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, TOP + 32, "只用 5% / 10% / 50% 的标签训练 probe（表 7，3 次随机划分的均值）", 16, weight=800))
series = {
    "K400": [("V-JEPA H/16-384", (68.2, 72.8, 80.6), BLUE, True), ("V-JEPA H/16", (67.0, 72.1, 80.2), mix(BLUE, "#FFFFFF", 0.4), True),
             ("MVD L/16", (62.6, 68.3, 77.2), MUTED, False), ("VideoMAE H/16", (62.3, 68.5, 78.2), FAINT, False),
             ("VideoMAEv2 g/14", (37.0, 48.8, 67.8), "#D1D5DB", False)],
    "SSv2": [("V-JEPA H/16-384", (54.0, 59.3, 67.9), BLUE, True), ("V-JEPA H/16", (51.9, 57.5, 67.3), mix(BLUE, "#FFFFFF", 0.4), True),
             ("MVD L/16", (42.9, 49.5, 61.0), MUTED, False), ("VideoMAE H/16", (41.4, 48.1, 60.5), FAINT, False),
             ("VideoMAEv2 g/14", (28.0, 37.3, 54.0), "#D1D5DB", False)],
}
notes = {"K400": "50% → 5%：V-JEPA −12.4，VideoMAEv2 −30.8", "SSv2": "50% → 5%：V-JEPA −13.9，VideoMAE −19.1"}
for k, (task, rows) in enumerate(series.items()):
    cx = 100 + k * 340
    cw, ch = 270, 186
    cy = TOP + 100
    vmin, vmax = 25, 85
    Y = lambda v: cy + ch - (v - vmin) / (vmax - vmin) * ch
    X = lambda i: cx + 20 + i * (cw - 40) / 2
    P.append(text(cx, cy - 8, task, 14, weight=800))
    for v in (30, 50, 70):
        P.append(line(cx, Y(v), cx + cw, Y(v), LINE, 0.8, dash="2 3"))
        P.append(text(cx - 6, Y(v) + 4, str(v), 11, fill=FAINT, anchor="end"))
    for i, lab in enumerate(["5%", "10%", "50%"]):
        P.append(ctext(X(i), cy + ch + 18, lab, 12, fill=MUTED))
    for name, vals, col, ours in rows:
        d = " ".join(f"{'M' if i == 0 else 'L'}{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals))
        P.append(path(d, col, 2.6 if ours else 1.8))
        for i, v in enumerate(vals):
            P.append(circle(X(i), Y(v), 3.6, col, col, 1))
    P.append(text(cx, cy + ch + 44, notes[task], 12.5, fill=BLUE, weight=700))
lx = 80
for name, _, col, ours in series["K400"]:
    P.append(line(lx, TOP + 56, lx + 22, TOP + 56, col, 3))
    P.append(text(lx + 28, TOP + 60, name, 12, fill=BLUE if ours else INK, weight=700 if ours else 400))
    lx += 28 + estimate_width(name, 12) + 22

# ---------------- visualization ----------------
vy = TOP + 376
P.append(rect(60, vy, LW, 298, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, vy + 32, "预测器学到了什么（§6，图 6）", 16, weight=800))
bx = 80
P.append(vit_box(bx, vy + 54, 150, 58, "冻结 x-encoder", "+ 冻结 predictor", BLUE, 14))
P.append(arrow(bx + 152, vy + 83, bx + 196, vy + 83, BLUE, 1.8))
P.append(chip(bx + 198, vy + 66, 170, 34, "只给被遮区域的预测表示", BLUE_LL, BLUE, BLUE, 12.5, 700))
P.append(arrow(bx + 370, vy + 83, bx + 410, vy + 83, INK, 1.8))
P.append(box(bx + 412, vy + 54, 260, 58, "条件扩散解码器", 14.5, "#FFFFFF", INK, 1.6, 10, INK, 700,
             sub="看不到可见区域；换随机种子多采几次", sub_size=12))
# schematic: 3 frames with a moving object across a masked region, two seeds
sy = vy + 132
P.append(text(bx, sy, "示意：被遮区域里多次采样，物体位置各异、运动一致", 12.5, fill=MUTED, weight=700))
for seed in range(2):
    for f in range(4):
        fx = bx + f * 84 + seed * 360
        fy = sy + 12
        P.append(rect(fx, fy, 76, 56, "#EEF2F7", LINE, 1, 4))
        P.append(rect(fx + 18, fy + 10, 44, 38, "none", ORANGE, 1.6, 3, dash="4 3"))
        ox = fx + 22 + f * 7 + seed * 8
        oy = fy + 18 + seed * 10
        P.append(circle(ox + 8, oy + 8, 8, BLUE_L, BLUE, 1.4))
    P.append(text(bx + seed * 360, sy + 88, f"种子 {seed + 1}：时间 →", 11.5, fill=MUTED))
svg, _ = bullets(bx, vy + 246, ["预测在时空上和可见区域一致，运动连贯；位置不确定性被正确表达",
                                 "部分样本体现了物体恒存性：被遮挡后物体保持一致"], LW - 60, 13, 1.4, 4)
P.append(svg)

# ---------------- timeline ----------------
RX = 60 + LW + 20
RW = W - 60 - RX
P.append(rect(RX, TOP, RW, 360, "#FFFFFF", LINE, 1.2, 12))
P.append(text(RX + 20, TOP + 32, "前后脉络（括号内为本仓库论文精读系列编号）", 16, weight=800))
tl = [("2020-06", "BYOL", "EMA 目标网络 + 预测器；§3.1 的理论动机", False),
      ("2022-03", "VideoMAE", "视频像素重建，最主要的对比方法", False),
      ("2022-06", "A Path Towards AMI（309）", "提出 JEPA，设想从视频学世界模型", False),
      ("2023-01", "I-JEPA（310）", "图像上的 JEPA，直接前身", False),
      ("2024-02", "V-JEPA（313）", "只靠特征预测，从视频学表示", True),
      ("2025-06", "V-JEPA 2（316）", "百万小时视频，加动作条件做机器人规划", False),
      ("2025-11", "LeJEPA（318）", "SIGReg 正则，去掉 EMA 和 stop-grad", False)]
yy = TOP + 70
P.append(line(RX + 130, yy - 6, RX + 130, yy + 6 * 40 + 6, LINE, 1.6))
for d, nm, desc, hl in tl:
    P.append(text(RX + 20, yy + 5, d, 13, fill=MUTED, family=MONO))
    P.append(circle(RX + 130, yy, 6, BLUE if hl else "#FFFFFF", BLUE if hl else FAINT, 1.6))
    P.append(text(RX + 148, yy + 5, nm, 14.5, fill=BLUE if hl else INK, weight=800))
    P.append(text(RX + 148 + estimate_width(nm, 14.5) + 14, yy + 5, desc, 12.5, fill=MUTED))
    yy += 40

# ---------------- limits ----------------
P.append(rect(RX, vy, RW, 298, PANEL, LINE, 1.2, 12))
P.append(text(RX + 20, vy + 32, "局限", 16, weight=800))
lims = [("论文显示", "外观任务不如大规模图像模型：IN1K 77.4 对 DINOv2 86.2；全量微调不占优（K400 86.6 对 MVD 87.2）"),
        ("论文显示", "单项最好成绩依赖“相似”的预训练数据（表 2）；防坍缩的论证只是 hypothesis"),
        ("我的判断", "attentive probe + 多片段是重新设计的协议，领先幅度要在这个协议下理解"),
        ("我的判断", "按官方代码模拟掩码率约 63% / 82%，低于论文说的约 90%；批内截断论文没提"),
        ("我的判断", "一个片段只有约 2 秒，长时程动态靠评估时拼片段，编码器本身没学过")]
yy = vy + 54
for tag_, s in lims:
    P.append(chip(RX + 20, yy, 82, 28, tag_, "#FFFFFF", LINE, MUTED, 12, 700))
    lines = wrap(s, RW - 140, 12.5)
    P.append(text(RX + 114, yy + 18, lines, 12.5, lh=1.35))
    yy += max(44, 17 * len(lines) + 16)
P.append(footer(7))
render("07-label-efficiency-and-legacy", "".join(P))
