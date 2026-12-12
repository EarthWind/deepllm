"""07 · 结果：表 6 节选（V4-Pro-Max 对比闭源 / 开源）、图 9 MRCR 8-needle、图 8 Putnam、表 8 内部 R&D 编码、§6 局限"""
from lib import *

P = []
P.append(header("结果：开源里知识、推理、长上下文领先，与闭源前沿还差一段",
                "黑 = DeepSeek-V4（表中为 V4-Pro-Max）；灰 = 对照模型，分数均为论文表 6 / 图 8 / 表 8 报告；蓝线 = V4 在 MRCR 上的长度曲线（图 9 标注值）",
                7, "基准 · 长上下文 · 形式化数学 · 局限"))

# ================= panel A: Table 6 =================
ax, ay, aw, ah = 60, 178, 700, 522
P.append(rect(ax, ay, aw, ah, "#FFFFFF", LINE, 1.2, 12))
P.append(text(ax + 22, ay + 32, "① 表 6 节选（各模型最高推理强度）", 16, weight=700))
cols = [("V4-Pro", "Max"), ("Opus-4.6", "Max"), ("GPT-5.4", "xHigh"), ("Gemini-3.1", "Pro High"), ("K2.6", "Thinking"), ("GLM-5.1", "Thinking")]
cx0, cstep = ax + 248, 83
P.append(rect(cx0 - 40, ay + 46, 80, ah - 84, BLUE_LL, "none", 0, 6))
for j, (c, s) in enumerate(cols):
    x = cx0 + j * cstep
    P.append(text(x, ay + 64, c, 13, weight=800 if j == 0 else 600, fill=INK if j == 0 else MUTED, anchor="middle"))
    P.append(text(x, ay + 80, s, 10.5, fill=MUTED, anchor="middle"))
rows = [("知识", "SimpleQA-Verified", ["57.9", "46.2", "45.3", "75.6", "36.9", "38.1"]),
        ("", "GPQA Diamond", ["90.1", "91.3", "93.0", "94.3", "90.5", "86.2"]),
        ("", "HLE", ["37.7", "40.0", "39.8", "44.4", "36.4", "34.7"]),
        ("推理", "LiveCodeBench", ["93.5", "88.8", "-", "91.7", "89.6", "-"]),
        ("", "Codeforces", ["3206", "-", "3168", "3052", "-", "-"]),
        ("", "HMMT 2026 Feb", ["95.2", "96.2", "97.7", "94.7", "92.7", "89.4"]),
        ("", "Apex Shortlist", ["90.2", "85.9", "78.1", "89.1", "75.5", "72.4"]),
        ("长文", "MRCR 1M", ["83.5", "92.9", "-", "76.3", "-", "-"]),
        ("", "CorpusQA 1M", ["62.0", "71.7", "-", "53.8", "-", "-"]),
        ("Agent", "Terminal Bench 2.0", ["67.9", "65.4", "75.1", "68.5", "66.7", "63.5"]),
        ("", "SWE Verified", ["80.6", "80.8", "-", "80.6", "80.2", "-"]),
        ("", "SWE Pro", ["55.4", "57.3", "57.7", "54.2", "58.6", "58.4"]),
        ("", "BrowseComp", ["83.4", "83.7", "82.7", "85.9", "83.2", "79.3"]),
        ("", "Toolathlon", ["51.8", "47.2", "54.6", "48.8", "50.0", "40.7"])]
for i, (grp, n, vs) in enumerate(rows):
    y = ay + 110 + i * 27.5
    if grp and i:
        P.append(line(ax + 12, y - 19, ax + aw - 12, y - 19, LINE, 1))
    if grp:
        P.append(text(ax + 22, y, grp, 11.5, fill=MUTED, weight=700))
    P.append(text(ax + 70, y, n, 13, weight=600))
    nums = [float(v) if v != "-" else -1 for v in vs]
    best = max(nums)
    for j, v in enumerate(vs):
        x = cx0 + j * cstep
        isb = nums[j] == best
        P.append(text(x, y, v, 13.5 if j == 0 else 13, weight=800 if isb else 400,
                      fill=INK if (j == 0 or isb) else MUTED, anchor="middle"))
P.append(text(ax + 22, ay + ah - 16, "加粗 = 该行最高（蓝底列为 V4-Pro-Max）；“-” = 论文未报告（API 无响应或未评测）。", 11.5, fill=MUTED))

# ================= panel B: MRCR curve =================
bx, bw = 780, 400
P.append(rect(bx, ay, bw, ah, "#FFFFFF", LINE, 1.2, 12))
P.append(text(bx + 22, ay + 32, "② MRCR 8-needle 随输入长度（图 9）", 16, weight=700))
P.append(text(bx + 22, ay + 56, "128K 以内很稳，超过 128K 开始下降", 12.5, fill=MUTED))
px, py, pw, ph = bx + 56, ay + 86, bw - 86, 280
for t in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
    yy = py + ph - ph * (t - 0.4) / 0.6
    P.append(line(px, yy, px + pw, yy, "#EEF2F7", 1))
    P.append(text(px - 6, yy + 4, f"{t:.1f}", 11, fill=MUTED, anchor="end"))
labs = ["8K", "16K", "32K", "64K", "128K", "256K", "512K", "1M"]
for k, l in enumerate(labs):
    P.append(text(px + pw * (k + 0.4) / 7.8, py + ph + 18, l, 11, fill=MUTED, anchor="middle"))
P.append(line(px, py + ph, px + pw, py + ph, MUTED, 1.2))
P.append(line(px, py, px, py + ph, MUTED, 1.2))
P.append(line(px + pw * 4.9 / 7.8, py, px + pw * 4.9 / 7.8, py + ph, FAINT, 1, dash="4 3"))
pro = [0.90, 0.85, 0.94, 0.90, 0.92, 0.82, 0.66, 0.59]
fla = [0.91, 0.84, 0.87, 0.85, 0.87, 0.76, 0.60, 0.49]
pos = lambda k, v: (px + pw * (k + 0.4) / 7.8, py + ph - ph * (v - 0.4) / 0.6)
for ser, col, up in ((pro, BLUE, True), (fla, "#60A5FA", False)):
    d = "M" + " L".join(f"{pos(k, v)[0]:.1f},{pos(k, v)[1]:.1f}" for k, v in enumerate(ser))
    P.append(path(d, col, 2.6))
    for k, v in enumerate(ser):
        x_, y_ = pos(k, v)
        P.append(circle(x_, y_, 3.6, col, col, 1))
        if k == 0:
            P.append(text(x_ + 4, (y_ - 30) if up else (y_ - 9), f"{v:.2f}", 10.5, fill=col, weight=700, anchor="start"))
        elif up:
            P.append(text(x_, y_ - 9, f"{v:.2f}", 10.5, fill=col, weight=700, anchor="middle"))
        else:
            P.append(text(x_ + 6 if k == 0 else x_ - 6, y_ + 17, f"{v:.2f}", 10.5, fill=col, weight=700, anchor="start" if k == 0 else "end"))
lgy = py + ph + 46
P.append(line(bx + 30, lgy - 4, bx + 56, lgy - 4, BLUE, 2.6))
P.append(text(bx + 62, lgy, "V4-Pro-Max", 12.5, weight=700, fill=BLUE))
P.append(line(bx + 190, lgy - 4, bx + 216, lgy - 4, "#60A5FA", 2.6))
P.append(text(bx + 222, lgy, "V4-Flash-Max", 12.5, weight=700, fill="#60A5FA"))
P.append(text(bx + 22, lgy + 30, ["表 6 的 MRCR 1M（MMR）：V4-Pro-Max 83.5，", "高于 Gemini-3.1-Pro 76.3，低于 Opus-4.6 92.9；", "CorpusQA 1M 同样是 Opus > V4 > Gemini"], 12, lh=1.5))

# ================= panel C: Putnam + R&D =================
cx = 1200
cw = W - 60 - cx
P.append(rect(cx, ay, cw, ah, "#FFFFFF", LINE, 1.2, 12))
P.append(text(cx + 20, ay + 32, "③ 形式化数学（图 8）", 16, weight=700))


def bars(y, title, items, vmax, fmt):
    out = [text(cx + 20, y, title, 12.5, weight=700, fill=MUTED)]
    for i, (n, v) in enumerate(items):
        yy = y + 14 + i * 28
        isv = n.startswith("V4")
        out.append(text(cx + 20, yy + 15, n, 11.5, weight=700 if isv else 400, fill=INK if isv else MUTED))
        bx0, bwid = cx + 148, cw - 210
        out.append(rect(bx0, yy + 2, bwid, 18, PANEL2, "none", 0, 4))
        out.append(rect(bx0, yy + 2, bwid * v / vmax, 18, BLUE if isv else GRAY, "none", 0, 4))
        out.append(text(bx0 + bwid + 6, yy + 16, fmt(v), 12, weight=800 if isv else 500, fill=INK if isv else MUTED))
    return "".join(out)


P.append(bars(ay + 62, "Putnam-200 Pass@8（少量工具、有限采样）",
              [("Seed-1.5-Prover", 26.5), ("Gemini-3-Pro", 26.5), ("Seed-2.0-Pro", 35.5), ("V4-Flash-Max", 81.0)],
              100, lambda v: f"{v:.2f}"))
P.append(bars(ay + 208, "Putnam-2025（形式 + 非形式混合，大算力）",
              [("Aristotle", 100), ("Seed-1.5-Prover", 110), ("Axiom", 120), ("V4", 120)],
              120, lambda v: f"{v}/120"))
P.append(line(cx + 20, ay + 350, cx + cw - 20, ay + 350, LINE, 1))
P.append(text(cx + 20, ay + 378, "④ 内部 R&D 编码任务通过率（表 8，30 题）", 14, weight=700))
rd = [(["Haiku", "4.5"], 13), (["Sonnet", "4.5"], 47), (["V4-Pro", "Max"], 67), (["Opus", "4.5"], 70), (["Opus 4.5", "Thinking"], 73), (["Opus 4.6", "Thinking"], 80)]
bw_ = (cw - 40) / 6
for i, (n, v) in enumerate(rd):
    x = cx + 20 + i * bw_
    hh = 70 * v / 80
    isv = n[0].startswith("V4")
    P.append(rect(x + 6, ay + 478 - hh, bw_ - 12, hh, BLUE if isv else GRAY, "none", 0, 3))
    P.append(text(x + bw_ / 2, ay + 472 - hh, str(v), 11.5, weight=800 if isv else 500, fill=INK if isv else MUTED, anchor="middle"))
    P.append(text(x + bw_ / 2, ay + 494, n, 10.5, lh=1.25, fill=INK if isv else MUTED, weight=700 if isv else 400, anchor="middle"))

# ================= bottom: limitations =================
yb = 716
P.append(rect(60, yb, W - 120, 134, PANEL, "none", 0, 12))
P.append(text(84, yb + 32, "局限（§1、§5.3.2、§6，论文自述；V4 是 preview 版本）", 15.5, weight=700))
lims = [("架构偏复杂", ["为降低风险保留了许多验证过的组件", "和技巧，后续要精简到最核心的设计"]),
        ("稳定手段原理未明", ["Anticipatory Routing 与 SwiGLU", "Clamping 有效，但原理还没弄清"]),
        ("知识与推理仍落后", ["知识类落后 Gemini-3.1-Pro；推理略逊", "GPT-5.4 等，约落后前沿 3–6 个月"]),
        ("Agent 落后闭源", ["公开基准与 K2.6、GLM-5.1 相当；", "Flash 在难的 Agent 任务上弱于 Pro"])]
lw_ = (W - 120 - 48) / 4
for i, (a, b) in enumerate(lims):
    x = 84 + i * (lw_ + 4)
    P.append(text(x, yb + 66, f"{i + 1}. {a}", 14.5, weight=800))
    P.append(text(x, yb + 92, b, 12.5, fill=MUTED, lh=1.5))
P.append(footer(7))
render("07-results", "".join(P))
