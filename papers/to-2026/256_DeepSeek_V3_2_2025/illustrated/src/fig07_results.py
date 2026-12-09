"""07 · 结果：表 2（V3.2 Thinking 对比闭源 / 开源）、表 3–4（Speciale 与竞赛金牌）、§4.4 搜索 Agent 上下文管理（图 6）、§5 局限"""
from lib import *

P = []
P.append(header("结果：推理与 GPT-5-High 相当，Speciale 追平 Gemini-3.0-Pro，Agent 差距明显缩小",
                "黑 = DeepSeek-V3.2；灰 = 对照模型；橙 = Speciale 与后训练 / 测试时策略；蓝只用在“标准版更省 token”上",
                7, "基准 · 竞赛 · 测试时扩展"))

# ================= panel A: Table 2 =================
ax, ay, aw, ah = 60, 178, 660, 512
P.append(rect(ax, ay, aw, ah, "#FFFFFF", LINE, 1.2, 12))
P.append(text(ax + 22, ay + 34, "① 表 2 节选（thinking 模式，温度 1.0，128K 上下文）", 16.5, weight=700))
cols = ["V3.2", "GPT-5", "Gemini-3.0", "Claude-4.5", "Kimi-K2"]
subs = ["Thinking", "High", "Pro", "Sonnet", "Thinking"]
cx0, cstep = ax + 256, 92
for j, (c, s) in enumerate(zip(cols, subs)):
    x = cx0 + j * cstep
    P.append(text(x, ay + 68, c, 13.5, weight=800 if j == 0 else 600, fill=INK if j == 0 else MUTED, anchor="middle"))
    P.append(text(x, ay + 86, s, 11, fill=MUTED, anchor="middle"))
rows = [("推理", "AIME 2025", ["93.1", "94.6", "95.0", "87.0", "94.5"]),
        ("", "HMMT Feb 2025", ["92.5", "88.3", "97.5", "79.2", "89.4"]),
        ("", "HLE（无工具）", ["25.1", "26.3", "37.7", "13.7", "23.9"]),
        ("", "Codeforces", ["2386", "2537", "2708", "1480", "-"]),
        ("代码 Agent", "SWE Verified", ["73.1", "74.9", "76.2", "77.2", "71.3"]),
        ("", "Terminal Bench 2.0", ["46.4", "35.2", "54.2", "42.8", "35.7"]),
        ("搜索 Agent", "BrowseComp", ["51.4", "54.9", "-", "24.1", "-"]),
        ("工具使用", "τ²-bench", ["80.3", "80.2", "85.4", "84.7", "74.3"]),
        ("", "MCP-Universe", ["45.9", "47.9", "50.7", "46.5", "35.6"]),
        ("", "Tool-Decathlon", ["35.2", "29.0", "36.4", "38.6", "17.6"])]
for i, (grp, n, vs) in enumerate(rows):
    y = ay + 122 + i * 34
    if i % 2 == 0:
        P.append(rect(ax + 12, y - 22, aw - 24, 32, PANEL, "none", 0, 5))
    if grp:
        P.append(text(ax + 22, y, grp, 11.5, fill=MUTED, weight=700))
        if i:
            P.append(line(ax + 12, y - 24, ax + aw - 12, y - 24, LINE, 1))
    P.append(text(ax + 92, y, n, 13.5, weight=600))
    nums = [float(v) if v != "-" else -1 for v in vs]
    best = max(nums)
    for j, v in enumerate(vs):
        x = cx0 + j * cstep
        isb = nums[j] == best
        if n == "BrowseComp" and j in (0, 4):
            continue
        P.append(text(x, y, v, 14 if j == 0 else 13.5, weight=800 if isb else (700 if j == 0 else 400),
                      fill=INK if j == 0 or isb else MUTED, anchor="middle"))
    if n == "BrowseComp":
        P.append(segs(cx0, y, [("51.4", INK, 700), ("/67.6*", ORANGE, 700)], 13, anchor="middle"))
        P.append(segs(cx0 + 4 * cstep, y, [("-", MUTED, 400), ("/60.2*", MUTED, 400)], 13, anchor="middle"))
P.append(text(ax + 22, ay + 470, ["加粗 = 该行最高（BrowseComp 按不带 * 的数比较）；* = 使用上下文管理。",
                                  "τ²-bench 用模型自身扮演用户；MCP 基准的环境与工具 RL 时没见过。"], 12, fill=INK, lh=1.5))

# ================= panel B: Speciale =================
bx, by_, bw = 740, 178, 400
P.append(rect(bx, by_, bw, 512, ORANGE_LL, ORANGE, 1.4, 12))
P.append(text(bx + 22, by_ + 34, "② Speciale：放宽长度，换来更高分（表 3）", 16, weight=700, fill=ORANGE))
P.append(text(bx + 22, by_ + 58, "格内：得分（输出 token 数）", 12, fill=MUTED))
hdr = [("V3.2", INK), ("Speciale", ORANGE), ("Gemini-3.0", MUTED)]
hx = [bx + 182, bx + 266, bx + 346]
for (h_, c), x in zip(hdr, hx):
    P.append(text(x, by_ + 86, h_, 13, weight=800, fill=c, anchor="middle"))
t3 = [("AIME 2025", ("93.1", "16k"), ("96.0", "23k"), ("95.0", "15k")),
      ("HMMT Feb 2025", ("92.5", "19k"), ("99.2", "27k"), ("97.5", "16k")),
      ("HLE", ("25.1", "21k"), ("30.6", "35k"), ("37.7", "15k")),
      ("Codeforces", ("2386", "42k"), ("2701", "77k"), ("2708", "22k"))]
for i, (n, a, b, c) in enumerate(t3):
    y = by_ + 120 + i * 46
    P.append(rect(bx + 12, y - 22, bw - 24, 42, "#FFFFFF", "none", 0, 6))
    P.append(text(bx + 24, y + 2, n, 13, weight=600))
    for (v, tk), x, col in zip([a, b, c], hx, [BLUE, ORANGE, MUTED]):
        P.append(text(x, y - 2, v, 15, weight=800 if col == ORANGE else 600, fill=INK if col == BLUE else col, anchor="middle"))
        P.append(text(x, y + 14, tk, 11, fill=col, anchor="middle", weight=600 if col == BLUE else 400))
P.append(text(bx + 22, by_ + 316, "竞赛（表 4，无工具、无联网，最长 128K）", 14, weight=700))
medals = [("IMO 2025", "35 / 42"), ("CMO 2025", "102 / 126"), ("IOI 2025", "492 / 600 · 第 10"), ("ICPC WF 2025", "10 / 12 · 第 2")]
for i, (n, v) in enumerate(medals):
    col_, row_ = i % 2, i // 2
    x = bx + 22 + col_ * 182
    y = by_ + 332 + row_ * 62
    P.append(rect(x, y, 172, 52, "#FFFFFF", ORANGE, 1.3, 8))
    P.append(text(x + 12, y + 21, n, 12.5, weight=700, fill=ORANGE))
    P.append(text(x + 12, y + 42, v, 13.5, weight=800))
    P.append(text(x + 160, y + 21, "金", 13, weight=800, fill=ORANGE, anchor="end"))
P.append(text(bx + 22, by_ + 478, ["代价：token 效率仍明显不如 Gemini-3.0-Pro；", "标准版 V3.2 因此加了更严的 token 约束（蓝色）。"], 12, lh=1.5))

# ================= panel C: context management =================
cx, cy, cw = 1160, 178, 380
P.append(rect(cx, cy, cw, 512, "#FFFFFF", LINE, 1.2, 12))
P.append(text(cx + 22, cy + 34, "③ 搜索 Agent 的上下文管理（§4.4）", 16, weight=700))
P.append(text(cx + 22, cy + 58, ["上下文用量超过 80% 时触发；128K 下约 20%+", "的 BrowseComp 题会超长。"], 12.5, lh=1.5))
px, py, pw, ph = cx + 52, cy + 100, cw - 82, 210
for t in (52.5, 55, 57.5, 60, 62.5, 65, 67.5, 70):
    yy = py + ph - ph * (t - 50) / 20
    P.append(line(px, yy, px + pw, yy, "#EEF2F7", 1))
    if t in (55, 60, 65, 70):
        P.append(text(px - 6, yy + 4, f"{t:g}", 11, fill=MUTED, anchor="end"))
for s_ in (100, 300, 500, 700, 900):
    xx = px + pw * s_ / 950
    P.append(text(xx, py + ph + 16, str(s_), 11, fill=MUTED, anchor="middle"))
P.append(line(px, py + ph, px + pw, py + ph, MUTED, 1.2))
P.append(line(px, py, px, py + ph, MUTED, 1.2))
P.append(text(px + pw / 2, py + ph + 34, "实际步数（图中读数）", 11.5, fill=MUTED, anchor="middle"))
series = [("Parallel-fewest-step", "#94A3B8", None, [(88, 51.5), (175, 58.8), (262, 62.3), (350, 64.2), (437, 65.3), (525, 66.5), (612, 67.2), (700, 67.8), (787, 68.1), (875, 68.5)]),
          ("Summary", "#FDBA74", "5 3", [(140, 53.4), (193, 57.0), (257, 59.0), (364, 60.2)]),
          ("Discard-75%", "#FB923C", "2 3", [(107, 54.3), (130, 57.0), (144, 57.1), (160, 57.6)]),
          ("Discard-all", ORANGE, None, [(118, 51.0), (184, 58.5), (235, 61.6), (278, 63.5), (316, 64.8), (350, 65.9), (381, 66.6), (404, 67.4), (410, 67.6)])]
def pxy(s_, v):
    return px + pw * s_ / 950, py + ph - ph * (v - 50) / 20
for name, col, dash, pts in series:
    d = " ".join(("M" if k == 0 else "L") + f"{pxy(*p_)[0]:.1f},{pxy(*p_)[1]:.1f}" for k, p_ in enumerate(pts))
    P.append(path(d, col, 2.4, dash=dash))
    for p_ in pts:
        x_, y_ = pxy(*p_)
        P.append(circle(x_, y_, 2.6, col, col, 1))
x_, y_ = pxy(410, 67.6)
P.append(text(x_ - 6, y_ - 10, "67.6", 13, weight=800, fill=ORANGE, anchor="end"))
x_, y_ = pxy(364, 60.2)
P.append(text(x_ + 8, y_ + 14, "60.2", 12, weight=700, fill="#F59E0B"))
for k, (name, col, dash, _) in enumerate(series):
    yy = cy + 370 + k * 20
    P.append(line(cx + 24, yy - 4, cx + 48, yy - 4, col, 2.4, dash=dash))
    P.append(text(cx + 56, yy, name, 12, fill=INK if col == ORANGE else MUTED, weight=700 if col == ORANGE else 400))
P.append(text(cx + 22, cy + 462, ["Discard-all：清空全部工具调用历史，最终 67.6；", "Summary 平均 364 步到 60.2；不加管理时 51.4。"], 12, lh=1.5))

# ================= bottom: limitations =================
yb = 710
P.append(rect(60, yb, W - 120, 128, PANEL, "none", 0, 12))
P.append(text(84, yb + 34, "局限（§5，对比 Gemini-3.0-Pro 等前沿闭源模型）", 15.5, weight=700))
lims = [("世界知识广度不足", "总训练 FLOPs 更少；计划扩大预训练算力"),
        ("token 效率偏低", "要更长的生成轨迹才能达到同等质量；要提高推理链的“智能密度”"),
        ("复杂任务仍落后", "继续改进基座模型与后训练配方")]
lw_ = (W - 120 - 48) / 3
for i, (a, b) in enumerate(lims):
    x = 84 + i * (lw_ + 12)
    P.append(text(x, yb + 70, f"{i + 1}. {a}", 15, weight=800))
    P.append(text(x, yb + 96, b if len(b) < 30 else [b[:b.index("；") + 1], b[b.index("；") + 1:]], 13, fill=MUTED, lh=1.45))
P.append(footer(7))
render("07-results", "".join(P))
