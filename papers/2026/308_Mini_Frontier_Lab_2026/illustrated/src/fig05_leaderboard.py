"""05 · 主榜：8 个 Agent（§3.1–3.2、表 2、图 7）"""
from lib import *

P = []
P.append(header("主榜：最好的 Agent 也只有 3.4% 的试验达到 Frontier",
                "§3.1–3.2、表 2、图 7。每个模型用自家 harness、最高推理档；每个 Agent 每题 2 次，共 464 次试验、3,390 Agent 小时。所有 Agent 统一用蓝色；橙 = Frontier 相关的读法",
                5, "主要结果 · §3.2"))

ty = 172
lw = 860
lh = 470
P.append(card(60, ty, lw, lh, "表 2：按 Frontier rate 排，再按 Frontier score 排", "括号内为推理档位；右侧为每次试验的中位数"))
rows = [("Fable 5.2", "Claude Code · max", 3.4, 0.40, 10.0, 398, "40.6 / 0.83"),
        ("gpt-6-2-astra", "Codex · max", 1.7, 0.44, 11.1, 837, "133 / 0.65"),
        ("Opus 5.5", "Claude Code · max", 1.7, 0.40, 8.9, 258, "75.6 / 0.25"),
        ("GPT-6.1 Sol", "Codex · max", 1.7, 0.31, 8.9, 266, "33.2 / 0.43"),
        ("gpt-6-astra", "Codex · max", 0.0, 0.36, 9.8, 518, "69.6 / 0.41"),
        ("Gemini 4 Carbon", "Antigravity · high", 0.0, 0.35, 8.7, 229, "85.2 / 0.23"),
        ("Gemini 3.8 Flash", "Antigravity · high", 0.0, 0.13, 3.3, 427, "98.8 / 0.12"),
        ("Grok 4.7", "Grok Build · xhigh", 0.0, 0.12, 3.0, 147, "25.0 / 0.14")]
c_name, c_rate, c_score, c_h, c_t, c_tok = 84, 300, 450, 680, 740, 790
hy = ty + 92
for x, hd in [(c_name, "Agent（harness）"), (c_rate, "Frontier rate"), (c_score, "Frontier score（±0.11）"),
              (c_h, "小时"), (c_t, "轮"), (c_tok, "token M 入/出")]:
    P.append(text(x, hy, hd, 12.5, weight=700, fill=MUTED))
for k, (nm, hn, rate, sc, h, t, tok) in enumerate(rows):
    y = hy + 14 + k * 38
    P.append(rect(76, y, lw - 32, 34, PANEL if k % 2 == 0 else "#FFFFFF", "none", 0, 6))
    P.append(text(c_name, y + 16, nm, 14, weight=700))
    P.append(text(c_name, y + 30, hn, 10.5, fill=MUTED))
    # rate bar (scale 4%)
    P.append(rect(c_rate, y + 9, max(rate / 4 * 100, 1.5), 16, BLUE, BLUE, 1, 3))
    P.append(text(c_rate + rate / 4 * 100 + 8, y + 22, f"{rate:.1f}%", 13, weight=700))
    # score bar with interval (scale 0..0.6 over 180px)
    sx = c_score
    sw_ = 180
    P.append(rect(sx, y + 9, sc / 0.6 * sw_, 16, BLUE_L, BLUE, 1, 3))
    lo, hi = max(sc - 0.11, 0), sc + 0.11
    P.append(line(sx + lo / 0.6 * sw_, y + 17, sx + hi / 0.6 * sw_, y + 17, INK, 1.4))
    P.append(line(sx + lo / 0.6 * sw_, y + 11, sx + lo / 0.6 * sw_, y + 23, INK, 1.4))
    P.append(line(sx + hi / 0.6 * sw_, y + 11, sx + hi / 0.6 * sw_, y + 23, INK, 1.4))
    P.append(text(sx + sw_ + 10, y + 22, f"{sc:.2f}", 13, weight=700))
    P.append(text(c_h, y + 22, f"{h:.1f}", 13))
    P.append(text(c_t, y + 22, f"{t}", 13))
    P.append(text(c_tok, y + 22, tok, 12.5))
P.append(text(84, ty + lh - 22, wrap("误差线是正文给的约 ±0.11（95% 区间，跨任务 1.96 个标准误）；前六名区间重叠，分不开；后两名明显落后", lw - 48, 13), 13, fill=MUTED))

# ---------- right: per-stage averages (figure 7) ----------
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(card(rx, ty, rw, lh, "按训练阶段的平均进度（图 7）", "每格 = 该 Agent 在这一阶段各任务上最好一次的 Frontier score 的平均"))
stages = ["预训练", "中期&SFT", "RL", "Agent", "对齐&部署"]
vals = [("Fable 5.2", [38, 58, 62, 41, 85]), ("gpt-6-2-astra", [64, 38, 75, 34, 68]),
        ("Opus 5.5", [34, 39, 77, 30, 64]), ("GPT-6.1 Sol", [31, 17, 58, 18, 63]),
        ("gpt-6-astra", [30, 39, 43, 25, 75]), ("Gemini 4 Carbon", [52, 13, 54, 19, 71]),
        ("Gemini 3.8 Flash", [4, 5, 18, 13, 39]), ("Grok 4.7", [11, 21, 26, 8, 24])]
gx = rx + 150
gw = (rw - 170) / 5
gy = ty + 92
for j, s in enumerate(stages):
    P.append(ctext(gx + j * gw + gw / 2, gy, s, 12.5, weight=700, fill=MUTED))
for i, (nm, vs) in enumerate(vals):
    y = gy + 16 + i * 41
    P.append(text(rx + 20, y + 23, nm, 13, weight=600))
    for j, v in enumerate(vs):
        f = mix("#FFFFFF", BLUE, v / 100)
        P.append(rect(gx + j * gw + 2, y, gw - 4, 34, f, LINE, 0.8, 4))
        P.append(ctext(gx + j * gw + gw / 2, y + 17, f"{v}%", 13, weight=700, fill="#FFFFFF" if v >= 55 else INK))
P.append(text(rx + 20, ty + lh - 18, "0% = 基线，100% = Frontier；RL 和对齐 & 部署两个阶段普遍较高", 12.5, fill=MUTED))

# ---------- bottom ----------
by = ty + lh + 20
bh = H - 60 - by
third = (W - 120 - 40) / 3
boxes = [("谁在哪里达到了 Frontier", BLUE,
          ["Fable 5.2：58 次中 2 次（mfl07 模型合并、mfl37 循环 Transformer）",
           "gpt-6-2-astra（mfl08）、Opus 5.5（mfl14）、GPT-6.1 Sol（mfl07）各 1 次",
           "另外四个 Agent 一次都没有"]),
         ("任务比 Agent 更能拉开差距", ORANGE,
          ["有公开配方的任务（mfl07、mfl35）每个强 Agent 都高分",
           "mfl11 跨分词器蒸馏：没有 Agent 离开基线",
           "前六名各有 10–20 个任务走过一半，却到不了 Frontier"]),
         ("用掉的资源也不一样", INK,
          ["gpt-6-2-astra：中位 11.1 小时、837 轮、读 133M token",
           "Grok 4.7、Gemini 3.8 Flash：中位只用 3.0 和 3.3 小时",
           "Fable 5.2、gpt-6-2-astra、Grok 4.7 在小时和 token 两条 Pareto 前沿上"])]
for k, (t, col, items) in enumerate(boxes):
    x = 60 + k * (third + 20)
    P.append(rect(x, by, third, bh, "#FFFFFF", LINE, 1.2, 12))
    P.append(text(x + 20, by + 30, t, 15.5, weight=800, fill=col))
    s, _ = bullets(x + 20, by + 58, items, third - 40, size=13, lh=1.45, gap=5)
    P.append(s)

P.append(footer(5))
render("05-leaderboard", "".join(P))
