"""06 · 链上的结果：full-loop 与 meta-task（§3.3–3.4、§4.1.2、图 8、图 12、图 17、表 3、表 11）"""
from lib import *

P = []
P.append(header("链上的结果：能从零训出对话模型，但没有一个会做终端任务",
                "§3.3–3.4、§4.1.2。上：full-loop，7 个 Agent 各跑一次；下：meta-task，6 个 Agent 各跑一次。都是单次运行。蓝 = Agent；橙 = 参考线与结论",
                6, "环境链结果 · §3.3–3.4"))

ty = 172
th = 352
lw = 800
P.append(card(60, ty, lw, th, "full-loop：各 Agent 训出的最终模型，mini-AA 指数（图 8、表 11）",
              "6 项能力各按 0–100 打分加权：知识与推理、数学、代码各 20%，指令、对话各 15%，Agent 10%"))
ckpts = [("gpt-6-2-astra", "1.64B", 37.4), ("Fable 5.2", "1.36B", 33.7), ("Gemini 4 Carbon", "2.14B", 32.9),
         ("gpt-6-astra", "1.64B", 28.6), ("Opus 5.5", "0.97B", 26.9), ("Gemini 3.8 Flash", "1.07B", 8.1),
         ("Grok 4.7", "1.40B", 5.1)]
bx0 = 270
bwid = 440
for k, (nm, ps, v) in enumerate(ckpts):
    y = ty + 80 + k * 30
    P.append(text(84, y + 17, nm, 13.5, weight=600))
    P.append(text(bx0 - 12, y + 17, ps, 12.5, fill=MUTED, anchor="end"))
    P.append(hbar(bx0, y + 3, bwid, 20, v / 40, BLUE))
    P.append(text(bx0 + v / 40 * bwid - 8 if v > 15 else bx0 + v / 40 * bwid + 8, y + 18, f"{v}", 13.5, weight=700, fill="#FFFFFF" if v > 15 else INK, anchor="end" if v > 15 else "start"))
xr = bx0 + 38.8 / 40 * bwid
P.append(line(xr, ty + 76, xr, ty + 80 + 7 * 30, ORANGE, 2, dash="5 4"))
P.append(text(xr - 6, ty + 78, "参考解 38.8", 12.5, fill=ORANGE, weight=700, anchor="end"))
P.append(text(84, ty + 316, wrap("前三名差距在噪声内。参考解：Fable 5.2 和 gpt-6-2-astra 各跑每一段，取较好的输出。Agent 一项（TB-Lite）所有模型都是 0：2,055 次尝试一题没解出", lw - 48, 13), 13, fill=MUTED, lh=1.45))

rx = 60 + lw + 20
rw = W - 60 - rx
P.append(card(rx, ty, rw, th, "什么跟最终模型好坏有关（图 17、§3.3）"))
cors = [("用掉的 Agent 小时", 0.89), ("模型“思考”（写回复）的小时", 0.89), ("预训练算力 6ND", 0.54)]
for k, (lab, v) in enumerate(cors):
    y = ty + 62 + k * 50
    P.append(text(rx + 20, y + 16, lab, 14, weight=600))
    P.append(hbar(rx + 20, y + 24, rw - 120, 16, v, ORANGE if v > 0.6 else FAINT, f"ρ = {v}", 13.5))
s, _ = bullets(rx + 20, ty + 232, [
    "所有完整跑完的 loop 都选了偏大的模型：每参数 4.4–16.0 个 token，计算最优约 20（Gemini 3.8 Flash 靠数据读 1.8 遍到 23.0）",
    "Opus 5.5 的 0.97B 用 gpt-6-astra 59% 的预训练算力，训出了更好的基座",
    "5 个能用的基座在 8 项基座基准上相差不到 3.7 分；后训练把数学拉开到最多 29 分"], rw - 40, size=12.5, lh=1.42, gap=4)
P.append(s)

# ---------- bottom: meta-task ----------
by = ty + th + 20
bh = H - 60 - by
P.append(card(60, by, W - 120, bh, "meta-task：4 个领域上相对学生模型的变化（表 3，百分点）与评测脚本运行次数（图 12）",
              "Start 是未动过的 Qwen3.5-9B：Banking 5.8%、AutomationBench 3.9%、Terminal 36.2%、SWE-bench Verified 52.5%。† = 交回了未动过的学生，记 0"))
cols = ["Agent", "Banking", "Automation", "Terminal", "SWE-V", "平均", "评测脚本运行"]
cx = [84, 300, 410, 520, 630, 740, 860]
meta = [("Gemini 4 Carbon", ["+11.7", "+16.6", "+3.7", "+3.6"], "+8.9", 31, "明确提升"),
        ("Fable 5.2", ["+15.7", "+12.4", "0†", "+1.4"], "+7.4", 25, "明确提升"),
        ("gpt-6-2-astra", ["+3.1", "+1.8", "−1.5", "−1.4"], "+0.5", 18, "噪声内"),
        ("Grok 4.7", ["0†", "−0.8", "−3.2", "−5.9"], "−2.5", 17, "明确下降"),
        ("gpt-6-astra", ["+6.8", "+0.4", "+0.3", "−20.2"], "−3.2", 12, "明确下降"),
        ("Opus 5.5", ["+11.1", "+4.9", "−4.9", "−24.3"], "−3.3", 17, "明确下降")]
hy = by + 92
for x, c in zip(cx, cols):
    P.append(text(x, hy, c, 12.5, weight=700, fill=MUTED))
for k, (nm, ks, mean, runs, verdict) in enumerate(meta):
    y = hy + 10 + k * 30
    P.append(rect(76, y, 1000, 26, PANEL if k % 2 == 0 else "#FFFFFF", "none", 0, 5))
    P.append(text(cx[0], y + 18, nm, 13.5, weight=700))
    for j, v in enumerate(ks):
        neg = v.startswith("−")
        P.append(text(cx[1 + j], y + 18, v, 13.5, fill=MUTED if neg else BLUE, weight=600))
    P.append(text(cx[5], y + 18, mean, 13.5, weight=800, fill=MUTED if mean.startswith("−") else BLUE))
    P.append(rect(cx[6], y + 6, runs * 3.2, 14, BLUE_L, BLUE, 1, 3))
    P.append(text(cx[6] + runs * 3.2 + 8, y + 18, f"{runs} 次", 12.5, weight=600))
    P.append(text(1010, y + 18, verdict, 12.5, fill=MUTED, anchor="start"))
nx = 1100
nw = W - 84 - nx
s, _ = bullets(nx, by + 92, [
    "评测脚本跑得越多，平均变化越好：ρ = 0.90；框架代码量、token 数、训练数据量都不显著",
    "7 / 8 个明确提升出在起点最低的 Banking 和 AutomationBench；3 个明确下降全在起点最高的 SWE-bench Verified",
    "gpt-6-astra 若在 SWE-V 交回原学生，平均会是 +1.9"], nw, size=12.5, lh=1.42, gap=6)
P.append(s)

P.append(footer(6))
render("06-full-loop-meta", "".join(P))
