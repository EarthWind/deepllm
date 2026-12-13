"""01 · 问题：传统 MoE 的知识混杂与知识冗余（§1、§2，式 3–5）"""
from lib import *

P = []
P.append(header("问题：专家太少太大，既“混杂”又“冗余”",
                "§1 指出 GShard / Switch 式 MoE 的两个毛病，§2 给出传统 MoE 层的写法。灰 = 传统 MoE；橙 = 本文要的“专家专精”",
                1, "动机 · §1–§2"))

# ---------- left: conventional MoE layer ----------
lx, ly, lw, lh = 60, 172, 470, 520
P.append(card(lx, ly, lw, lh, "传统 MoE 层（式 3–5）", "Transformer 里的 FFN 每隔几层（或全部）换成 MoE 层"))
fy = ly + 96
P.append(text(lx + 20, fy, "h_{t}^{l} = Σ_{i=1..N} g_{i,t} · FFN_{i}(u_{t}^{l}) + u_{t}^{l}", 17, family=MATH, weight=600))
P.append(text(lx + 20, fy + 40, "g_{i,t} = s_{i,t}，若 s_{i,t} 在 Topk({s_{j,t}}, K) 中；否则 0", 15, family=MATH))
P.append(text(lx + 20, fy + 76, "s_{i,t} = Softmax_{i}( u_{t}^{lT} e_{i}^{l} )", 17, family=MATH, weight=600))
items = ["每个专家与标准 FFN 结构相同；e_{i}^{l} 是第 i 个专家的“质心”",
         "g 稀疏：N 个门值只有 K 个非零，只算 K 个专家",
         "Switch Transformer：K = 1；GShard：K = 2",
         "常见专家数只有 8 或 16 个（§1）"]
s, yy = bullets(lx + 20, fy + 124, items, lw - 44, 14.5)
P.append(s)
# small diagram
dy = ly + lh - 150
P.append(box(lx + 20, dy + 50, 92, 46, "token", 15, fill=PANEL2))
P.append(box(lx + 140, dy + 50, 92, 46, "Router", 15, fill="#FFFFFF", stroke=FAINT))
P.append(arrow(lx + 112, dy + 73, lx + 136, dy + 73, FAINT))
for i in range(8):
    x = lx + 262 + i * 24
    act = i in (2, 5)
    P.append(rect(x, dy + 34, 20, 78, MUTED if act else PANEL2, MUTED if act else LINE, 1.2, 4))
P.append(arrow(lx + 232, dy + 73, lx + 258, dy + 73, FAINT))
P.append(text(lx + 262, dy + 132, "8 个大专家，top-2（示意）", 13, fill=MUTED))

# ---------- middle: knowledge hybridity ----------
mx, mw = lx + lw + 20, 500
P.append(card(mx, ly, mw, lh, "① 知识混杂（Knowledge Hybridity）", "专家少 → 分到同一专家的 token 什么都有", accent=INK))
topics = [("代码", BLUE), ("数学", ORANGE), ("诗词", "#7C3AED"), ("法律", "#059669"), ("医学", "#DC2626"), ("闲聊", MUTED)]
cx, cy = mx + mw / 2, ly + 230
P.append(rect(cx - 90, cy - 70, 180, 140, PANEL2, MUTED, 1.8, 14))
P.append(ctext(cx, cy - 46, "专家 #3", 16, weight=800, fill=INK))
for k, (t, c) in enumerate(topics):
    col, row = k % 2, k // 2
    P.append(chip(cx - 78 + col * 82, cy - 24 + row * 30, 74, 24, t, fill="#FFFFFF", stroke=c, color=c, size=13, weight=700))
P.append(text(mx + 20, ly + 340, wrap("tokens 分给某个专家后，覆盖的知识类型很杂；这个专家要在同一组参数里装下差别很大的知识，而这些知识很难同时用上。", mw - 40, 14.5), 14.5, lh=1.5))
P.append(rect(mx + 20, ly + lh - 110, mw - 40, 88, PANEL, LINE, 1.2, 10))
P.append(text(mx + 38, ly + lh - 80, "本文的对策 → 细粒度专家切分（第 2 页）", 15, weight=700, fill=ORANGE))
P.append(text(mx + 38, ly + lh - 52, wrap("专家切小、数量变多，每个 token 选更多个，知识就能拆开放进不同专家", mw - 76, 13.5), 13.5, fill=MUTED, lh=1.4))

# ---------- right: knowledge redundancy ----------
rx, rw = mx + mw + 20, W - 60 - (mx + mw + 20)
P.append(card(rx, ly, rw, lh, "② 知识冗余（Knowledge Redundancy）", "不同专家的 token 也需要共同知识", accent=INK))
ey = ly + 96
for k in range(3):
    y = ey + k * 76
    P.append(rect(rx + 20, y, rw - 40, 64, "#FFFFFF", LINE, 1.2, 10))
    P.append(text(rx + 36, y + 38, f"专家 #{[1, 4, 7][k]}", 15, weight=800))
    P.append(chip(rx + 130, y + 18, 120, 28, "通用知识", fill=PANEL2, stroke=FAINT, color=MUTED, size=13, weight=700))
    P.append(chip(rx + 262, y + 18, 110, 28, ["代码", "数学", "诗词"][k], fill="#FFFFFF", stroke=BLUE, color=BLUE, size=13, weight=700))
P.append(text(rx + 20, ey + 250, wrap("几个专家都在各自参数里学同一份通用知识（如语法、常见搭配），参数被重复占用。", rw - 40, 14.5), 14.5, lh=1.5))
P.append(rect(rx + 20, ly + lh - 110, rw - 40, 88, PANEL, LINE, 1.2, 10))
P.append(text(rx + 38, ly + lh - 80, "本文的对策 → 共享专家隔离（第 3 页）", 15, weight=700, fill=ORANGE))
P.append(text(rx + 38, ly + lh - 52, wrap("留出几个必经的共享专家专门装通用知识，路由专家就不必各存一份", rw - 76, 13.5), 13.5, fill=MUTED, lh=1.4))

# ---------- bottom: goal ----------
by = ly + lh + 20
P.append(rect(60, by, W - 120, H - 60 - by, ORANGE_LL, ORANGE, 1.4, 12))
P.append(text(84, by + 38, "目标：专家专精（expert specialization）—— 每个专家获得不重叠、且集中的知识", 18, weight=800, fill=ORANGE))
P.append(text(84, by + 70, "论文的判断：这两个问题使现有 MoE 达不到 MoE 模型理论上的性能上界。上界用同总参数的稠密模型来近似（第 5 页的 Dense×16）", 14, fill=INK))
P.append(text(84, by + 96, "两条策略都保持专家总参数与计算量不变，只改结构，所以对比是公平的（论文图 2 注）", 14, fill=MUTED))

P.append(footer(1))
render("01-problem", "".join(P))
