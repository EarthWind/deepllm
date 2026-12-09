"""03 · 无辅助损失的负载均衡（§2.1.2 式 12–20，§4.2，§4.5.2–4.5.3，表 5，图 9）"""
from lib import *

P = []
P.append(header("无辅助损失的负载均衡：bias 只决定选谁，权重仍按原始 affinity 给",
                "蓝 = V3 的路由与均衡做法；灰 = 纯辅助损失基线 / 示意中被挤掉的专家。左侧数值是示意，右侧数值取自表 5 与 §4.5.3",
                3, "核心机制 A · §2.1.2 · §4.5.2 · §4.5.3"))

top, bot = 172, 798
# ================= left: select vs weight =================
lx, lw = 60, 520
P.append(rect(lx, top, lw, bot - top, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 20, top + 32, "① 一个 token 的路由（示意：6 个专家选 K = 2）", 16, weight=700))
P.append(text(lx + 20, top + 64, "s_{i,t} = Sigmoid(u_{t}^{T} e_{i})", 17, family=MATH, weight=700))
P.append(text(lx + 290, top + 64, "V2 用 softmax，V3 改用 sigmoid", 12.5, fill=MUTED))

s = [0.80, 0.75, 0.40, 0.70, 0.30, 0.55]
b = [-0.20, -0.10, 0.05, 0.10, 0.00, 0.08]
sel = {1, 3}
hdr_y = top + 104
cols_x = [lx + 20, lx + 90, lx + 170, lx + 250, lx + 340, lx + 430]
for x, h in zip(cols_x, ["专家", "s_{i,t}", "b_{i}", "s + b", "选中？", "g_{i,t}"]):
    P.append(text(x, hdr_y, h, 13.5, weight=700, fill=MUTED))
tot = sum(s[i] for i in sel)
for i in range(6):
    y = hdr_y + 16 + i * 38
    chosen = i in sel
    P.append(rect(lx + 12, y, lw - 24, 32, BLUE_LL if chosen else ("#F3F4F6" if i == 0 else "#FFFFFF"),
                  BLUE if chosen else LINE, 1.2, 6))
    cy = y + 21
    P.append(text(cols_x[0], cy, f"E{i + 1}", 14, weight=700, fill=BLUE if chosen else INK))
    P.append(text(cols_x[1], cy, f"{s[i]:.2f}", 14, family=MONO))
    P.append(text(cols_x[2], cy, f"{b[i]:+.2f}", 14, family=MONO, fill=MUTED))
    P.append(text(cols_x[3], cy, f"{s[i] + b[i]:.2f}", 14, family=MONO, weight=700 if chosen else 400, fill=BLUE if chosen else INK))
    P.append(text(cols_x[4], cy, "✓ Top-2" if chosen else "—", 13.5, weight=700 if chosen else 400, fill=BLUE if chosen else FAINT))
    P.append(text(cols_x[5], cy, f"{s[i] / tot:.2f}" if chosen else "0", 14, family=MONO, weight=700 if chosen else 400, fill=BLUE if chosen else FAINT))
ey = hdr_y + 16 + 6 * 38 + 22
P.append(text(lx + 20, ey, ["E1 的原始 s 最高，但它近来过载、b 被压低，所以这次没被选上；",
                            "E2、E4 选中后，门控 = 0.75 / (0.75 + 0.70) 与 0.70 / 1.45（自己算）。"], 13, fill=MUTED, lh=1.55))

fy = ey + 58
P.append(rect(lx + 12, fy, lw - 24, 128, PANEL, LINE, 1.2, 10))
P.append(text(lx + 28, fy + 30, "选谁：按 s_{i,t} + b_{i} 取 Top-K_{r}（式 16）", 14.5, weight=700, fill=BLUE))
P.append(text(lx + 28, fy + 60, "给多大权重：只用原始 s_{i,t}，在选中的里归一化", 14.5, weight=700))
P.append(text(lx + 28, fy + 84, "g_{i,t} = s_{i,t} / Σ_{j∈选中} s_{j,t}（式 13）", 14, family=MATH))
P.append(text(lx + 28, fy + 112, "bias 不乘到专家输出上，也不靠梯度学，不改变语言建模目标", 13, fill=MUTED))

# ================= middle: control loop + complements =================
mx, mw = 600, 470
P.append(rect(mx, top, mw, bot - top, "#FFFFFF", LINE, 1.2, 12))
P.append(text(mx + 20, top + 32, "② bias 怎么更新：每步看整个 batch 的负载", 16, weight=700))
steps = [("训练一步", "前向时按 s + b 选专家"), ("统计负载", "整个 batch 上每个专家收到多少 token"),
         ("调 bias", "过载：b_{i} ← b_{i} − γ；欠载：b_{i} ← b_{i} + γ")]
for j, (t, d) in enumerate(steps):
    y = top + 52 + j * 66
    P.append(rect(mx + 20, y, mw - 40, 52, BLUE_LL, BLUE, 1.4, 8))
    P.append(step_badge(mx + 44, y + 26, j + 1, BLUE, 12))
    P.append(text(mx + 64, y + 22, t, 14.5, weight=800, fill=BLUE))
    P.append(text(mx + 64, y + 42, d, 13))
    if j < 2:
        P.append(arrow(mx + mw / 2, y + 52, mx + mw / 2, y + 64, BLUE, 1.4))
P.append(poly_arrow([(mx + mw - 20, top + 52 + 2 * 66 + 26), (mx + mw - 8, top + 52 + 2 * 66 + 26),
                     (mx + mw - 8, top + 78), (mx + mw - 18, top + 78)], BLUE, 1.4, r=6))
gy = top + 262
P.append(text(mx + 20, gy, "γ（bias 更新速度，§4.2）", 14, weight=700))
P.append(rect(mx + 20, gy + 12, 300, 30, BLUE, BLUE, 1, 6))
P.append(ctext(mx + 170, gy + 27, "γ = 0.001：前 14.3T token", 13, weight=700, fill="#FFFFFF"))
P.append(rect(mx + 324, gy + 12, mw - 344, 30, PANEL2, LINE, 1, 6))
P.append(ctext(mx + 324 + (mw - 344) / 2, gy + 27, "γ = 0：最后 500B", 13, weight=700, fill=MUTED))

cy0 = gy + 66
P.append(rect(mx + 20, cy0, mw - 40, 96, PANEL, LINE, 1.2, 10))
P.append(text(mx + 36, cy0 + 26, "补充的序列级平衡损失（式 17–20）", 14.5, weight=700))
P.append(text(mx + 36, cy0 + 54, "L_{Bal} = α Σ_{i} f_{i} P_{i}，α = **0.0001**", 15, family=MATH))
P.append(text(mx + 36, cy0 + 80, "权重极小，只为防止单条序列内极端失衡", 13, fill=MUTED))

ny = cy0 + 112
P.append(rect(mx + 20, ny, mw - 40, 96, PANEL, LINE, 1.2, 10))
P.append(text(mx + 36, ny + 26, "节点受限路由：每个 token 最多去 M = 4 个节点", 14.5, weight=700))
P.append(text(mx + 36, ny + 52, "每个节点取其上最高的 K_{r}/M 个 affinity 求和，", 13))
P.append(text(mx + 36, ny + 76, "选和最大的 4 个节点（K_{r}/M = 8/4 = 2，自己算）", 13))

dy = ny + 112
P.append(rect(mx + 20, dy, mw - 40, 58, BLUE_LL, BLUE, 1.2, 10))
P.append(text(mx + 36, dy + 25, "不丢 token：训练、推理都不丢", 14.5, weight=700, fill=BLUE))
P.append(text(mx + 36, dy + 46, "推理端靠冗余专家部署保持均衡（§3.4）", 12.5, fill=MUTED))

# ================= right: evidence =================
rx, rw = 1090, W - 60 - 1090
P.append(rect(rx, top, rw, bot - top, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 20, top + 32, "③ 证据（§4.5.2–4.5.3）", 16, weight=700))
P.append(text(rx + 20, top + 56, "表 5：纯辅助损失 vs 无辅助损失（基线损失强度同 V2-Lite / V2）", 12, fill=MUTED))
P.append(text(rx + 20, top + 76, "小：15.7B 总 / 2.4B 激活，1.33T token；大：228.7B / 20.9B，578B token", 12, fill=MUTED))
tx = [rx + 20, rx + 170, rx + 236, rx + 316, rx + 382]
th = top + 104
P.append(text(tx[1] + 30, th - 4, "小 MoE", 12.5, weight=700, anchor="middle", fill=MUTED))
P.append(text(tx[3] + 30, th - 4, "大 MoE", 12.5, weight=700, anchor="middle", fill=MUTED))
for x, h in zip(tx, ["基准", "辅助损失", "无辅助", "辅助损失", "无辅助"]):
    P.append(text(x, th + 18, h, 12.5, weight=700, fill=BLUE if h == "无辅助" else MUTED))
rows = [("Pile-test BPB ↓", "0.727", "0.724", "0.656", "0.652"), ("BBH", "37.3", "39.3", "66.7", "67.9"),
        ("MMLU", "51.0", "51.8", "68.3", "67.2"), ("HumanEval", "22.0", "22.6", "40.2", "46.3"),
        ("MBPP", "36.6", "35.8", "59.2", "61.2"), ("GSM8K", "27.1", "29.6", "70.7", "74.5"),
        ("MATH", "10.9", "11.1", "37.2", "39.6")]
for j, r in enumerate(rows):
    y = th + 46 + j * 26
    if j % 2 == 0:
        P.append(rect(rx + 12, y - 18, rw - 24, 26, PANEL, PANEL, 0, 4))
    P.append(text(tx[0], y, r[0], 13))
    for k in (1, 3):
        a, bb = r[k], r[k + 1]
        lower_better = j == 0
        free_better = (float(bb) < float(a)) if lower_better else (float(bb) > float(a))
        P.append(text(tx[k], y, a, 13, family=MONO, fill=MUTED))
        P.append(text(tx[k + 1], y, bb, 13, family=MONO, weight=700 if free_better else 400,
                      fill=BLUE if free_better else INK))
P.append(text(rx + 20, th + 46 + 7 * 26, "多数指标更好，但不是全部（如大模型 MMLU、小模型 MBPP）", 12, fill=MUTED))

by = th + 46 + 7 * 26 + 24
P.append(text(rx + 20, by, "batch 级 vs 序列级：验证集 loss（越低越好）", 13.5, weight=700))
P.append(text(rx + 20, by + 20, "优势来自 batch 级均衡更宽松，而不是“没有损失”本身", 12, fill=MUTED))
bt = [("", "序列级辅助损失", "无辅助损失", "batch 级辅助损失"), ("1B MoE", "2.258", "2.253", "2.253"), ("3B MoE", "2.085", "2.080", "2.080")]
bxs = [rx + 20, rx + 100, rx + 222, rx + 326]
for j, r in enumerate(bt):
    y = by + 46 + j * 24
    for k, v in enumerate(r):
        if j == 0:
            P.append(text(bxs[k], y, v, 12, weight=700, fill=BLUE if k == 2 else MUTED))
        else:
            P.append(text(bxs[k], y, v, 13, family=MONO if k else FONT, weight=700 if k in (2, 3) else 400,
                          fill=BLUE if k == 2 else (MUTED if k == 1 else INK)))

hy = by + 128
P.append(text(rx + 20, hy, "图 9：专家更“专”（16B 模型、Pile 三个领域）", 13.5, weight=700))
import random
random.seed(3)
labels = ["辅助损失", "无辅助"]
for row in range(2):
    y = hy + 14 + row * 30
    P.append(text(rx + 20, y + 15, labels[row], 12, fill=BLUE if row else MUTED, weight=700 if row else 400))
    for c in range(28):
        if row == 0:
            f = mix("#FFFFFF", "#93C5FD", 0.25 + random.random() * 0.25)
        else:
            v = random.random()
            f = mix("#FFFFFF", BLUE, 0.9) if v > 0.88 else mix("#FFFFFF", "#93C5FD", 0.05 + v * 0.35)
        P.append(f'<rect x="{rx + 90 + c * 12.5:.1f}" y="{y}" width="11" height="20" fill="{f}"/>')
P.append(text(rx + 20, hy + 90, "色块为示意（非原图数据）：无辅助损失时少数专家在某领域负载很高", 12, fill=MUTED))

P.append(rect(60, 812, W - 120, 42, PANEL, LINE, 1.2, 10))
P.append(text(80, 839, "一句话：把“负载均衡”从损失函数里拿出来，改成按负载反馈调 bias 的控制器；语言建模的梯度几乎不再被均衡项干扰，同时 batch 级均衡给专家留出分工空间。", 14))
P.append(footer(3))
render("03-aux-loss-free-routing", "".join(P))
