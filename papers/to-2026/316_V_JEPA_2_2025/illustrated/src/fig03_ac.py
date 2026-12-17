"""03 · V-JEPA 2-AC：输入怎样组织、帧级块因果注意力、teacher forcing 与 rollout 两种损失（§3.1、图 6、附录 B.1）"""
from lib import *

P = []
P.append(header("V-JEPA 2-AC：冻结编码器，只训一个“给定动作、预测下一帧表示”的预测器",
                 "§3.1、图 6：Droid 原始数据里不到 62 小时的视频和末端状态，没有奖励、任务描述或成败标签；预测器约 3 亿参数",
                 3, "03 · 第二阶段：动作条件世界模型"))
TOP = 176

# ---------------- ① inputs ----------------
AW = 760
P.append(rect(60, TOP, AW, 300, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, TOP + 32, "① 每个时间步的输入（式 2 之前的定义）", 16, weight=800))
items = [("x_{k}", "一帧画面 256×256", INK, "#FFFFFF"),
         ("z_{k}", "冻结 ViT-g 编码：16×16×1408", BLUE, BLUE_L),
         ("s_{k}", "末端状态 7 维：位置 3 + 姿态 3 + 夹爪 1", GREEN, GREEN_L),
         ("a_{k}", "动作 = s_{k+1} − s_{k}，也是 7 维", GREEN, GREEN_L)]
for i, (a, b, col, fill) in enumerate(items):
    y = TOP + 56 + i * 40
    P.append(chip(80, y, 56, 30, a, fill, col, col, 14, 800))
    P.append(text(150, y + 20, b, 13.5))
P.append(text(80, TOP + 236, "排成 token：每个时间步 [a, s, 256 个 patch] = 258 个，各用一个线性层映射到 1024 维", 13, weight=700))
seq_x, seq_y = 80, TOP + 254
for k in range(3):
    x = seq_x + k * 220
    P.append(rect(x, seq_y, 18, 22, GREEN, "none", 0, 3))
    P.append(rect(x + 21, seq_y, 18, 22, GREEN_L, GREEN, 1, 3))
    for j in range(12):
        P.append(rect(x + 44 + j * 12, seq_y, 10, 22, BLUE_L, BLUE, 0.8, 2))
    P.append(text(x + 196, seq_y + 16, "…", 13, fill=MUTED))
P.append(text(seq_x + 660, seq_y + 16, "t = 1, 2, 3 …", 12, fill=MUTED))

# ---------------- ② block-causal ----------------
BX = 60 + AW + 18
BW = W - 60 - BX
P.append(rect(BX, TOP, BW, 300, "#FFFFFF", LINE, 1.2, 12))
P.append(text(BX + 20, TOP + 32, "② 帧级块因果注意力", 16, weight=800))
T, c = 4, 46
gx, gy = BX + 70, TOP + 62
for i in range(T):
    for j in range(T):
        on = j <= i
        P.append(rect(gx + j * c, gy + i * c, c - 4, c - 4, GREEN if on else PANEL2, "none", 0, 4))
    P.append(text(gx - 10, gy + i * c + 27, f"t={i + 1}", 12, fill=MUTED, anchor="end"))
    P.append(ctext(gx + i * c + c / 2 - 2, gy - 10, f"t={i + 1}", 12, fill=MUTED))
P.append(text(gx + T * c + 20, gy + 20, wrap("行 = 查询所在的时间步，列 = 被看的时间步；每格是一个 258×258 的块。", BW - T * c - 110, 12.5), 12.5, fill=MUTED, lh=1.45))
P.append(text(gx + T * c + 20, gy + 100, wrap("同一帧里动作、状态、patch 全部互相可见；只看当前帧和之前的帧。", BW - T * c - 110, 12.5), 12.5, fill=INK, lh=1.45))
P.append(text(BX + 20, TOP + 282, "patch 用 3D-RoPE；动作、状态 token 只加时间维的 RoPE。24 层、16 头、1024 维", 12.5, fill=MUTED))

# ---------------- ③ losses ----------------
y2 = TOP + 318
LW2 = 1000
P.append(rect(60, y2, LW2, 356, "#FFFFFF", LINE, 1.2, 12))
P.append(text(80, y2 + 32, "③ 两种损失相加（式 2–4，图 6）", 16, weight=800))


def chain(x0, y0, title, sub, rollout):
    out = [text(x0, y0, title, 15, weight=800, fill=GREEN), text(x0, y0 + 22, sub, 12.5, fill=MUTED)]
    cw = 96
    for k in range(1, 4):
        out.append(chip(x0 + k * cw, y0 + 50, 60, 32, f"ẑ_{{{k + 1}}}", GREEN_L, GREEN, GREEN, 14, 800))
        out.append(arrow(x0 + k * cw + 30, y0 + 128, x0 + k * cw + 30, y0 + 86, GREEN, 1.4))
    out.append(rect(x0 - 6, y0 + 100, 4 * cw - 24, 28, GREEN_LL, GREEN, 1.2, 6))
    out.append(ctext(x0 - 6 + (4 * cw - 24) / 2, y0 + 114, "AC 预测器（块因果）", 12.5, fill=GREEN, weight=700))
    for k in range(3):
        x = x0 + k * cw
        if rollout and k > 0:
            out.append(rect(x, y0 + 166, 60, 32, GREEN_L, GREEN, 1.4, 6, dash="4 3"))
            out.append(ctext(x + 30, y0 + 182, f"ẑ_{{{k + 1}}}", 14, fill=GREEN, weight=800))
            out.append(path(f"M{x + 62},{y0 + 66} C{x + 82},{y0 + 66} {x + 82},{y0 + 150} {x + 44},{y0 + 164}", GREEN, 1.4, arrow=True, dash="4 3"))
        else:
            out.append(chip(x, y0 + 166, 60, 32, f"z_{{{k + 1}}}", BLUE_L, BLUE, BLUE, 14, 800))
        out.append(arrow(x + 30, y0 + 164, x + 30, y0 + 132, BLUE if not (rollout and k > 0) else GREEN, 1.4))
    out.append(text(x0, y0 + 230, "目标：真实的 z_{2}、z_{3}、z_{4}，逐个算 L1", 12.5, fill=INK))
    return "".join(out)


P.append(chain(100, y2 + 70, "Teacher forcing（T = 15）", "每一步都喂真实的 z_{k}（蓝），预测 ẑ_{k+1}", False))
P.append(chain(560, y2 + 70, "Rollout（T = 2）", "除第一帧外，喂的是自己的预测（虚线）", True))
P.append(text(80, y2 + 326, "总损失 = 两者相加，只更新预测器 φ。rollout 只取 2 步，梯度只穿过一次递归；图中 T 缩为 4 帧（示意）", 12.5, fill=INK))

# ---------------- ④ details ----------------
NX = 60 + LW2 + 18
NW = W - 60 - NX
P.append(rect(NX, y2, NW, 356, PANEL, LINE, 1.2, 12))
P.append(text(NX + 20, y2 + 32, "训练细节与官方实现", 16, weight=800))
svg, _ = bullets(NX + 20, y2 + 62, [
    "4 秒片段、每秒 4 帧 = 16 帧；只用左侧相机；丢掉短于 4 秒的视频后剩 < 62 小时、约 2.3 万条轨迹",
    "AdamW，学习率 4.5K 步预热 → 85.5K 步恒定 → 4.5K 步降到 0，共 94.5K 步；批大小 256",
    "官方 droid-256px-8f.yaml 用 8 帧（2 秒），不是 16 帧",
    "官方代码：预测和目标都先 layer norm；rollout 对 ẑ_{2}、ẑ_{3} 两帧都算损失；冻结的是 EMA 目标编码器",
], NW - 40, 12.5, 1.45, 8)
P.append(svg)
P.append(footer(3))
render("03-action-conditioned", "".join(P))
