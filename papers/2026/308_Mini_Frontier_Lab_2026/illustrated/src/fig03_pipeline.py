"""03 · 任务怎么造：四步流水线 + pushforward 例子（§2.2、图 3、图 5）"""
from lib import *

P = []
P.append(header("任务怎么造：Agent 流水线四步，Frontier 会随记录被刷新而上调",
                "§2.2、图 3。从公开 PR、技术报告和论文里找想法，让 Agent 复现并研究出最好的做法，再打包、定线；之后有新纪录就继续往前推。蓝 = 流水线步骤；橙 = Frontier 与纪录",
                3, "构建流水线 · §2.2"))

ty = 172
steps = [("01 找想法", ["读开源训练 / 部署框架、技术报告、", "论文和博客，记进想法目录",
                        "只收需要整台 8 卡节点、",
                        "保留大规模训练机制的想法"],
          "3,115 个来源 → 171 个想法"),
         ("02 自动研究", ["Agent 在 8 卡上复现想法、", "定下开放式指标并反复挑刺，",
                          "让指标难以被钻空子；", "再给更长时间和专家提示去解"],
          "最佳可复现做法 = golden recipe"),
         ("03 打包定线", ["按 Harbor 格式打包；", "基线 = 什么都不做的分数；",
                          "专家参考 golden recipe 的", "重放分数设 Frontier bar"],
          "找 recipe 常要 ≥150 Agent 小时"),
         ("04 往前推", ["超过 Frontier 的试验先重放确认，", "再启动 pushforward 继续改进；",
                        "是否上调 Frontier 由专家决定，", "每次改动都记录，可重新打分"],
          "pushforward 不进排行榜")]
n = len(steps)
gap = 34
sw_ = (W - 120 - gap * (n - 1)) / n
for i, (t, body, foot) in enumerate(steps):
    x = 60 + i * (sw_ + gap)
    acc = ORANGE if i == 3 else BLUE
    P.append(rect(x, ty, sw_, 212, "#FFFFFF", LINE, 1.2, 12))
    P.append(rect(x, ty, sw_, 46, acc, acc, 1, 12))
    P.append(rect(x, ty + 30, sw_, 16, acc, acc, 1, 0))
    P.append(text(x + 18, ty + 31, t, 17, weight=800, fill="#FFFFFF"))
    P.append(text(x + 18, ty + 78, body, 14, lh=1.55))
    P.append(rect(x + 14, ty + 158, sw_ - 28, 38, ORANGE_LL if i == 3 else BLUE_LL, "none", 0, 8))
    P.append(ctext(x + sw_ / 2, ty + 177, foot, 13.5, weight=700, fill=acc))
    if i < n - 1:
        P.append(arrow(x + sw_ + 4, ty + 106, x + sw_ + gap - 4, ty + 106, INK, 2))

# ---------- bottom-left: PR sources ----------
by = ty + 232
bh = H - 60 - by
lw = 470
P.append(rect(60, by, lw, bh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(84, by + 32, "想法的来源（图 5、§2.4）", 16.5, weight=800))
P.append(text(84, by + 56, "目录引用 96 个仓库的 430 个公开 PR；171 个想法中 113 个至少引用一个", 12.5, fill=MUTED))
repos = [("vLLM", 42), ("modded-nanogpt", 37), ("verl", 27), ("SAELens", 24), ("TRL", 23), ("prime-rl", 19), ("SkyRL", 16)]
for k, (r, v) in enumerate(repos):
    y = by + 76 + k * 34
    P.append(text(84, y + 18, r, 14, weight=600))
    P.append(hbar(220, y + 3, 200, 22, v / 42, BLUE, f"{v}", 13.5))
P.append(text(84, by + bh - 16, "想法按阶段：RL 69、Agent 33、预训练 25、对齐部署 25、中期 / SFT 19", 12.5, fill=MUTED))

# ---------- bottom-right: pushforward ----------
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(rect(rx, by, rw, bh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, by + 32, "例：mfl06-lossless-speculative-rl-9b，每次 RL 更新的加速比（图 3 面板 04、§2.2）", 16.5, weight=800))
P.append(text(rx + 24, by + 56, "横轴按纪录出现的先后排，不是原图的 Agent 小时刻度；原图横轴累计到 161 Agent 小时", 12.5, fill=MUTED))
# chart
cx, cy, cw, ch = rx + 70, by + 84, 480, 290
def Y(v):
    return cy + ch - (v - 0.9) / (2.4 - 0.9) * ch
for v in (1.0, 1.5, 2.0):
    P.append(line(cx, Y(v), cx + cw, Y(v), LINE, 1))
    P.append(text(cx - 10, Y(v) + 5, f"{v:.1f}×", 12.5, fill=MUTED, anchor="end"))
P.append(rect(cx, Y(2.08) - 6, cw, 12, ORANGE_L, "none", 0, 2))
P.append(line(cx, Y(2.08), cx + cw, Y(2.08), ORANGE, 2))
P.append(text(cx + 6, Y(2.08) - 12, "新 Frontier 2.08×（色带 = ±1 SD 评分噪声）", 12.5, fill=ORANGE, weight=700))
P.append(line(cx, Y(1.655), cx + cw, Y(1.655), ORANGE, 1.5, dash="6 5"))
P.append(text(cx + cw - 4, Y(1.655) + 20, "旧 Frontier 1.655×", 12.5, fill=ORANGE, anchor="end"))
P.append(line(cx, Y(0.98), cx + cw, Y(0.98), MUTED, 1.2, dash="3 4"))
P.append(text(cx + cw - 4, Y(0.98) - 8, "基线 0.98×", 12.5, fill=MUTED, anchor="end"))
recs = [("1", 1.51), ("4", 1.77), ("5", 1.84), ("6", 1.90), ("7", 1.96), ("8", 2.15), ("9", 2.18)]
pts = []
for k, (lab, v) in enumerate(recs):
    x = cx + 40 + k * (cw - 80) / (len(recs) - 1)
    pts.append((x, Y(v)))
d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
P.append(path(d, BLUE, 2))
for (x, y), (lab, v) in zip(pts, recs):
    col = ORANGE if lab == "9" else BLUE
    P.append(circle(x, y, 7, col, col))
    P.append(text(x - (14 if lab == "4" else 0), y - 13 if (v > 2.1 or lab == "4") else y + 26, f"{v:.2f}×", 12, anchor="end" if lab == "4" else "middle", weight=700, fill=col))
    P.append(text(x, cy + ch + 20, lab, 12.5, anchor="middle", fill=MUTED, weight=700))
# notes
nx = cx + cw + 40
notes = [("1", "1.51×", "4-token drafting，16k 草稿词表，学习的校正"),
         ("4", "1.77×", "两阶段 drafter；块验证（超过当时 Frontier）"),
         ("5", "1.84×", "更强 drafter，随 batch 自适应草稿深度"),
         ("6", "1.90×", "按接受率训练 drafter，更快验证"),
         ("7", "1.96×", "重训 5-token drafter，更快引擎步"),
         ("8", "2.15×", "drafter 读目标模型被拒草稿的 logits"),
         ("9", "2.18×", "INT4 drafter，更多 rollout（新 recipe）")]
nw = rx + rw - 24 - nx
for k, (a, b, c) in enumerate(notes):
    y = cy + k * 33
    P.append(text(nx, y + 16, a, 13, weight=800, fill=ORANGE if a == "9" else BLUE))
    P.append(text(nx + 22, y + 16, b, 13, weight=700))
    P.append(text(nx + 76, y + 16, wrap(c, nw - 76, 12.5)[0], 12.5))
P.append(text(nx, cy + ch + 20, "专家最终把 Frontier 从 1.655× 上调到 2.08×", 13, weight=700, fill=ORANGE))

P.append(footer(3))
render("03-pipeline", "".join(P))
