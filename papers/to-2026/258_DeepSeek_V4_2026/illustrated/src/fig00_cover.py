"""00 · 封面：一句话贡献 + 核心视觉（同一段 1M 上下文在 CSA / HCA 里被压成多少 KV 条目）+ 4 个关键数字"""
from lib import *

P = []
# ---------------- left: title block ----------------
P.append(text(60, 92, "论文方法图解 · 共 8 张", 17, fill=MUTED, weight=700))
P.append(text(60, 152, "DeepSeek-V4", 46, weight=800))
P.append(text(60, 208, "先压缩 KV，再稀疏挑选：百万 token 上下文变成常规配置", 24, weight=600))
P.append(text(60, 242, "DeepSeek-AI · arXiv 2026-04-26（v1，preview）· Towards Highly Efficient Million-Token Context Intelligence", 12.5, fill=MUTED))

P.append(rect(60, 272, 660, 214, PANEL, LINE, 1.4, 12))
P.append(text(84, 306, "一句话", 15, weight=700))
P.append(text(84, 342, ["沿用 DeepSeekMoE 和 MTP，换掉三样东西：注意力改成 **CSA + HCA**",
                        "交替的混合压缩注意力，残差连接换成 **mHC**，优化器换成 **Muon**。",
                        "1M 上下文下，V4-Pro 的单 token FLOPs 只有 V3.2 的 27%，KV cache",
                        "只有 10%。后训练先分领域训专家（SFT + GRPO），再用多教师",
                        "on-policy 蒸馏合成一个模型；论文称 V4-Pro-Max 刷新了开源模型的最好成绩。"], 16, lh=1.62))

P.append(text(60, 518, "目录", 15, weight=700, fill=MUTED))
toc = ["01 方法总览：层结构与训练流程", "02 混合注意力：CSA 与 HCA",
       "03 效率：FLOPs 与 KV cache", "04 mHC：双随机矩阵约束的残差",
       "05 Muon 与训练稳定性", "06 后训练：专家 → 多教师 OPD",
       "07 结果与局限"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 340, 548 + row * 28, t, 14.5))

# ---------------- right: core visual ----------------
rx, ry, rw, rh = 770, 60, 770, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "同一段长度为 n 的上下文，一层注意力要面对多少个 KV 条目（§2.3）", 17, weight=700))
P.append(text(rx + 24, ry + 64, "条形长度按比例画（示意）；灰 = 未压缩的原始序列；蓝 = V4 的两种压缩注意力", 13.5, fill=MUTED))

bx, bwid = rx + 24, rw - 48


def bar_row(y, title, sub, frac, col, fill, notes, sel=None):
    out = [text(bx, y, title, 16, weight=800, fill=col),
           text(bx + estimate_width(title, 16) + 12, y, sub, 13.5, fill=MUTED)]
    out.append(rect(bx, y + 14, bwid, 34, "#FFFFFF", LINE, 1, 6))
    w = max(bwid * frac, 4)
    out.append(rect(bx, y + 14, w, 34, fill, col, 1.4, 6 if w > 12 else 1))
    if sel:
        for xx in sel:
            out.append(rect(bx + xx, y + 14, 3, 34, ORANGE, ORANGE, 0, 0))
    for j, n in enumerate(notes):
        out.append(text(bx, y + 74 + j * 24, n, 14))
    return "".join(out)


y0 = ry + 108
P.append(bar_row(y0, "原始序列", "每个 token 一条 KV", 1.0, MUTED, PANEL2,
                 ["长度 n（最长 1M）；vanilla 注意力的计算随 n 平方增长，KV cache 随 n 线性增长"]))
# token ticks on the raw bar
for k in range(1, 64):
    xx = bx + bwid * k / 64
    P.append(line(xx, y0 + 16, xx, y0 + 46, "#E2E8F0", 1))

y1 = y0 + 128
sel = [bwid * 0.25 * f for f in (0.08, 0.21, 0.37, 0.55, 0.71, 0.93)]
P.append(bar_row(y1, "CSA", "Compressed Sparse Attention", 0.25, BLUE, BLUE_L,
                 ["每 m = 4 个 token 压成 1 条（重叠压缩）→ 约 n/4 条",
                  "lightning indexer 再挑 top-k 条（Pro 1024 / Flash 512）+ 最近 128 个未压缩 KV"], sel))
P.append(tag(bx + bwid * 0.25 + 14, y1 + 19, "橙色细线 = 被 top-k 选中的条目（示意）", ORANGE_LL, ORANGE, 12.5, 9, 24))

y2 = y1 + 152
P.append(bar_row(y2, "HCA", "Heavily Compressed Attention", 1 / 128, BLUE, BLUE,
                 ["每 m′ = 128 个 token 压成 1 条（不重叠）→ 约 n/128 条，全部参与 dense 注意力",
                  "同样附加最近 128 个未压缩 KV 的滑窗分支"]))
P.append(text(bx + 16, y2 + 37, "← 只有原来的 1/128", 13.5, fill=BLUE, weight=700))

y3 = y2 + 136
P.append(rect(bx, y3, bwid, 92, PANEL, "none", 0, 10))
P.append(text(bx + 18, y3 + 30, "两者在层间交替（Pro：前两层 HCA；Flash：前两层纯滑窗）", 14.5, weight=700))
P.append(text(bx + 18, y3 + 58, "1M 时 n/4 约 25 万条、n/128 约 8 千条（自己算）；KV 条目只有一个头，", 13.5, fill=MUTED))
P.append(text(bx + 18, y3 + 80, "同时充当 key 和 value（shared-KV MQA）", 13.5, fill=MUTED))

# ---------------- bottom stat cards ----------------
cy = 716
stats = [("1M", "上下文长度", "Pro 与 Flash 都原生支持（§1）", INK),
         ("1.6T / 49B", "V4-Pro：总参数 / 激活参数", "61 层 · 384 路由专家 · 33T token", BLUE),
         ("284B / 13B", "V4-Flash：总参数 / 激活参数", "43 层 · 256 路由专家 · 32T token", BLUE),
         ("27% / 10%", "1M 时 V4-Pro 单 token FLOPs / KV", "相对 V3.2；Flash 为 10% / 7%（§1）", BLUE)]
cw = (W - 120 - 3 * 20) / 4
for i, (big, lab, sub, col) in enumerate(stats):
    x = 60 + i * (cw + 20)
    P.append(rect(x, cy, cw, 124, "#FFFFFF", LINE, 1.2, 12))
    P.append(text(x + 22, cy + 52, big, 34, weight=800, fill=col))
    P.append(text(x + 22, cy + 84, lab, 15, weight=600))
    P.append(text(x + 22, cy + 110, sub, 13, fill=MUTED))

P.append(text(60, H - 22, SOURCE, 13, fill=FAINT))
P.append(text(W - 60, H - 22, f"00 / {TOTAL_PAGES:02d}", 15, fill=MUTED, weight=600, anchor="end"))
render("00-cover", "".join(P))
