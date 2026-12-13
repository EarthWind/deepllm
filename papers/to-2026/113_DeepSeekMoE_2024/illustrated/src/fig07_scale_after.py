"""07 · 放大到 16B / 145B（§5–§7，表 3、4、6），以及论文之后（DeepSeek-V2 / V3 等）"""
from lib import *

P = []
P.append(header("放大到 16B 与 145B：约 40% 的计算追平稠密 7B；之后成了 DeepSeek 的 MoE 底座",
                "§5–§7。蓝 = 16B；黑 = 145B；橙 = 论文之后（不在原文中）。FLOPs 均为每 4K token",
                7, "放大 · §5–§7 / 之后"))

ty = 172
cw = (W - 120 - 2 * 20) / 3
ch = 500

# ---------- 16B ----------
x1 = 60
P.append(card(x1, ty, cw, ch, "DeepSeekMoE 16B（§5）", "28 层，hidden 2048；第 1 层保留稠密 FFN", accent=BLUE))
s, y = bullets(x1 + 20, ty + 90, ["2 共享 + 64 路由选 6，专家 0.25 × FFN",
                                  "16.4B 总参 / 2.8B 激活，2T token，100K 词表",
                                  "第 1 层不换 MoE：其负载均衡收敛特别慢"], cw - 44, 13.5, gap=3)
P.append(s)
P.append(text(x1 + 20, y + 14, "对 DeepSeek 7B（同 2T 语料，表 3）", 14, weight=800))
cmp16 = [("FLOPs", "183.5T", "74.4T"), ("Pile BPB ↓", "0.75", "0.74"), ("TriviaQA", "59.7", "64.8"),
         ("NQ", "22.2", "25.5"), ("MMLU", "48.2", "45.0"), ("CEval", "45.0", "40.6")]
P.append(text(x1 + 170, y + 42, "7B 稠密", 12.5, weight=700, fill=MUTED))
P.append(text(x1 + 270, y + 42, "MoE 16B", 12.5, weight=700, fill=BLUE))
for k, (n, a, b) in enumerate(cmp16):
    yy = y + 66 + k * 24
    P.append(text(x1 + 24, yy, n, 13.5, weight=600))
    P.append(text(x1 + 170, yy, a, 13.5))
    worse = n in ("MMLU", "CEval")
    P.append(text(x1 + 270, yy, b, 13.5, weight=800, fill=MUTED if worse else BLUE))
yy = y + 66 + 6 * 24 + 8
P.append(text(x1 + 20, yy, wrap("计算量 40.5%；多选题偏弱，论文归因于注意力参数只有约 0.5B（7B 有 2.5B）", cw - 44, 13), 13, fill=MUTED, lh=1.4))
P.append(text(x1 + 20, yy + 48, wrap("对 LLaMA2 7B：39.6% 计算，多数基准更好（表 4）；单张 40GB GPU 可部署，不需量化", cw - 44, 13), 13, fill=INK, lh=1.4, weight=600))

# ---------- 145B ----------
x2 = x1 + cw + 20
P.append(card(x2, ty, cw, ch, "DeepSeekMoE 145B（§7，初步）", "62 层，hidden 4096；只训了 245B token", accent=INK))
s, y = bullets(x2 + 20, ty + 90, ["4 共享 + 128 路由选 12，专家 0.125 × FFN",
                                  "144.6B 总参 / 22.2B 激活；专家并行到 4 个设备",
                                  "对比的 4 个模型同语料、同 245B token"], cw - 44, 13.5, gap=3)
P.append(s)
rows = [("DeepSeek 67B（稠密）", 2057.5, 1.905, 45.1, FAINT),
        ("GShard 137B", 572.7, 1.961, 26.3, FAINT),
        ("DeepSeekMoE 145B", 585.6, 1.876, 39.4, INK),
        ("142B 半激活（2 + 6）", 374.6, 1.888, 37.5, MUTED)]
P.append(text(x2 + 20, y + 14, "表 6", 14, weight=800))
P.append(text(x2 + 200, y + 14, "FLOPs", 12.5, weight=700, fill=MUTED))
P.append(text(x2 + 290, y + 14, "Pile ↓", 12.5, weight=700, fill=MUTED))
P.append(text(x2 + 370, y + 14, "MMLU", 12.5, weight=700, fill=MUTED))
for k, (n, f, pl, mm, col) in enumerate(rows):
    yy = y + 44 + k * 30
    P.append(text(x2 + 20, yy, n, 13, weight=700 if col == INK else 500))
    P.append(text(x2 + 200, yy, f"{f}T", 13))
    P.append(text(x2 + 290, yy, f"{pl}", 13, weight=800 if col == INK else 400))
    P.append(text(x2 + 370, yy, f"{mm}", 13))
yy = y + 44 + 4 * 30 + 6
s, _ = bullets(x2 + 20, yy, ["同规模下明显胜过 GShard 137B",
                             "以 28.5% 的计算与 DeepSeek 67B 相当；半激活版 18.2%",
                             "同样在多选题（MMLU、CEval）上落后稠密模型"], cw - 44, 13.5, gap=3)
P.append(s)

# ---------- after ----------
x3 = x2 + cw + 20
P.append(card(x3, ty, cw, ch, "论文之后（不在原文中）", "两条策略成为 DeepSeek 后续模型的 MoE 层", accent=ORANGE))
items = [("DeepSeek-V2（2024-05）", ["2 共享 + 160 路由选 6", "236B 总参 / 21B 激活", "加入设备受限路由、通信均衡损失"]),
         ("DeepSeek-V3（2024-12）", ["1 共享 + 256 路由选 8", "门控改 sigmoid；无辅助损失的偏置均衡", "671B 总参 / 37B 激活"]),
         ("其他模型", ["Qwen1.5-MoE 采用细粒度 + 共享专家", "Qwen3-MoE 去掉了共享专家"])]
y = ty + 92
for h, lst in items:
    P.append(text(x3 + 20, y, h, 14.5, weight=800, fill=ORANGE if "DeepSeek" in h else INK))
    s, y = bullets(x3 + 20, y + 26, lst, cw - 44, 13.5, gap=2)
    P.append(s)
    y += 16
P.append(text(x3 + 20, ty + ch - 22, "V2 / V3 细节以各自技术报告为准", 12.5, fill=MUTED))

# ---------- bottom timeline ----------
by = ty + ch + 20
bh = H - 60 - by
P.append(rect(60, by, W - 120, bh, "#FFFFFF", LINE, 1.2, 12))
tl = [("2017", "Sparsely-Gated MoE"), ("2020", "GShard top-2"), ("2021", "Switch top-1"), ("2022", "DeepSpeed-MoE 共享专家原型"),
      ("2024-01", "DeepSeekMoE"), ("2024-05", "DeepSeek-V2"), ("2024-12", "DeepSeek-V3")]
lx0, lx1 = 170, W - 170
ly = by + bh / 2 - 4
P.append(line(lx0, ly, lx1, ly, LINE, 2))
for k, (d, n) in enumerate(tl):
    x = lx0 + k * (lx1 - lx0) / (len(tl) - 1)
    key = n == "DeepSeekMoE"
    after = k > 4
    col = ORANGE if after else (INK if key else FAINT)
    P.append(circle(x, ly, 9 if key else 6, col, col, 1))
    P.append(text(x, ly - 16, d, 13, weight=700, fill=col if col != FAINT else MUTED, anchor="middle"))
    P.append(text(x, ly + 28, n, 13.5 if key else 12.5, weight=800 if key else 500, anchor="middle"))

P.append(footer(7))
render("07-scale-and-after", "".join(P))
