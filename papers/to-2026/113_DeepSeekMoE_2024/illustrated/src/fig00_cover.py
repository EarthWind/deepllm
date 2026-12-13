"""00 · 封面：一句话贡献 + 论文图 2 的三步演变 + 关键数字"""
from lib import *

P = []
P.append(text(60, 92, "论文方法图解 · 共 8 张", 17, fill=MUTED, weight=700))
P.append(text(60, 150, "DeepSeekMoE", 48, weight=800))
P.append(tag(424, 116, "细粒度专家 + 共享专家", fill=ORANGE, size=16, h=30, pad=12))
P.append(text(60, 204, "参数量和计算量都不变，只改专家怎么切、哪些专家常驻", 23, weight=600))
P.append(text(60, 238, "Damai Dai、Chengqi Deng、Chenggang Zhao 等 · DeepSeek-AI / 北京大学 / 清华大学 / 南京大学", 13.5, fill=MUTED))
P.append(text(60, 258, "arXiv:2401.06066（首次公开 2024-01-11，本图解依据 v1）", 13.5, fill=MUTED))

P.append(rect(60, 282, 660, 222, PANEL, LINE, 1.4, 12))
P.append(text(84, 316, "一句话", 15, weight=700))
P.append(text(84, 352, ["GShard 式 MoE 只有 8–16 个大专家、每个 token 选 1–2 个，",
                        "一个专家被迫装下杂七杂八的知识（**知识混杂**），",
                        "各专家又都要重复学通用知识（**知识冗余**）。",
                        "DeepSeekMoE 把专家**切细**（mN 个里选 mK 个），再**隔离** K_{s} 个**共享专家**",
                        "让所有 token 必经，专门放通用知识，路由专家各管一摊。"], 16.5, lh=1.6))

P.append(text(60, 536, "目录", 15, weight=700, fill=MUTED))
toc = ["01 问题：知识混杂与知识冗余", "02 细粒度专家切分",
       "03 共享专家隔离", "04 负载均衡：专家级与设备级",
       "05 2B 验证：逼近 MoE 上界", "06 专家专精分析",
       "07 放大到 16B / 145B，以及之后"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 340, 564 + row * 26, t, 14.5))

# ---------------- right: Fig 2 miniature ----------------
rx, ry, rw, rh = 770, 60, 770, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "论文图 2：同样的专家参数、同样的计算量，三种切法", 18, weight=700))
P.append(text(rx + 24, ry + 64, "深色 = 本 token 激活的专家；蓝 = 路由专家；橙 = 共享专家（不经路由，总是激活）", 13.5, fill=MUTED))

rows = [
    ("(a) 传统 top-2", "16 个标准大小专家，选 2 个", 16, 1.0, [2, 9], 0, "N=16，K=2"),
    ("(b) + 细粒度切分", "每个专家切成 m=4 份：64 个小专家，选 8 个", 64, 0.25, [1, 6, 9, 20, 33, 38, 47, 58], 0, "mN=64，mK=8"),
    ("(c) + 共享专家隔离", "1 个共享（必经）+ 63 个路由里选 7 个", 64, 0.25, [5, 9, 20, 33, 38, 47, 58], 1, "K_{s}=1，选 mK−K_{s}=7"),
]
ux = rx + 40
uw = rw - 80
for k, (title, sub, n, rel, act, ns, note) in enumerate(rows):
    y = ry + 100 + k * 160
    P.append(text(ux, y + 18, title, 16, weight=800, fill=ORANGE if k else INK))
    P.append(text(ux + 190, y + 18, sub, 13.5, fill=MUTED))
    P.append(text(ux + uw, y + 18, note, 13.5, fill=INK, weight=700, anchor="end"))
    gap = 4 if n == 16 else 1.6
    bw = (uw - gap * (n - 1)) / n
    bh = 64 if n == 16 else 64

    def fill_fn(i, act=act, ns=ns):
        if i < ns:
            return ORANGE
        return BLUE if i in act else BLUE_LL

    def stroke_fn(i, act=act, ns=ns):
        if i < ns:
            return ORANGE
        return BLUE if i in act else BLUE_L
    P.append(expert_row(ux, y + 36, n, bw, bh, gap, fill_fn, stroke_fn))
    # height hint of expert size
    P.append(text(ux, y + 124, f"每个专家 = {rel:g} × 标准 FFN · 激活参数 = 2 × 标准 FFN", 12.5, fill=MUTED))

P.append(rect(rx + 24, ry + rh - 70, rw - 48, 52, ORANGE_LL, ORANGE, 1.4, 10))
P.append(text(rx + 44, ry + rh - 38, "三种结构的专家总参数 = 16 × FFN，激活参数 = 2 × FFN（论文图 2 注）", 15, weight=600))

# ---------------- bottom stat cards ----------------
cy = 716
stats = [("44 亿", "可选的专家组合", "C(64,8)=4,426,165,368；top-2 仅 120", ORANGE),
         ("1.808", "2B 模型的 Pile loss", "与 GShard×1.5 打平（表 2）", ORANGE),
         ("40.5%", "16B 对 DeepSeek 7B 的计算量", "74.4T vs 183.5T FLOPs，效果相当", BLUE),
         ("28.5%", "145B 对 DeepSeek 67B", "初步实验；半激活版 18.2%（表 6）", INK)]
cw = (W - 120 - 3 * 20) / 4
for i, (big, lab, sub, col) in enumerate(stats):
    x = 60 + i * (cw + 20)
    P.append(rect(x, cy, cw, 124, "#FFFFFF", LINE, 1.2, 12))
    P.append(text(x + 22, cy + 52, big, 30, weight=800, fill=col))
    P.append(text(x + 22, cy + 84, lab, 15, weight=600))
    P.append(text(x + 22, cy + 110, sub, 13, fill=MUTED))

P.append(text(60, H - 22, SOURCE, 13, fill=FAINT))
P.append(text(W - 60, H - 22, f"00 / {TOTAL_PAGES:02d}", 15, fill=MUTED, weight=600, anchor="end"))
render("00-cover", "".join(P))
