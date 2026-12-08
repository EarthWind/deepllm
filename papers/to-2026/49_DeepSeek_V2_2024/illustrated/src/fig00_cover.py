"""00 · 封面：一句话贡献 + “注意力侧 MLA / FFN 侧 DeepSeekMoE”两条改造作为视觉锚点"""
from lib import *

P = []
# ---------------- left: title block ----------------
P.append(text(60, 92, "论文方法图解 · 共 8 张", 17, fill=MUTED, weight=700))
P.append(text(60, 152, "DeepSeek-V2", 46, weight=800))
P.append(text(60, 210, "改两处：注意力压缓存，FFN 变稀疏", 27, weight=600))
P.append(text(60, 244, "DeepSeek-AI · arXiv 2024-05-07（引用 v5，2024-06-19）· A Strong, Economical, and Efficient MoE LM", 13.5, fill=MUTED))

P.append(rect(60, 272, 660, 196, PANEL, LINE, 1.4, 12))
P.append(text(84, 306, "一句话", 15, weight=700))
P.append(text(84, 342, ["Transformer 骨架不变，只换掉两个模块：注意力换成 **MLA**，",
                        "K、V 先压进一个 512 维 latent 再缓存，推理时缓存大幅变小；",
                        "FFN 换成 **DeepSeekMoE**，160 个细粒度专家里每 token 只用 6 个，",
                        "外加 2 个共享专家。236B 总参数、21B 激活，8.1T token 训练，",
                        "128K 上下文，开源 MoE 中最强（论文发布时）。"], 16.5, lh=1.6))

P.append(text(60, 500, "目录", 15, weight=700, fill=MUTED))
toc = ["01 方法总览：一个 Block 改两处", "02 MLA：K/V 联合压缩与矩阵吸收",
       "03 解耦 RoPE：位置信息单独走", "04 KV 缓存账本：576 个元素",
       "05 DeepSeekMoE：细粒度 + 共享专家", "06 设备受限路由与三级均衡",
       "07 训练流程、效率与结果"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 340, 528 + row * 26, t, 14.5))

# ---------------- right: block anatomy ----------------
rx, ry, rw, rh = 770, 60, 770, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "一个 Transformer Block（× 60 层）里改了哪两处", 18, weight=700))
P.append(text(rx + 24, ry + 64, "蓝 = MLA（注意力侧，管推理缓存）；橙 = DeepSeekMoE（FFN 侧，管训练算力）；灰 = 沿用", 13.5, fill=MUTED))

# vertical block stack (left part of panel)
bx, bw = rx + 40, 250
ys = [ry + 540, ry + 470, ry + 330, ry + 260, ry + 120]
P.append(box(bx, ry + 548, bw, 44, "输入 h_{t}（5120 维）", 15, fill=PANEL2, stroke=LINE, color=INK, weight=600))
P.append(box(bx, ry + 476, bw, 40, "RMSNorm", 15, fill=PANEL2, stroke=LINE, color=MUTED, weight=600))
P.append(box(bx, ry + 380, bw, 70, "MLA", 22, fill=BLUE_LL, stroke=BLUE, color=BLUE, weight=800, sw=2,
             sub="128 头 · KV latent 512", sub_color=BLUE))
P.append(box(bx, ry + 314, bw, 40, "RMSNorm", 15, fill=PANEL2, stroke=LINE, color=MUTED, weight=600))
P.append(box(bx, ry + 218, bw, 70, "DeepSeekMoE", 22, fill=ORANGE_LL, stroke=ORANGE, color=ORANGE, weight=800, sw=2,
             sub="2 共享 + 160 路由选 6", sub_color=ORANGE))
P.append(box(bx, ry + 120, bw, 44, "输出 h'_{t}", 15, fill=PANEL2, stroke=LINE, color=INK, weight=600))
cx = bx + bw / 2
for y1, y2 in [(ry + 548, ry + 516), (ry + 476, ry + 450), (ry + 380, ry + 354), (ry + 314, ry + 288), (ry + 218, ry + 164)]:
    P.append(arrow(cx, y1, cx, y2 + 2, INK, 1.6))
P.append(text(bx + bw + 14, ry + 104, "× 60", 18, weight=800, fill=MUTED))
P.append(text(bx, ry + 104, "第 1 层 FFN 仍是 dense", 12.5, fill=MUTED))

# right side: what each change buys
ax = rx + 330
P.append(path(f"M{bx + bw + 6},{ry + 415} L{ax - 6},{ry + 415}", BLUE, 1.6, arrow=True, dash="5 4"))
P.append(rect(ax, ry + 340, 390, 132, BLUE_LL, BLUE, 1.6, 10))
P.append(text(ax + 20, ry + 372, "MLA：缓存 latent，不缓存 K/V", 17, weight=700, fill=BLUE))
P.append(text(ax + 20, ry + 402, ["每层每 token 只存 512 + 64 = **576** 个数", "同形状 MHA 要存 2×128×128 = 32,768",
                                  "能力反而略强于 MHA（附录 D.2）"], 14.5, lh=1.55))
P.append(path(f"M{bx + bw + 6},{ry + 253} L{ax - 6},{ry + 253}", ORANGE, 1.6, arrow=True, dash="5 4"))
P.append(rect(ax, ry + 170, 390, 132, ORANGE_LL, ORANGE, 1.6, 10))
P.append(text(ax + 20, ry + 202, "DeepSeekMoE：参数多，计算少", 17, weight=700, fill=ORANGE))
P.append(text(ax + 20, ry + 232, ["每 token 只经过 8 个小专家（2 共享 + 6 路由）", "专家放 8 张卡，每 token 最多发往 3 张",
                                  "三个辅助 loss 管负载与通信均衡"], 14.5, lh=1.55))
P.append(rect(ax, ry + 518, 390, 74, PANEL, LINE, 1.2, 10))
P.append(text(ax + 20, ry + 548, "其余沿用 DeepSeek 67B：", 14.5, weight=700))
P.append(text(ax + 20, ry + 574, "Pre-Norm RMSNorm、SwiGLU、RoPE、100K BBPE 词表", 13.5, fill=MUTED))

# ---------------- bottom stat cards ----------------
cy = 716
stats = [("236B / 21B", "总参数 / 每 token 激活", "DeepSeek 67B 为 67B / 67B（dense）", INK),
         ("−93.3%", "部署 KV 缓存（对比 67B）", "380 KB → 25.3 KB / token（自己算，见第 4 页）", BLUE),
         ("−42.5%", "训练成本（GPU 时 / 万亿 token）", "300.6K → 172.8K H800 GPU 时", ORANGE),
         ("5.76×", "最大生成吞吐（对比 67B）", "8×H800 单节点 > 50K token/s", INK)]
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
