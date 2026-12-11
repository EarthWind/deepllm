"""01 · 方法总览：层结构（论文图 2）+ 预训练流程（§4.2）+ 后训练流程（§5.1）+ 继承 / 新增对照（§2.1）"""
from lib import *

P = []
P.append(header("方法总览：MoE 与 MTP 照旧，注意力、残差、优化器三处换新",
                "蓝 = V4 新引入的架构与优化（CSA/HCA、mHC、Muon）；橙 = 后训练；灰 = 从 DeepSeek-V3 继承的部件",
                1, "全流程 · §2 · §4.2 · §5.1"))

# ================= left: layer stack (Figure 2) =================
lx, ly, lw, lh = 60, 178, 560, 672
P.append(rect(lx, ly, lw, lh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 22, ly + 34, "① 层结构（按论文图 2 重画，自下而上）", 16.5, weight=700))

LX = lx + 120          # residual-stream lane (center)
RX = lx + 430          # layer lane (center)


def stream(cx, cy, n=4, col=BLUE):
    out = []
    for k in range(n - 1, -1, -1):
        out.append(rect(cx - 40 + k * 4, cy - 11 - k * 4, 80, 22, "#FFFFFF", col, 1.2, 5))
    return "".join(out)


def single(cx, cy):
    return rect(cx - 40, cy - 11, 80, 22, "#FFFFFF", INK, 1.2, 5)


# bottom: embedding
P.append(text(LX, ly + 660, "Input Tokens", 12.5, fill=MUTED, anchor="middle"))
P.append(arrow(LX, ly + 646, LX, ly + 634, INK, 1.4))
P.append(box(LX - 70, ly + 602, 140, 30, "Embedding", 14, PANEL2, FAINT, 1.2, 8, color=INK, weight=600))

# transformer block dashed frame
by0, by1 = ly + 120, ly + 590
P.append(rect(lx + 22, by0, lw - 44, by1 - by0, "none", BLUE, 1.3, 8, dash="5 4"))
P.append(text(lx + lw - 30, by0 - 8, "Transformer Block × L", 13.5, weight=700, anchor="end"))


def sub_block(y_base, layer_label, layer_fill, layer_stroke, layer_color):
    """y_base = y of the input stream (bottom); goes upward ~230 px."""
    out = []
    out.append(stream(LX, y_base))
    # pre-block mixing to the right
    out.append(arrow(LX + 46, y_base, RX - 132, y_base, INK, 1.4))
    out.append(box(RX - 130, y_base - 15, 120, 30, "Pre-Block Mixing", 12.5, BLUE_LL, BLUE, 1.2, 8, color=BLUE, weight=700))
    out.append(arrow(RX - 8, y_base, RX + 0, y_base, INK, 1.4))
    out.append(single(RX + 42, y_base))
    out.append(arrow(RX + 42, y_base - 12, RX + 42, y_base - 44, INK, 1.4))
    out.append(box(RX - 18, y_base - 82, 120, 36, layer_label, 14, layer_fill, layer_stroke, 1.5, 8, color=layer_color, weight=800))
    out.append(arrow(RX + 42, y_base - 84, RX + 42, y_base - 116, INK, 1.4))
    out.append(single(RX + 42, y_base - 128))
    out.append(arrow(RX, y_base - 128, RX - 8, y_base - 128, INK, 1.4))
    out.append(box(RX - 130, y_base - 143, 120, 30, "Post-Block Mixing", 12.5, BLUE_LL, BLUE, 1.2, 8, color=BLUE, weight=700))
    out.append(arrow(RX - 132, y_base - 128, LX + 20, y_base - 128, INK, 1.4))
    # residual mixing on the left lane
    out.append(arrow(LX, y_base - 18, LX, y_base - 44, INK, 1.4))
    out.append(box(LX - 62, y_base - 76, 124, 30, "Residual Mixing", 12.5, BLUE_LL, BLUE, 1.2, 8, color=BLUE, weight=700))
    out.append(arrow(LX, y_base - 78, LX, y_base - 113, INK, 1.4))
    out.append(plus_node(LX, y_base - 128, 12, INK))
    return "".join(out)


P.append(arrow(LX, ly + 600, LX, ly + 582, INK, 1.4))
P.append(sub_block(ly + 566, "CSA / HCA", BLUE_L, BLUE, BLUE))
P.append(arrow(LX, ly + 426, LX, ly + 404, INK, 1.4))
P.append(sub_block(ly + 390, "DeepSeekMoE", PANEL2, FAINT, INK))
P.append(arrow(LX, ly + 250, LX, ly + 226, INK, 1.4))
P.append(stream(LX, ly + 212))
P.append(text(LX + 56, ly + 216, "n_{hc} = 4 条残差流", 12.5, fill=BLUE, weight=700))
P.append(arrow(LX, ly + 196, LX, ly + 176, INK, 1.4))
# head + MTP (outside the block, above)
P.append(box(LX - 70, ly + 82, 140, 30, "Prediction Head", 13.5, PANEL2, FAINT, 1.2, 8, color=INK, weight=600))
P.append(path(f"M{LX},{ly + 174} L{LX},{ly + 114}", INK, 1.4, arrow=True))
P.append(box(LX - 70, ly + 44, 140, 30, "MTP（深度 1）", 13.5, PANEL2, FAINT, 1.2, 8, color=INK, weight=600))
P.append(arrow(LX, ly + 80, LX, ly + 76, INK, 1.4))
P.append(arrow(LX + 72, ly + 97, LX + 130, ly + 97, MUTED, 1.3, dash="4 3"))
P.append(text(LX + 136, ly + 102, "LM loss", 12.5, fill=MUTED))
P.append(arrow(LX + 72, ly + 59, LX + 130, ly + 59, MUTED, 1.3, dash="4 3"))
P.append(text(LX + 136, ly + 64, "MTP loss（权重 0.3 → 0.1）", 12.5, fill=MUTED))
# notes on the right of the head area
P.append(text(lx + 300, ly + 150, ["三个 Mixing 就是 mHC 的 A、B、C：", "Pre = A（n_{hc} 路 → 1 路）", "Residual = B（4×4 双随机矩阵）", "Post = C（1 路 → n_{hc} 路）"], 12.5, fill=BLUE, lh=1.5))

# ================= middle: pre-training =================
mx, my, mw, mh = 640, 178, 450, 456
P.append(rect(mx, my, mw, mh, BLUE_LL, BLUE, 1.4, 12))
P.append(text(mx + 22, my + 34, "② 预训练（§4.1–4.2）", 16.5, weight=700, fill=BLUE))
P.append(text(mx + 22, my + 62, "语料 > 32T token：数学、代码、网页、长文档等；", 13.5))
P.append(text(mx + 22, my + 84, "中期训练加入 agentic 数据；词表仍为 128K", 13.5))

# sequence length staircase
sx, sy = mx + 22, my + 104
P.append(text(sx, sy + 16, "序列长度逐步拉长", 14, weight=700))
steps = ["4K", "16K", "64K", "1M"]
sw_ = 96
for i, s_ in enumerate(steps):
    x = sx + i * (sw_ + 8)
    hh = 24 + i * 10
    P.append(rect(x, sy + 78 - hh, sw_, hh, BLUE_L if i < 3 else BLUE, BLUE, 1.2, 5))
    P.append(ctext(x + sw_ / 2, sy + 78 - hh / 2, s_, 14, weight=800, fill=BLUE if i < 3 else "#FFFFFF"))
# attention schedule bar
ay = sy + 96
P.append(text(sx, ay + 14, "注意力：先 dense，64K 时转稀疏", 14, weight=700))
P.append(rect(sx, ay + 26, 150, 30, "#FFFFFF", FAINT, 1.2, 6))
P.append(ctext(sx + 75, ay + 41, "dense 注意力预热", 12.5, fill=INK))
P.append(rect(sx + 154, ay + 26, 96, 30, ORANGE_LL, ORANGE, 1.2, 6))
P.append(ctext(sx + 202, ay + 41, "预热 indexer", 12.5, fill=ORANGE, weight=700))
P.append(rect(sx + 254, ay + 26, 152, 30, BLUE, BLUE, 1.2, 6))
P.append(ctext(sx + 330, ay + 41, "稀疏注意力到结束", 12.5, fill="#FFFFFF", weight=700))
P.append(text(sx, ay + 76, "Flash 前 1T token 用 dense；Pro 的 dense 阶段更长", 12.5, fill=MUTED))

# hyper-parameter mini table
ty = ay + 90
P.append(text(sx, ty + 14, "关键超参", 14, weight=700))
hdr = [("", 0), ("Flash", 200), ("Pro", 320)]
for h_, dx in hdr:
    P.append(text(sx + dx, ty + 36, h_, 13, weight=800, fill=BLUE))
rows = [("训练 token", "32T", "33T"), ("最大 batch（token）", "75.5M", "94.4M"),
        ("峰值 / 末尾 lr", "2.7e-4 / 2.7e-5", "2.0e-4 / 2.0e-5")]
for i, (k, a, b) in enumerate(rows):
    y = ty + 56 + i * 22
    P.append(text(sx, y, k, 12.5))
    P.append(text(sx + 200, y, a, 12.5, weight=600))
    P.append(text(sx + 320, y, b, 12.5, weight=600))
P.append(text(sx, ty + 128, "两者共用：Muon（动量 0.95、wd 0.1、更新 RMS 0.18）；", 12.5, fill=MUTED))
P.append(text(sx, ty + 148, "均衡损失权重 0.0001；偏置更新速度 0.001", 12.5, fill=MUTED))

# ================= right: post-training =================
rx, ry, rw, rh = 1110, 178, 430, 456
P.append(rect(rx, ry, rw, rh, ORANGE_LL, ORANGE, 1.4, 12))
P.append(text(rx + 22, ry + 34, "③ 后训练（§5.1）", 16.5, weight=700, fill=ORANGE))
P.append(text(rx + 22, ry + 60, "流程大体沿用 V3.2，但混合 RL 阶段整个换成 OPD", 13, fill=INK))
doms = ["数学", "代码", "Agent", "指令遵循", "…"]
dw = (rw - 44 - 4 * 8) / 5
for i, d in enumerate(doms):
    x = rx + 22 + i * (dw + 8)
    P.append(rect(x, ry + 80, dw, 84, "#FFFFFF", ORANGE, 1.2, 8))
    P.append(ctext(x + dw / 2, ry + 100, d, 13.5, weight=800, fill=ORANGE))
    if d != "…":
        P.append(ctext(x + dw / 2, ry + 126, "SFT", 12, fill=INK))
        P.append(ctext(x + dw / 2, ry + 146, "+ GRPO", 12, fill=INK))
P.append(text(rx + 22, ry + 186, "专家阶段：每个领域单独训；难验证任务用生成式奖励模型", 12.5))
P.append(text(rx + 22, ry + 206, "（GRM，由 actor 自己担任）；不同推理强度各训一套", 12.5))
P.append(arrow(rx + rw / 2, ry + 220, rx + rw / 2, ry + 250, ORANGE, 2))
P.append(rect(rx + 22, ry + 254, rw - 44, 74, "#FFFFFF", ORANGE, 1.6, 10))
P.append(ctext(rx + rw / 2, ry + 278, "多教师 On-Policy Distillation", 15.5, weight=800, fill=ORANGE))
P.append(ctext(rx + rw / 2, ry + 306, "学生自己采样 · 反向 KL · 全词表 logit · 十多个教师", 12.5))
P.append(arrow(rx + rw / 2, ry + 330, rx + rw / 2, ry + 356, ORANGE, 2))
P.append(rect(rx + 22, ry + 360, rw - 44, 70, ORANGE, ORANGE, 1, 10))
P.append(ctext(rx + rw / 2, ry + 382, "统一模型：DeepSeek-V4-Pro / Flash", 15, weight=800, fill="#FFFFFF"))
P.append(ctext(rx + rw / 2, ry + 410, "三种推理模式：Non-think · Think High · Think Max", 12.5, fill="#FFFFFF"))

# ================= bottom strip: inherited vs new =================
sy2 = 648
cw3 = (W - 640 - 60 - 20) / 2
cards = [("继承自 DeepSeek-V3（小改）", MUTED, PANEL, FAINT,
          ["**DeepSeekMoE**：亲和度激活 Sigmoid → Sqrt(Softplus)；",
           "去掉路由节点数限制；前 3 层用 Hash 路由（按 token id）；",
           "仍是无辅助损失均衡 + 轻微序列级均衡损失",
           "**MTP**：深度 1，与 V3 完全相同"]),
         ("V4 新引入", BLUE, BLUE_LL, BLUE,
          ["**混合注意力 CSA / HCA**（CSA 复用 V3.2 的 DSA 思路）",
           "**mHC**（Xie et al., 2026）替换普通残差连接",
           "**Muon** 优化器（Jordan 2024；Liu 2025）",
           "训练稳定：Anticipatory Routing + SwiGLU Clamping"])]
for i, (t, col, fl, st, items) in enumerate(cards):
    x = 640 + i * (cw3 + 20)
    P.append(rect(x, sy2, cw3, 202, fl, st, 1.4, 10))
    P.append(text(x + 18, sy2 + 32, t, 16, weight=800, fill=col if col != MUTED else INK))
    for j, it in enumerate(items):
        P.append(text(x + 18, sy2 + 68 + j * 34, it, 13.5))

P.append(footer(1))
render("01-method-overview", "".join(P))
