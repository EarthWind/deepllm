"""01 · 方法总览：按图 3 重画 40 层因果编码器–解码器（CED），层模式条带（按 config.json），继承与新增"""
from lib import *

P = []
P.append(header("方法总览：前 20 层是因果编码器，后 20 层解码器的全局 KV 全部取自编码器输出",
                "按论文图 3 与 §4.2.1 重画；CSA2(r, mode) 表示压缩率 r 与模式。蓝 = V4.1 新增或改动；灰 = 沿用 DeepSeek-V4",
                1, "架构 · §2.1 · §2.2 · §4.2.1 · 图 3"))

SWA_F = "#FDE7E1"
SWA_S = "#E26D5A"
FULL_F, REIDX_F, REUSE_F = "#DCFCE7", "#DBEAFE", "#FEF9C3"
FULL_S, REIDX_S, REUSE_S = "#16A34A", BLUE, "#CA8A04"


def layer_box(x, y, w, label, fill, stroke, h=30):
    return rect(x, y, w, h, fill, stroke, 1.4, 6) + ctext(x + w / 2, y + h / 2, label, 13.5, weight=700, fill=INK)


def moe(x, y, w, h=26):
    return rect(x, y, w, h, "#FFFFFF", LINE, 1.2, 6) + ctext(x + w / 2, y + h / 2, "MoE", 12.5, fill=MUTED, weight=600)


# ---------------- encoder column ----------------
ex, ew = 70, 400
P.append(rect(ex, 176, ew, 560, PANEL, LINE, 1.2, 12))
P.append(text(ex + 18, 204, "因果编码器（层 0–19）", 16, weight=800))
P.append(text(ex + 196, 204, "压缩率 m = 2", 13, fill=MUTED))
bx, bw = ex + 40, 200
# group of 3 (top)
gy = 230
P.append(rect(bx - 14, gy, bw + 140, 228, "#FFFFFF", LINE, 1.1, 10, dash="5 4"))
P.append(text(bx + bw + 70, gy + 120, "×3", 22, weight=800, fill=INK, anchor="middle"))
P.append(rect(bx - 4, gy + 10, bw + 8, 104, "none", FAINT, 1, 8, dash="3 3"))
P.append(moe(bx, gy + 18, bw))
P.append(layer_box(bx, gy + 50, bw, "CSA2(2, Reuse)", REUSE_F, REUSE_S))
P.append(text(bx + bw + 16, gy + 70, "×5", 16, weight=800))
P.append(moe(bx, gy + 124, bw))
P.append(layer_box(bx, gy + 158, bw, "CSA2(2, Full)", FULL_F, FULL_S))
P.append(text(bx, gy + 210, "每组第 1 层算 KV 和 Top-K，后 5 层全部复用", 12, fill=MUTED))
# SWA x2
sy = 478
P.append(rect(bx - 14, sy, bw + 140, 92, "#FFFFFF", LINE, 1.1, 10, dash="5 4"))
P.append(moe(bx, sy + 10, bw))
P.append(layer_box(bx, sy + 44, bw, "SWA（只有滑窗）", SWA_F, SWA_S))
P.append(text(bx + bw + 70, sy + 54, "×2", 22, weight=800, anchor="middle"))
# inputs
iy = 594
P.append(box(ex + 18, iy, ew - 36, 30, "Embedding（文本 + 图像）", 13, fill="#FFFFFF", stroke=LINE, weight=600))
P.append(arrow(bx + bw / 2, iy, bx + bw / 2, sy + 92))
P.append(box(ex + 18, iy + 52, 118, 52, "Engram", 13.5, fill=BLUE_LL, stroke=BLUE, color=BLUE, sub="层 1 与 14", sub_size=11.5))
P.append(box(ex + 146, iy + 52, 112, 52, "文本嵌入", 13.5, fill="#FFFFFF", stroke=LINE))
P.append(box(ex + 268, iy + 52, 180, 52, "DeepSeek-ViT", 13.5, fill=BLUE_LL, stroke=BLUE, color=BLUE,
             sub="3×3 pixel-unshuffle + MLP", sub_size=11.5))
P.append(arrow(ex + 202, iy + 52, ex + 202, iy + 30))
P.append(arrow(ex + 340, iy + 52, ex + 340, iy + 30))
P.append(text(ex + 18, iy + 128, "Engram 注入层 1 与层 14（零起编号）", 11.5, fill=BLUE))
# encoder output

# ---------------- decoder column ----------------
dx, dw = 520, 470
P.append(rect(dx, 176, dw, 560, PANEL, LINE, 1.2, 12))
P.append(text(dx + 18, 204, "解码器（层 20–39）", 16, weight=800))
P.append(text(dx + dw - 18, 204, "压缩率 m = 1（不压缩）", 13, fill=MUTED, anchor="end"))
cx_, cw_ = dx + 40, 210
gy = 230
P.append(rect(cx_ - 14, gy, cw_ + 140, 210, "#FFFFFF", LINE, 1.1, 10, dash="5 4"))
P.append(text(cx_ + cw_ + 70, gy + 110, "×4", 22, weight=800, anchor="middle"))
P.append(rect(cx_ - 4, gy + 10, cw_ + 8, 104, "none", FAINT, 1, 8, dash="3 3"))
P.append(moe(cx_, gy + 18, cw_))
P.append(layer_box(cx_, gy + 50, cw_, "CSA2(1, Reuse)", REUSE_F, REUSE_S))
P.append(text(cx_ + cw_ + 16, gy + 70, "×3", 16, weight=800))
P.append(moe(cx_, gy + 124, cw_))
P.append(layer_box(cx_, gy + 158, cw_, "CSA2(1, Reindex)", REIDX_F, REIDX_S))
gy2 = 458
P.append(rect(cx_ - 14, gy2, cw_ + 140, 100, "#FFFFFF", LINE, 1.1, 10, dash="5 4"))
P.append(moe(cx_, gy2 + 10, cw_))
P.append(layer_box(cx_, gy2 + 44, cw_, "CSA2(1, Reuse)", REUSE_F, REUSE_S))
P.append(text(cx_ + cw_ + 70, gy2 + 58, "×3", 22, weight=800, anchor="middle"))
fy = 576
P.append(moe(cx_, fy, cw_))
P.append(layer_box(cx_, fy + 34, cw_, "CSA2(1, Full)  · 层 20", FULL_F, FULL_S))
# candidate pool
P.append(box(dx + dw - 160, fy + 26, 140, 48, "候选池", 14, fill=BLUE_LL, stroke=BLUE, color=BLUE,
             sub="2048 块 × 8 位置", sub_size=11.5))
P.append(arrow(cx_ + cw_, fy + 49, dx + dw - 160, fy + 49, BLUE, 1.6))
P.append(poly_arrow([(dx + dw - 90, fy + 26), (dx + dw - 90, gy + 175), (cx_ + cw_ + 4, gy + 175)], BLUE, 1.6))
P.append(text(dx + dw - 84, gy + 300, ["分层稀疏", "indexer"], 12, fill=BLUE, weight=700))
# CED arrow from encoder output
P.append(poly_arrow([(ex + ew - 60, 176), (ex + ew - 60, 166), (495, 166), (495, fy + 49), (cx_ - 2, fy + 49)], BLUE, 2.2))
P.append(text(503, 300, "编码器输出 H_{L/2} → 解码器全局 KV", 12.5, fill=BLUE, weight=700, rotate=90))
P.append(tag(dx + 14, fy + 92, "CED：C = H_{L/2} W^{KV}，Z = H_{L/2} W^{Z}（式 1）", BLUE, "#FFFFFF", 12, 9, 24))
# top: head + DSpark
P.append(text(dx + 18, 726, "顶部：预测头 + DSpark 草稿器（3 个块，滑窗 128，一次 5 个草稿位置）", 12, fill=MUTED))

# ---------------- layer strip (config.json) ----------------
ly = 760
P.append(text(70, ly, "40 层逐层模式（按官方 config.json 的 kv_source_layers / index_source_layers 推出）", 13.5, weight=700))
modes = ["S", "S"] + (["F"] + ["U"] * 5) * 3 + ["F", "U", "U", "U"] + (["R", "U", "U", "U"]) * 4
colors = {"S": (SWA_F, SWA_S), "F": (FULL_F, FULL_S), "R": (REIDX_F, REIDX_S), "U": (REUSE_F, REUSE_S)}
cw = 22.5
for i, m in enumerate(modes):
    f, s_ = colors[m]
    x = 70 + i * cw
    P.append(rect(x, ly + 12, cw - 3, 26, f, s_, 1.1, 3))
    P.append(ctext(x + (cw - 3) / 2, ly + 25, {"S": "S", "F": "F", "R": "R", "U": "·"}[m], 11, weight=700))
P.append(line(70 + 20 * cw - 1.5, ly + 6, 70 + 20 * cw - 1.5, ly + 44, INK, 1.6, dash="3 2"))
P.append(text(70, ly + 60, "S = 只有滑窗  F = Full  R = Reindex  · = Reuse；共 4 个 Full、4 个 Reindex、30 个 Reuse（自己数）", 12, fill=MUTED))

# ---------------- right panel ----------------
rx, rw = 1020, 520
P.append(rect(rx, 176, rw, 300, BLUE_LL, BLUE, 1.4, 12))
P.append(text(rx + 22, 208, "V4.1 新增或改动", 16, weight=800, fill=BLUE))
new = [("CED", "解码器全局 KV 由编码器输出投影；激活 8B / 16B"),
       ("CSA2", "纯 CSA2，去掉 HCA；KV、indexer K、Top-K 跨层复用"),
       ("分层稀疏 indexer", "解码器后续 indexer 只在候选池里打分"),
       ("FP4 主 KV cache", "E2M1 + 每 16 通道一个 E4M3 缩放"),
       ("Single-Pass mHC", "输入混合改用上一块的系数，一次读写残差"),
       ("Engram + DSpark", "条件记忆 196B；DSpark 取代 MTP 做投机解码"),
       ("原生多模态", "自研 DeepSeek-ViT；图像与文本各自一套路由偏置")]
for j, (k, v) in enumerate(new):
    y = 240 + j * 33
    P.append(text(rx + 22, y, k, 13.5, weight=800, fill=BLUE))
    P.append(text(rx + 168, y, v, 12.5))

P.append(rect(rx, 492, rw, 150, PANEL, LINE, 1.2, 12))
P.append(text(rx + 22, 524, "沿用 DeepSeek-V4", 16, weight=800, fill=MUTED))
old = ["每层都带 128 token 滑窗分支；lightning indexer + Top-512",
       "单 KV 头、头维 512、分组输出投影（8 组 × 1024）",
       "DeepSeekMoE：1 共享 + 384 路由，激活 6，SwiGLU 钳位 10",
       "mHC 扩展系数 4、Sinkhorn 20 次；Muon；后训练 SFT → RL → OPD"]
for j, s_ in enumerate(old):
    P.append(text(rx + 22, 554 + j * 24, s_, 12.5, fill=INK))

P.append(rect(rx, 658, rw, 150, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 22, 690, "规模（§4.2.1）", 16, weight=800))
cfg = [("40 层 · d = 5120", "编码器 20 层 + 解码器 20 层"),
       ("552B 骨干 + 196B Engram", "激活：prefill 8B / decode 16B"),
       ("64 个 query 头 × 512 维", "indexer 32 头 × 128 维，Top-K = 512"),
       ("1M 上下文 · 45T token", "多模态语料，文本 : 多模态 = 7 : 1")]
for j, (k, v) in enumerate(cfg):
    y = 722 + j * 22
    P.append(text(rx + 22, y, k, 12.5, weight=700))
    P.append(text(rx + 250, y, v, 12.5, fill=MUTED))

P.append(footer(1))
render("01-method-overview", "".join(P))
