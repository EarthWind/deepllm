"""00 · 封面：一句话贡献 + 核心视觉（各代 DeepSeek 模型每 token 全局 KV cache 字节数，图 1(b)）+ 4 个关键数字"""
from lib import *

P = []
# ---------------- left: title block ----------------
P.append(text(60, 92, "论文方法图解 · 共 8 张", 17, fill=MUTED, weight=700))
P.append(text(60, 152, "DeepSeek-V4.1-Flash", 46, weight=800))
P.append(text(60, 208, "把 KV cache 压到极限：每 token 全局 KV 只剩 890 字节", 24, weight=600))
P.append(text(60, 242, "DeepSeek-AI · arXiv 2026-09-17（v1）· Pushing the Limits of KV Cache Compression", 12.5, fill=MUTED))

P.append(rect(60, 272, 660, 214, PANEL, LINE, 1.4, 12))
P.append(text(84, 306, "一句话", 15, weight=700))
P.append(text(84, 342, ["多模态 MoE，从三个层面一起压 KV：**架构**上用因果编码器–解码器（CED）",
                        "让解码器的全局 KV 直接取自编码器输出，再用 **CSA2** 跨层共享 KV",
                        "与 Top-K；**精度**上把主 KV cache 降到 FP4；**部署**上用 SWA Bounded",
                        "Replay 不再持久化滑窗 KV。全局 KV 约为 V4-Flash 的 1/4，持久化",
                        "KV 约 1/8；论文报告整体能力仍明显强于 V4-Flash。"], 16, lh=1.62))

P.append(text(60, 518, "目录", 15, weight=700, fill=MUTED))
toc = ["01 方法总览：40 层的编码器–解码器", "02 CSA2：Full / Reindex / Reuse",
       "03 分层稀疏 indexer：候选池", "04 KV 账本：890 字节怎么来",
       "05 CED 与 SWA Bounded Replay", "06 Single-Pass mHC、Engram、DSpark、优化器",
       "07 训练、结果与局限"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 340, 548 + row * 28, t, 14.5))

# ---------------- right: core visual ----------------
rx, ry, rw, rh = 770, 60, 770, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "每 token 的全局 KV cache（字节）：四代 DeepSeek 模型（图 1(b)）", 17, weight=700))
P.append(text(rx + 24, ry + 64, "条形长度按对数刻度画；数值与倍数是论文原图标注", 13.5, fill=MUTED))

rows = [("DeepSeek-V1", "2023-11", 389120, GRAY, None),
        ("DeepSeek-V3.2", "2025-12", 48068, GRAY, "8.1× smaller"),
        ("DeepSeek-V4-Flash", "2026-04", 3514, GRAY, "13.7× smaller"),
        ("DeepSeek-V4.1-Flash", "2026-09", 890, BLUE, "3.9× smaller")]
bx = rx + 210
bmax = rw - 210 - 150
lo, hi = math.log10(100), math.log10(389120)
for i, (name, date, v, col, ratio) in enumerate(rows):
    y = ry + 100 + i * 105
    P.append(text(rx + 24, y + 22, name, 16, weight=800, fill=col if col == BLUE else INK))
    P.append(text(rx + 24, y + 46, date, 13, fill=MUTED))
    w = bmax * (math.log10(v) - lo) / (hi - lo)
    P.append(rect(bx, y, w, 40, BLUE_L if col == BLUE else PANEL2, col, 1.6, 6))
    P.append(text(bx + w + 12, y + 27, f"{v:,}", 20, weight=800, fill=col if col == BLUE else INK))
    if ratio:
        P.append(path(f"M{bx + 40},{y - 63} C{bx + 10},{y - 50} {bx + 10},{y - 20} {bx + 30},{y + 2}",
                      BLUE if col == BLUE else MUTED, 1.6, arrow=True))
        P.append(text(bx + 50, y - 28, ratio, 13.5, weight=700, fill=BLUE if col == BLUE else MUTED))
# log ticks
ty = ry + 100 + 3 * 105 + 60
for t in (100, 1000, 10000, 100000):
    xx = bx + bmax * (math.log10(t) - lo) / (hi - lo)
    P.append(line(xx, ty, xx, ty + 8, MUTED, 1))
    P.append(text(xx, ty + 24, f"{t:,}", 11.5, fill=MUTED, anchor="middle"))
P.append(rect(rx + 24, ry + 560, rw - 48, 44, BLUE_LL, "none", 0, 8))
P.append(text(rx + 40, ry + 588, "相对 V4-Flash 约 4 倍、相对 V1 约 437 倍的缩减（论文）；V4.1-Flash 的 890 由 FP4 主 KV + 跨层共享得到（见第 4 页）", 12.5, fill=BLUE, weight=600))

# ---------------- bottom stat cards ----------------
cy = 716
stats = [("552B + 196B", "骨干参数 + Engram 参数", "40 层 · 384 路由专家 · 45T token", INK),
         ("8B / 16B", "激活参数：prefill / decode", "CED：prompt 只需算前 20 层编码器", BLUE),
         ("890 B", "每 token 全局 KV（常驻 HBM）", "约为 V4-Flash（3,514）的 1/4", BLUE),
         ("≈ 1/8", "持久化 KV（SSD / 主存）", "相对 V4-Flash；SWA KV 不再落盘", BLUE)]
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
