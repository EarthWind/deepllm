"""03 · DSA 怎么训（§2.1.1，式 3–4）、省了多少（§2.3，图 3）、能力有没有掉（§2.2）"""
from lib import *

P = []
P.append(header("DSA 怎么训、省了多少：KL 对齐 indexer，128K 处每百万 token 成本降到几分之一",
                "蓝 = DeepSeek-V3.2（DSA）；灰 = DeepSeek-V3.1-Terminus（dense MLA）。右侧曲线按论文图 3 读数重画，标“≈”的都是图中读数",
                3, "核心机制 A · §2.1.1 · §2.2 · §2.3"))

# ================= left: training =================
lx, ly, lw, lh = 60, 178, 520, 660
P.append(rect(lx, ly, lw, lh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 22, ly + 34, "① 怎么训：indexer 用 KL 去对齐主注意力", 17, weight=700))

P.append(rect(lx + 22, ly + 52, lw - 44, 74, PANEL, LINE, 1.2, 10))
P.append(text(lx + 38, ly + 80, "目标分布 p_{t,:}（第 t 个 query）", 14.5, weight=700))
P.append(text(lx + 38, ly + 108, "主注意力分数对所有头求和 → 沿序列维 L1 归一化", 13.5))

# stage 1
s1 = ly + 142
P.append(rect(lx + 22, s1, lw - 44, 146, BLUE_LL, BLUE, 1.5, 10))
P.append(step_badge(lx + 46, s1 + 26, 1, BLUE, 13))
P.append(text(lx + 68, s1 + 32, "Dense warm-up：只训 indexer", 15.5, weight=800, fill=BLUE))
P.append(text(lx + 38, s1 + 68, "L^{I} = Σ_{t} D_{KL}( p_{t,:} ‖ Softmax(I_{t,:}) )", 16.5, family=MATH, weight=700))
P.append(text(lx + 38, s1 + 92, "式 (3)：在全部前文上对齐；注意力仍是 dense", 12.5, fill=MUTED))
P.append(text(lx + 38, s1 + 124, "lr 10^{−3} · 1000 步 × 16 × 128K = **2.1B** token", 13.5))

# stage 2
s2 = s1 + 160
P.append(rect(lx + 22, s2, lw - 44, 172, BLUE_LL, BLUE, 1.5, 10))
P.append(step_badge(lx + 46, s2 + 26, 2, BLUE, 13))
P.append(text(lx + 68, s2 + 32, "Sparse training：全参数 + top-k", 15.5, weight=800, fill=BLUE))
P.append(text(lx + 38, s2 + 68, "L^{I} = Σ_{t} D_{KL}( p_{t,Sₜ} ‖ Softmax(I_{t,Sₜ}) )", 16.5, family=MATH, weight=700))
P.append(text(lx + 38, s2 + 92, "式 (4)：只在选中集合 S_{t} = { s | I_{t,s} ∈ Top-k(I_{t,:}) } 上对齐", 12.5, fill=MUTED))
P.append(text(lx + 38, s2 + 124, "lr 7.3×10^{−6} · k = 2048", 13.5))
P.append(text(lx + 38, s2 + 150, "15000 步 × 480 × 128K = **943.7B** token", 13.5))

# gradient isolation
g = s2 + 188
P.append(text(lx + 22, g + 18, "梯度隔离：indexer 的输入被 detach", 14.5, weight=700))
bw = (lw - 44 - 16) / 2
P.append(rect(lx + 22, g + 32, bw, 74, PANEL, INK, 1.4, 10))
P.append(ctext(lx + 22 + bw / 2, g + 56, "主模型", 15, weight=800))
P.append(ctext(lx + 22 + bw / 2, g + 84, "只受 LM loss 训练", 13))
P.append(rect(lx + 38 + bw, g + 32, bw, 74, BLUE_LL, BLUE, 1.4, 10))
P.append(ctext(lx + 38 + bw + bw / 2, g + 56, "lightning indexer", 15, weight=800, fill=BLUE))
P.append(ctext(lx + 38 + bw + bw / 2, g + 84, "只受 L^{I} 训练", 13, fill=BLUE))

P.append(text(lx + 22, g + 136, ["warm-up 只占很少 token：2.1B / 943.7B ≈ 0.2%（自己算）；", "相当于先给 indexer 一个靠谱的起点，再整体适配稀疏模式。"], 12.5, fill=MUTED, lh=1.55))

# ================= right top: cost curves =================
def chart(x, y, w, h, title, ymax, ticks, fmt, gray, blue, lab_g, lab_b, ratio):
    out = [rect(x, y, w, h, "#FFFFFF", LINE, 1.2, 12),
           text(x + 20, y + 32, title, 16, weight=700)]
    px, py, pw, ph = x + 66, y + 58, w - 160, h - 116
    for t in ticks:
        yy = py + ph - ph * t / ymax
        out.append(line(px, yy, px + pw, yy, "#EEF2F7", 1))
        out.append(text(px - 8, yy + 4, fmt(t), 11.5, fill=MUTED, anchor="end"))
    for k in (0, 32, 64, 96, 128):
        xx = px + pw * k / 128
        out.append(text(xx, py + ph + 18, f"{k}K", 11.5, fill=MUTED, anchor="middle"))
    out.append(line(px, py + ph, px + pw, py + ph, MUTED, 1.2))
    out.append(line(px, py, px, py + ph, MUTED, 1.2))
    out.append(text(px + pw / 2, py + ph + 38, "token 位置", 12, fill=MUTED, anchor="middle"))

    def pts(series):
        return " ".join(f"L{px + pw * k / 128:.1f},{py + ph - ph * v / ymax:.1f}" for k, v in series)[1:]
    out.append(path("M" + pts(gray), "#94A3B8", 2.6))
    out.append(path("M" + pts(blue), BLUE, 2.8))
    ex = px + pw
    gy = py + ph - ph * gray[-1][1] / ymax
    by_ = py + ph - ph * blue[-1][1] / ymax
    out.append(circle(ex, gy, 4.5, "#94A3B8", "#94A3B8"))
    out.append(circle(ex, by_, 4.5, BLUE, BLUE))
    out.append(text(ex + 10, gy + 5, lab_g, 14, weight=800, fill=MUTED))
    out.append(text(ex + 10, by_ + 5, lab_b, 14, weight=800, fill=BLUE))
    # ratio bracket
    out.append(line(ex + 62, gy + 12, ex + 62, by_ - 12, INK, 1.2, dash="3 3"))
    out.append(rect(ex - 6, (gy + by_) / 2 - 14, 62, 26, "#FFFFFF", INK, 1.2, 13))
    out.append(ctext(ex + 25, (gy + by_) / 2 - 1, ratio, 13.5, weight=800, fill=INK))
    return "".join(out)

cx_, cy_, cw_, ch_ = 600, 178, 460, 380
P.append(chart(cx_, cy_, cw_, ch_, "(a) Prefill：每百万 token 成本（$）", 0.7,
               [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], lambda t: f"{t:.1f}",
               [(0, 0.055), (128, 0.665)], [(0, 0.06), (8, 0.10), (128, 0.187)], "≈0.66", "≈0.19", "≈3.5×"))
P.append(chart(cx_ + cw_ + 20, cy_, cw_, ch_, "(b) Decode：每百万 token 成本（$）", 2.4,
               [0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4], lambda t: f"{t:.1f}",
               [(0, 0.07), (128, 2.16)], [(0, 0.10), (2, 0.15), (128, 0.25)], "≈2.16", "≈0.25", "≈8.6×"))
# legend
lg = cy_ + ch_ + 22
P.append(line(cx_, lg, cx_ + 30, lg, "#94A3B8", 2.6))
P.append(text(cx_ + 38, lg + 5, "DeepSeek-V3.1-Terminus", 13.5, fill=MUTED))
P.append(line(cx_ + 230, lg, cx_ + 260, lg, BLUE, 2.8))
P.append(text(cx_ + 268, lg + 5, "DeepSeek-V3.2", 13.5, fill=BLUE, weight=700))
P.append(text(cx_ + 400, lg + 5, "H800 实际服务测算，按 2 美元 / GPU·小时；数值与倍数均为图中读数（自己算）", 12.5, fill=MUTED))

# ================= right bottom: complexity + parity =================
by = 600
bw2 = (W - 60 - cx_ - 20) / 2
P.append(rect(cx_, by, bw2, 238, BLUE_LL, BLUE, 1.4, 12))
P.append(text(cx_ + 22, by + 32, "② 为什么会省（§2.3）", 16, weight=700, fill=BLUE))
P.append(text(cx_ + 22, by + 66, "核心注意力  O(L²) → O(Lk)，k ≪ L", 16, family=MATH, weight=700))
for j, it in enumerate(["indexer 仍是 O(L²)，但计算量远小于原来的 MLA；",
                        "再加上优化的实现，长上下文端到端明显加速。",
                        "短序列 prefill 另用 masked MHA 模式模拟 DSA，",
                        "短上下文下效率更高。"]):
    P.append(text(cx_ + 22, by + 104 + j * 28, it, 13.5))

px2 = cx_ + bw2 + 20
P.append(rect(px2, by, bw2, 238, PANEL, LINE, 1.2, 12))
P.append(text(px2 + 22, by + 32, "③ 能力没掉（§2.2，V3.2-Exp vs V3.1-Terminus）", 16, weight=700))
for j, (k, v) in enumerate([("标准基准", "2025-09 评测，长短上下文均无明显退化"),
                            ("ChatbotArena", "同样后训练，Elo 接近（2025-11-10）"),
                            ("AA-LCR", "推理模式下高 **4 分**"),
                            ("Fiction.liveBench", "多项指标上都更好")]):
    y = by + 72 + j * 40
    P.append(text(px2 + 22, y, k, 14, weight=700))
    P.append(text(px2 + 162, y, v, 13.5))
P.append(text(px2 + 22, by + 222, "第三方长上下文测评用的是此前未见过的测试集", 12.5, fill=MUTED))

P.append(footer(3))
render("03-dsa-training-and-cost", "".join(P))
