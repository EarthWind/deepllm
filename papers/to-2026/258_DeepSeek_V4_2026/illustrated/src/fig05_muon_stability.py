"""05 · Muon（§2.4，算法 1，式 28；§3.4.1）与训练稳定性（§4.2.3：Anticipatory Routing、SwiGLU Clamping）"""
from lib import *

P = []
P.append(header("Muon 与训练稳定性：正交化更新 + 两个“有效但原理未明”的稳定手段",
                "蓝 = V4 的优化与稳定部件；灰 = 对照 / 普通训练。左下奇异值轨迹按式 (28) 的两组系数自己算；右侧时间线与函数图为示意",
                5, "核心机制 C · §2.4 · §3.4.1 · §4.2.3"))

# ================= left: Muon =================
lx, lw = 60, 720
P.append(rect(lx, 178, lw, 672, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 22, 212, "① Muon（算法 1）：对每个权重矩阵的动量做近似正交化", 16.5, weight=700, fill=BLUE))
algo = [("G_{t} = ∇_{W} L_{t}(W_{t−1})", "求梯度"),
        ("M_{t} = μM_{t−1} + G_{t}", "累积动量，μ = 0.95"),
        ("O′_{t} = HybridNewtonSchulz(μM_{t} + G_{t})", "Nesterov + 混合 Newton-Schulz"),
        ("O_{t} = O′_{t} · √max(n, m) · γ", "把更新 RMS 缩放到 0.18，复用 AdamW 学习率"),
        ("W_{t} = W_{t−1}(1 − ηλ) − ηO_{t}", "weight decay λ = 0.1 + 更新")]
P.append(rect(lx + 22, 228, lw - 44, 182, BLUE_LL, "none", 0, 10))
for j, (f, c) in enumerate(algo):
    y = 258 + j * 33
    P.append(text(lx + 40, y, f"{j + 3}:", 12.5, fill=MUTED, family=MONO))
    P.append(text(lx + 70, y, f, 14, family=MATH, weight=700))
    P.append(text(lx + 420, y, "▷ " + c, 12.5, fill=BLUE))

# NS trajectories chart
cx0, cy0, cw0, ch0 = lx + 22, 426, 430, 270
P.append(text(cx0, cy0 + 14, "混合 Newton-Schulz：10 步分两段（式 28）", 14.5, weight=700))
P.append(text(cx0, cy0 + 36, "每步对奇异值 σ 做 σ ← aσ + bσ³ + cσ⁵", 12.5, fill=MUTED, family=FONT))
px, py, pw, ph = cx0 + 40, cy0 + 56, cw0 - 60, ch0 - 96
P.append(rect(px + pw * 8 / 10, py, pw * 2 / 10, ph, BLUE_LL, "none", 0, 0))
for t in (0, 0.25, 0.5, 0.75, 1.0, 1.25):
    yy = py + ph - ph * t / 1.25
    P.append(line(px, yy, px + pw, yy, "#EEF2F7", 1))
    P.append(text(px - 6, yy + 4, f"{t:g}", 11, fill=MUTED, anchor="end"))
P.append(line(px, py + ph - ph / 1.25, px + pw, py + ph - ph / 1.25, BLUE, 1, dash="4 3"))
for k in range(0, 11, 2):
    P.append(text(px + pw * k / 10, py + ph + 16, str(k), 11, fill=MUTED, anchor="middle"))
P.append(line(px, py + ph, px + pw, py + ph, MUTED, 1.2))
P.append(line(px, py, px, py + ph, MUTED, 1.2))
P.append(text(px + pw / 2, py + ph + 34, "迭代步（σ 初值 0.02 / 0.1 / 0.3 / 0.6）", 11.5, fill=MUTED, anchor="middle"))
trajs = [[0.02, 0.069, 0.236, 0.751, 1.05, 0.682, 1.134, 0.753, 1.047, 1.001, 1.0],
         [0.1, 0.34, 0.992, 0.707, 1.107, 0.712, 1.101, 0.706, 1.108, 1.011, 1.0],
         [0.3, 0.909, 0.805, 0.969, 0.729, 1.08, 0.69, 1.126, 0.739, 0.983, 1.0],
         [0.6, 1.193, 0.912, 0.801, 0.975, 0.723, 1.087, 0.694, 1.121, 1.014, 1.0]]
shades = [mix(BLUE, "#FFFFFF", t) for t in (0.0, 0.3, 0.5, 0.65)]
for tr, col in zip(trajs, shades):
    d = "M" + " L".join(f"{px + pw * k / 10:.1f},{py + ph - ph * v / 1.25:.1f}" for k, v in enumerate(tr))
    P.append(path(d, col, 2))
P.append(text(px + pw * 4 / 10, py + 14, "前 8 步：在 ≈0.7–1.13 间摆动", 11.5, fill=MUTED, anchor="middle"))
P.append(text(px + pw * 9 / 10, py + ph - 8, "后 2 步", 11.5, fill=BLUE, weight=700, anchor="middle"))

# coefficient cards
kx = cx0 + cw0 + 14
for j, (ttl, abc, note) in enumerate([("前 8 步", "(3.4445, −4.7750, 2.0315)", ["快速把奇异值推到 1 附近"]),
                                      ("后 2 步", "(2, −1.5, 0.5)", ["把奇异值精确稳定在 1", "（p(1) = 1，p′(1) = 0，自己算）"])]):
    y = cy0 + 6 + j * 128
    P.append(rect(kx, y, lx + lw - 22 - kx, 116, BLUE_LL if j else "#FFFFFF", BLUE, 1.3, 10))
    P.append(text(kx + 14, y + 26, ttl + "：(a, b, c) =", 13.5, weight=800, fill=BLUE))
    P.append(text(kx + 14, y + 54, abc, 14, family=MATH, weight=700))
    P.append(text(kx + 14, y + 80, note, 12, fill=INK, lh=1.45))

# parameters
qy = 712
P.append(rect(lx + 22, qy, lw - 44, 120, PANEL, "none", 0, 10))
P.append(text(lx + 40, qy + 28, "哪些参数不用 Muon（仍用 AdamW：β₁ = 0.9，β₂ = 0.95，ε = 10⁻²⁰，wd = 0.1）", 13.5, weight=700))
P.append(text(lx + 40, qy + 54, "embedding、prediction head、mHC 的静态偏置与门控因子、所有 RMSNorm 权重", 13))
P.append(text(lx + 40, qy + 82, "不用 QK-Clip：注意力的 query 与 KV 条目可以直接做 RMSNorm，logit 不会爆", 13))
P.append(text(lx + 40, qy + 106, "工程：ZeRO 分桶用背包算法；MoE 梯度随机舍入到 BF16 同步，通信量减半", 12.5, fill=MUTED))

# ================= right top: Anticipatory Routing =================
rx, rw = 800, 740
P.append(rect(rx, 178, rw, 352, "#FFFFFF", BLUE, 1.4, 12))
P.append(text(rx + 22, 212, "② Anticipatory Routing：路由用“旧”参数算（§4.2.3）", 16.5, weight=700, fill=BLUE))
P.append(text(rx + 22, 238, "观察：loss spike 总伴随 MoE 层的离群值，而路由本身会放大离群值 → 让骨干与路由的更新错开", 12.5, fill=MUTED))
# two-step diagram
sy = 262
for j, (lab, sub) in enumerate([("第 t − Δt 步", ["提前取出第 t 步的数据", "用 θ_{t−Δt} 前向一次，算好路由索引并缓存"]),
                                ("第 t 步", ["特征计算用当前参数 θ_{t}", "路由直接用缓存的索引（来自 θ_{t−Δt}）"])]):
    x = rx + 22 + j * 360
    P.append(rect(x, sy, 330, 92, BLUE_LL if j == 0 else "#FFFFFF", BLUE, 1.3, 10))
    P.append(text(x + 16, sy + 28, lab, 14.5, weight=800, fill=BLUE))
    P.append(text(x + 16, sy + 54, sub, 12.5, lh=1.5))
P.append(arrow(rx + 354, sy + 46, rx + 380, sy + 46, BLUE, 2))
# timeline
ty = 400
tl0, tl1 = rx + 40, rx + rw - 40
P.append(line(tl0, ty + 40, tl1, ty + 40, MUTED, 2))
segs_ = [(0.0, 0.42, "普通训练", "#FFFFFF", FAINT), (0.42, 0.78, "开启 Anticipatory Routing", BLUE_L, BLUE), (0.78, 1.0, "恢复普通训练", "#FFFFFF", FAINT)]
for a, b, lab, fl, st in segs_:
    x0, x1 = tl0 + (tl1 - tl0) * a, tl0 + (tl1 - tl0) * b
    P.append(rect(x0, ty + 22, x1 - x0 - 4, 36, fl, st, 1.2, 6))
    P.append(ctext((x0 + x1) / 2, ty + 40, lab, 12.5, weight=700, fill=BLUE if fl == BLUE_L else MUTED))
sx_ = tl0 + (tl1 - tl0) * 0.40
P.append(path(f"M{sx_ - 40},{ty + 6} L{sx_ - 18},{ty + 4} L{sx_ - 10},{ty - 22} L{sx_ - 2},{ty + 6}", INK, 1.8))
P.append(text(sx_ - 6, ty - 26, "检测到 spike", 12, weight=700, anchor="start"))
P.append(path(f"M{sx_ + 6},{ty + 66} Q{sx_ - 30},{ty + 86} {sx_ - 60},{ty + 66}", INK, 1.5, arrow=True))
P.append(text(sx_ - 70, ty + 98, "自动短暂回滚", 12, fill=MUTED, anchor="start"))
P.append(text(tl0 + (tl1 - tl0) * 0.6, ty + 82, "开启期间额外墙钟约 20%", 12.5, weight=700, fill=BLUE, anchor="middle"))
P.append(text(tl0 + (tl1 - tl0) * 0.6, ty + 102, "只在需要时开，整体额外开销可忽略", 12, fill=MUTED, anchor="middle"))

# ================= right bottom: SwiGLU clamping =================
by = 546
P.append(rect(rx, by, 430, 304, "#FFFFFF", BLUE, 1.4, 12))
P.append(text(rx + 22, by + 32, "③ SwiGLU Clamping（§4.2.3）", 16.5, weight=700, fill=BLUE))
gx, gy, gw, gh = rx + 60, by + 60, 330, 190
P.append(line(gx, gy + gh / 2, gx + gw, gy + gh / 2, MUTED, 1.1))
P.append(line(gx + gw / 2, gy, gx + gw / 2, gy + gh, MUTED, 1.1))
sc = lambda v: v / 15
X = lambda v: gx + gw / 2 + gw / 2 * sc(v)
Y = lambda v: gy + gh / 2 - gh / 2 * sc(v)
P.append(path(f"M{X(-15)},{Y(-10)} L{X(-10)},{Y(-10)} L{X(10)},{Y(10)} L{X(15)},{Y(10)}", BLUE, 2.6))
P.append(path(f"M{X(-15)},{Y(-15)} L{X(15)},{Y(15)}", FAINT, 1.2, dash="4 3"))
for v in (-10, 10):
    P.append(line(X(v), gy + gh / 2 - 4, X(v), gy + gh / 2 + 4, MUTED, 1.2))
    P.append(text(X(v), gy + gh / 2 + 18, str(v), 11, fill=MUTED, anchor="middle"))
    P.append(line(X(-15), Y(v), X(15), Y(v), "#EEF2F7", 1))
P.append(text(X(10) + 4, Y(10) - 8, "上限 10", 11.5, fill=BLUE, weight=700))
P.append(text(X(-10) - 4, Y(-10) + 18, "下限 −10", 11.5, fill=BLUE, weight=700, anchor="end"))
P.append(text(rx + 22, by + 272, "linear 分量钳到 [−10, 10]；gate 分量只设上限 10", 13, weight=700))
P.append(text(rx + 22, by + 294, "两个模型全程使用，消除离群值且不损失性能", 12, fill=MUTED))

# ================= right bottom: caveat =================
cx = rx + 446
P.append(rect(cx, by, rw - 446, 304, PANEL2, FAINT, 1.4, 12))
P.append(text(cx + 20, by + 32, "论文自己的说明", 16, weight=800, fill=INK))
cav = ["这两个办法实际有效，", "但“对其机制的全面理论", "理解目前仍是开放问题”", "（§4.2.3）。", "",
       "结论一节把它列为局限：", "原理尚不清楚，后续要研究", "训练稳定性的基础问题，", "并加强内部指标监控（§6）。"]
P.append(text(cx + 20, by + 66, cav, 13, lh=1.6))

P.append(footer(5))
render("05-muon-and-stability", "".join(P))
