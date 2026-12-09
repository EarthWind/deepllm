"""04 · Scaling GRPO（§3.1，式 5–9）：GRPO 回顾 + 四个让 RL 能放大算力的稳定器"""
from lib import *

P = []
P.append(header("把 GRPO 规模化：在原目标上加四个稳定器，后训练算力才敢加到预训练的 10% 以上",
                "橙 = 后训练 / RL 的改动；灰 = 原做法的问题；每张卡：问题 → 示意 → 做法",
                4, "核心机制 B · §3.1"))

# ================= top: GRPO recap =================
ty = 176
P.append(rect(60, ty, W - 120, 142, PANEL, LINE, 1.2, 12))
P.append(text(84, ty + 32, "GRPO 回顾（式 5–6）", 16, weight=700))
P.append(text(84, ty + 66, "J(θ) = E [ 1/G Σ_{i} 1/|o_{i}| Σ_{t} ( min( r_{i,t}Â_{i,t} , clip(r_{i,t}, 1−ε, 1+ε)Â_{i,t} ) − β·D_{KL}(π_{θ} ‖ π_{ref}) ) ]",
                  16, family=MATH, weight=700))
P.append(text(84, ty + 98, "r_{i,t} = π_{θ}(o_{i,t}) / π_{old}(o_{i,t})：重要性采样比；每个问题 q 从 π_{old} 采一组 G 个回答", 13.5))
P.append(text(84, ty + 124, "Â_{i,t} = R_{i} − mean(R)：组内结果奖励减去组均值（论文 V3.2 版写法，不除 std）", 13.5))
# group sketch
gx = 1110
P.append(text(gx, ty + 32, "一组 G 个回答（数值为示意）", 13.5, weight=700, fill=MUTED))
rs = [0.9, 0.2, 0.7, 0.1, 0.6]
for i, r in enumerate(rs):
    x = gx + i * 84
    P.append(rect(x, ty + 46, 70, 30, "#FFFFFF", LINE, 1.2, 6))
    P.append(ctext(x + 35, ty + 61, f"o_{{{i + 1}}}", 13.5, family=MATH))
    a = r - sum(rs) / len(rs)
    col = ORANGE if a > 0 else MUTED
    P.append(ctext(x + 35, ty + 96, f"R={r}", 12.5, fill=INK))
    P.append(ctext(x + 35, ty + 120, f"Â={a:+.1f}", 13, fill=col, weight=700))

# ================= four cards =================
cy = 336
cw = (W - 120 - 3 * 20) / 4
ch = 502

def card(i, title, problem, fix, note):
    x = 60 + i * (cw + 20)
    out = [rect(x, cy, cw, ch, "#FFFFFF", LINE, 1.2, 12),
           rect(x, cy, cw, 48, ORANGE, ORANGE, 1, 12), rect(x, cy + 30, cw, 18, ORANGE, ORANGE, 0, 0),
           text(x + 18, cy + 32, title, 17, weight=800, fill="#FFFFFF")]
    out.append(tag(x + 18, cy + 62, "问题", fill="#94A3B8", size=12.5, h=22))
    out.append(text(x + 18, cy + 108, problem, 13.5, lh=1.5))
    out.append(tag(x + 18, cy + 318, "做法", fill=ORANGE, size=12.5, h=22))
    out.append(text(x + 18, cy + 364, fix, 13.5, lh=1.5))
    out.append(text(x + 18, cy + ch - 26, note, 12, fill=MUTED))
    return x, "".join(out)

# ---- 1. unbiased KL
x, s = card(0, "① 无偏 KL 估计（式 7）",
            ["token 是从 π_{old} 采的，原 K3 估计", "没做校正；当 π_{θ} ≪ π_{ref} 时，K3 的", "梯度给这些 token 极大的、无界的权重，",
             "噪声累积，样本质量下降、训练不稳。"],
            ["给 K3 乘上 π_{θ}/π_{old} 做重要性校正：", "", "", "",
             "梯度变成无偏，消除系统误差。"],
            "KL 强度按领域调；数学等领域可弱化甚至不加")
P.append(s)
vy = cy + 196
P.append(rect(x + 18, vy, cw - 36, 100, ORANGE_LL, "none", 0, 8))
P.append(text(x + 30, vy + 28, "K3 本身：", 13, fill=MUTED, weight=600))
P.append(text(x + 30, vy + 56, "π_{ref}/π_{θ} − log(π_{ref}/π_{θ}) − 1", 15, family=MATH, weight=700))
P.append(text(x + 30, vy + 86, "π_{θ} ≪ π_{ref} 时，梯度权重无界", 13, fill=INK))
P.append(rect(x + 18, cy + 378, cw - 36, 42, "#FFFFFF", ORANGE, 1.4, 8))
P.append(ctext(x + cw / 2, cy + 399, "D_{KL} = (π_{θ}/π_{old})·[ K3 ]", 15, family=MATH, weight=700, fill=ORANGE))

# ---- 2. off-policy sequence masking
x, s = card(1, "② 离策略序列屏蔽（式 8–9）",
            ["一大批 rollout 切成多个 mini-batch", "更新多步 → 天然 off-policy；推理框架", "与训练框架实现不同，又加一层偏差。", ""],
            ["只屏蔽 Â < 0 且 π_{old} 与 π_{θ} 偏离过大", "（序列平均 log π_{old}/π_{θ} > δ）的序列；",
             "π_{old} 直接取推理引擎返回的概率，", "两种 off-policy 来源一并覆盖。"],
            "直觉：从自己的错误里学，但别被太偏的负样本带偏")
P.append(s)
vy = cy + 186
gx0, gw, gh = x + 112, 96, 46
P.append(ctext(gx0 + gw / 2, vy + 8, "Â > 0", 13, weight=700))
P.append(ctext(gx0 + gw * 1.5 + 6, vy + 8, "Â < 0", 13, weight=700))
P.append(text(x + 18, vy + 50, "偏离 ≤ δ", 13, weight=600))
P.append(text(x + 18, vy + 102, "偏离 > δ", 13, weight=600))
cells = [("保留", "#FFFFFF", INK), ("保留", "#FFFFFF", INK), ("保留", "#FFFFFF", INK), ("屏蔽 M=0", ORANGE, "#FFFFFF")]
for k, (lab, fl, col) in enumerate(cells):
    r_, c_ = k // 2, k % 2
    xx = gx0 + c_ * (gw + 6)
    yy = vy + 22 + r_ * (gh + 6)
    P.append(rect(xx, yy, gw, gh, fl, ORANGE if fl == ORANGE else LINE, 1.3, 6))
    P.append(ctext(xx + gw / 2, yy + gh / 2, lab, 13.5, fill=col, weight=700))

# ---- 3. keep routing
x, s = card(2, "③ Keep Routing",
            ["同一输入在推理与训练时可能被路由", "到不同专家（框架差异 + 策略更新），", "被激活的参数子空间突然跳变，",
             "优化不稳，off-policy 更严重。"],
            ["记录采样时推理框架里的专家路由，", "训练时强制走同一条路由，", "保证被优化的正是采样时用的专家。", ""],
            "MoE 的 RL 稳定性关键；自 V3-0324 起就在用")
P.append(s)
vy = cy + 184
for row, (lab, chosen, col) in enumerate([("采样", {1, 4}, ORANGE), ("训练", {1, 4}, ORANGE)]):
    yy = vy + row * 54
    P.append(text(x + 18, yy + 26, lab, 13, weight=700))
    for e in range(7):
        xx = x + 70 + e * 36
        on = e in chosen
        P.append(rect(xx, yy + 6, 30, 30, ORANGE_L if on else "#FFFFFF", col if on else LINE, 1.5 if on else 1.1, 5))
        P.append(ctext(xx + 15, yy + 21, f"E{e + 1}", 11, fill=ORANGE if on else FAINT, weight=700 if on else 400))
P.append(path(f"M{x + cw - 34},{vy + 28} C{x + cw - 14},{vy + 40} {x + cw - 14},{vy + 70} {x + cw - 34},{vy + 82}", ORANGE, 1.6, arrow=True))
P.append(text(x + 18, vy + 120, "不再让训练侧重新算 top-k 路由", 12.5, fill=MUTED))

# ---- 4. keep sampling mask
x, s = card(3, "④ Keep Sampling Mask",
            ["RL 采样用 top-p / top-k，避免把极低", "概率的 token 当优化目标；但截断后", "π_{old} 与 π_{θ} 的动作空间不一致，", "违背重要性采样，训练不稳。"],
            ["保存采样时的截断 mask，训练时同样", "作用到 π_{θ} 上，让两个策略共享", "同一个动作子空间。", ""],
            "实测：top-p + 该策略能保持 RL 中的语言一致性")
P.append(s)
vy = cy + 186
probs = [0.95, 0.75, 0.55, 0.38, 0.22, 0.12, 0.08, 0.05, 0.03, 0.02]
for k, pv in enumerate(probs):
    xx = x + 26 + k * 30
    hh = 90 * pv
    keep = k < 4
    P.append(rect(xx, vy + 100 - hh, 22, hh, ORANGE if keep else "#E5E7EB", ORANGE if keep else "#E5E7EB", 1, 2))
P.append(line(x + 20, vy + 100, x + 26 + 10 * 30, vy + 100, MUTED, 1.2))
P.append(line(x + 26 + 4 * 30 - 4, vy - 4, x + 26 + 4 * 30 - 4, vy + 104, ORANGE, 1.4, dash="4 3"))
P.append(text(x + 26, vy + 120, "top-p 保留区（π_{old} 与 π_{θ} 共用）", 12.5, fill=ORANGE, weight=600))
P.append(text(x + 26 + 4 * 30 + 4, vy + 10, "截断：训练时也屏蔽", 12, fill=MUTED))

P.append(footer(4))
render("04-scaling-grpo", "".join(P))
