"""06 · 设备受限路由（§2.2.2）、三级均衡损失（§2.2.3）、token dropping（§2.2.4）与训练并行（§3.1.3）"""
from lib import *

P = []
P.append(header("设备受限路由与三级均衡：专家稀疏之后，还要管住通信和负载",
                "橙 = DeepSeekMoE 的路由与均衡机制；灰 = 不加限制时的情况。160 个路由专家按 20 个一组放在 8 张卡上（D = 8）",
                6, "核心机制 B′ · §2.2.2–2.2.4"))

# ================= left: device-limited routing =================
lx, ly, lw, lh = 60, 178, 820, 470
P.append(rect(lx, ly, lw, lh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(lx + 22, ly + 34, "一个 token 怎样选专家：先选 M = 3 张卡，再在卡内选 Top-6", 17, weight=700))

dev_sel = {1, 4, 6}
chosen = {(1, 2), (1, 13), (4, 7), (6, 0), (6, 9), (6, 17)}       # final top-6 (device, expert idx)
free_pick = {(0, 5), (1, 2), (3, 11), (4, 7), (6, 9), (7, 14)}    # unrestricted top-6, spans 5 devices
dx0, dy0 = lx + 30, ly + 74
dw, gap = 88, 10
for d in range(8):
    x = dx0 + d * (dw + gap)
    sel = d in dev_sel
    P.append(rect(x, dy0, dw, 196, ORANGE_LL if sel else PANEL, ORANGE if sel else LINE, 2 if sel else 1.2, 8))
    P.append(ctext(x + dw / 2, dy0 + 18, f"GPU {d}", 13, weight=700, fill=ORANGE if sel else MUTED))
    for k in range(20):
        r, c = k // 4, k % 4
        cx, cy = x + 8 + c * 19, dy0 + 38 + r * 30
        on = (d, k) in chosen
        P.append(rect(cx, cy, 15, 22, ORANGE if on else ("#FFFFFF" if sel else "#E5E7EB"), ORANGE if on else LINE, 1, 3))
P.append(text(dx0, dy0 + 224, "第 1 步：按每张卡上“最高亲和度”排序，选出 M = 3 张卡（橙框）", 14, weight=600))
P.append(text(dx0, dy0 + 252, "第 2 步：只在这 3 张卡的 60 个专家里做 Top-6（深橙格）", 14, weight=600))

# comparison
cy = ly + 350
P.append(rect(lx + 22, cy, 380, 100, PANEL, LINE, 1.2, 10))
P.append(text(lx + 40, cy + 30, "不加限制的 Top-6", 15, weight=700, fill=MUTED))
P.append(text(lx + 40, cy + 58, ["6 个专家可能散在 6 张卡上，", "细粒度专家越多，每 token 的通信越多"], 13.5, fill=MUTED, lh=1.45))
P.append(rect(lx + 418, cy, 380, 100, ORANGE_LL, ORANGE, 1.4, 10))
P.append(text(lx + 436, cy + 30, "设备受限（M = 3）", 15, weight=700, fill=ORANGE))
P.append(text(lx + 436, cy + 58, ["每 token 最多发往 3 张卡；", "论文：M ≥ 3 时效果与不限制大致持平"], 13.5, lh=1.45))

# ================= right: three balance losses =================
rx, ry, rw = 900, 178, 640
P.append(rect(rx, ry, rw, 470, PANEL, LINE, 1.2, 12))
P.append(text(rx + 22, ry + 34, "三个辅助损失，各管一层的均衡", 17, weight=700))
P.append(text(rx + 22, ry + 58, "形式都是 Σ f·P：f = 实际分到的比例，P = 平均亲和度；越不均衡值越大", 13, fill=MUTED))
losses = [("专家级", "L_{ExpBal}", "α_{1} = 0.003", "对 160 个专家求 Σ f_{i}P_{i}", "防路由坍缩：少数专家被一直选中、其余学不到"),
          ("设备级", "L_{DevBal}", "α_{2} = 0.05", "把专家按卡分组，对 8 组求 Σ f'_{i}P'_{i}", "让每张卡的计算量接近，避免一张卡拖慢整步"),
          ("通信", "L_{CommBal}", "α_{3} = 0.02", "f''_{i} = 发往卡 i 的 token 比例", "路由限制保证每卡“发出”≤ MT，这一项让“接收”也接近 MT")]
for i, (lv, n, a, f, why) in enumerate(losses):
    y = ry + 80 + i * 126
    P.append(rect(rx + 22, y, rw - 44, 112, "#FFFFFF", ORANGE, 1.3, 10))
    P.append(tag(rx + 40, y + 16, lv, fill=ORANGE, size=13))
    P.append(text(rx + 120, y + 34, n, 18, family=MATH, weight=700, fill=ORANGE))
    P.append(text(rx + rw - 44, y + 34, a, 15, family=MATH, weight=700, anchor="end"))
    P.append(text(rx + 40, y + 66, f, 14, family=FONT))
    P.append(text(rx + 40, y + 94, why, 13.5, fill=MUTED))

# ================= bottom =================
by = 686
cw = (W - 120 - 20) / 2
P.append(rect(60, by, cw, 140, ORANGE_LL, ORANGE, 1.2, 12))
P.append(text(80, by + 32, "最后一道保险：设备级 token dropping（只在训练时）", 15.5, weight=700, fill=ORANGE))
P.append(text(80, by + 64, ["辅助损失只能“鼓励”均衡，不能保证。于是给每张卡设平均算力预算", "（容量因子 1.0），超出时丢掉亲和度最低的 token（这些 token 的 MoE 输出被跳过，", "残差仍保留）。约 10% 的训练序列永远不丢，评测时不丢任何 token。"], 14, lh=1.6))
x2 = 60 + cw + 20
P.append(rect(x2, by, cw, 140, PANEL, LINE, 1.2, 12))
P.append(text(x2 + 20, by + 32, "训练系统（§3.1.3，HAI-LLM 框架，H800 集群）", 15.5, weight=700))
P.append(text(x2 + 20, by + 64, ["16 路 zero-bubble 流水并行 · 8 路专家并行 · ZeRO-1 数据并行", "激活参数少 + 部分算子重计算 → 不需要张量并行", "共享专家的计算与专家并行的 all-to-all 通信重叠；路由、通信用定制 CUDA kernel"], 14, lh=1.6))

P.append(footer(6))
render("06-device-routing-balance", "".join(P))
