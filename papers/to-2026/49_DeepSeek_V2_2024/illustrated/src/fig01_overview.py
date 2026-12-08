"""01 · 方法总览：架构（§2）→ 预训练（§3.1）→ 长上下文（§3.1.4）→ SFT（§4.1）→ GRPO（§4.2），以及三个 headline 数字各来自哪里"""
from lib import *

P = []
P.append(header("方法总览：两处结构改动，加一条常规的训练流水线",
                "蓝 = MLA；橙 = DeepSeekMoE；灰 / 黑 = 沿用的训练流程；底部说明三个 headline 数字分别由谁贡献",
                1, "全流程"))

x0, y0 = 60, 182
# ---------- column 1: architecture (two-colour) ----------
cw1 = 400
P.append(rect(x0, y0, cw1, 56, INK, INK, 1, 10))
P.append(text(x0 + 18, y0 + 37, "① 架构", 21, weight=800, fill="#FFFFFF"))
P.append(text(x0 + cw1 - 16, y0 + 37, "§2 · 60 层 · d = 5120", 14, weight=600, fill="#FFFFFF", anchor="end"))
P.append(rect(x0, y0 + 68, cw1, 196, BLUE_LL, BLUE, 1.6, 10))
P.append(text(x0 + 18, y0 + 98, "MLA（每层注意力）", 17, weight=800, fill=BLUE))
for j, it in enumerate(["128 头，每头内容维 d_{h} = 128",
                        "KV 联合压缩维 d_{c} = **512**（缓存它）",
                        "Query 压缩维 d_{c}' = 1536（不进缓存）",
                        "解耦 RoPE 维 d_{h}^{R} = **64**（共享，缓存它）",
                        "推理时 W^{UK}、W^{UV} 被吸收，不还原 K/V"]):
    P.append(text(x0 + 18, y0 + 130 + j * 27, it, 14.5))
P.append(rect(x0, y0 + 276, cw1, 196, ORANGE_LL, ORANGE, 1.6, 10))
P.append(text(x0 + 18, y0 + 306, "DeepSeekMoE（第 2–60 层 FFN）", 17, weight=800, fill=ORANGE))
for j, it in enumerate(["2 个共享专家：每个 token 都经过",
                        "160 个路由专家：按亲和度选 **Top-6**",
                        "每个专家中间维 1536（细粒度，很小）",
                        "专家分到 8 张卡，每 token 最多去 **3** 张",
                        "专家级 / 设备级 / 通信 三个均衡 loss"]):
    P.append(text(x0 + 18, y0 + 338 + j * 27, it, 14.5))
P.append(rect(x0 + 18, y0 + 488, cw1 - 36, 44, "#FFFFFF", INK, 1.6, 22))
P.append(ctext(x0 + cw1 / 2, y0 + 510, "236B 参数，每 token 激活 21B", 15.5, weight=700))

# ---------- columns 2-5: pipeline ----------
cols = [
    ("② 预训练", "§3.1", ["8.1T token，中文比英文多约 12%", "比 67B 语料更大、质量更高",
                          "序列长 4K，AdamW β=(0.9, 0.95)", "峰值 lr 2.4e-4，2K 步 warmup",
                          "60% / 90% 处各 ×0.316", "batch 2304 → 9216（前 225B）",
                          "16 路 PP · 8 路 EP · ZeRO-1", "不用张量并行"], "DeepSeek-V2 Base"),
    ("③ 长上下文", "§3.1.4", ["YaRN：4K → 128K", "只作用在解耦 RoPE 的 k^{R} 上",
                            "s = 40，α = 1，β = 32", "注意力熵系数 √t = 0.0707·ln s + 1",
                            "再训 1000 步，序列 32K", "batch 576 条序列",
                            "大海捞针：128K 内表现良好"], "128K 上下文"),
    ("④ SFT", "§4.1", ["150 万条指令", "  120 万 有用性", "  30 万 安全",
                        "比 67B 版降低幻觉、提升写作", "2 个 epoch，lr 5e-6",
                        "少于 1 万条时 IFEval 明显下降"], "Chat (SFT)"),
    ("⑤ 强化学习", "§4.2", ["GRPO：组内比较，免 critic", "阶段 1：推理对齐",
                           "  代码 / 数学奖励模型", "阶段 2：人类偏好对齐",
                           "  有用 + 安全 + 规则 三个 RM", "在线 RL 优于离线",
                           "代价：BBH 等有对齐税"], "Chat (RL)"),
]
cw, gap = 248, 22
xs = x0 + cw1 + gap
for i, (ttl, sec, items, out) in enumerate(cols):
    x = xs + i * (cw + gap)
    P.append(rect(x, y0, cw, 56, MUTED, MUTED, 1, 10))
    P.append(text(x + 16, y0 + 37, ttl, 19, weight=800, fill="#FFFFFF"))
    P.append(text(x + cw - 14, y0 + 37, sec, 13.5, weight=600, fill="#FFFFFF", anchor="end"))
    P.append(rect(x, y0 + 68, cw, 404, PANEL, LINE, 1.3, 10))
    for j, it in enumerate(items):
        P.append(text(x + 16, y0 + 102 + j * 44, it, 14))
    P.append(rect(x + 16, y0 + 488, cw - 32, 44, "#FFFFFF", INK, 1.6, 22))
    P.append(ctext(x + cw / 2, y0 + 510, out, 15, weight=700))
for i in range(4):
    xa = (x0 + cw1) if i == 0 else xs + (i - 1) * (cw + gap) + cw
    P.append(arrow(xa + 2, y0 + 510, xa + gap - 2, y0 + 510, INK, 1.8))

# ---------- bottom: attribution of headline numbers ----------
by = 748
P.append(text(60, by - 14, "三个 headline 数字（都对比 DeepSeek 67B）分别从哪来", 16, weight=700))
cards = [("训练成本 −42.5%", ORANGE, ORANGE_LL, ["主要来自 MoE：每 token 只算 21B 参数；", "外加不用 TP、通信与计算重叠、定制 kernel"]),
         ("部署 KV 缓存 −93.3%", BLUE, BLUE_LL, ["主要来自 MLA：每层每 token 只存 576 个数；", "外加部署时 KV 平均量化到 6 bit"]),
         ("最大生成吞吐 5.76×", INK, PANEL, ["缓存小 → 同一节点能并发更大 batch；", "外加 FP8 权重，按真实服务长度分布测得"])]
cw3 = (W - 120 - 2 * 20) / 3
for i, (t, col, fl, s) in enumerate(cards):
    x = 60 + i * (cw3 + 20)
    P.append(rect(x, by, cw3, 92, fl, col, 1.5, 10))
    P.append(text(x + 18, by + 32, t, 17, weight=800, fill=col))
    P.append(text(x + 18, by + 60, s, 14, fill=INK, lh=1.45))

P.append(footer(1))
render("01-method-overview", "".join(P))
