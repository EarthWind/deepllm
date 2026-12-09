"""00 · 封面：一句话贡献 + 在 V2 架构上新增的四处创新（两个算法侧、两个系统侧）+ 目录"""
from lib import *

P = []
# ---------------- left: title block ----------------
P.append(text(60, 92, "论文方法图解 · 共 8 张", 17, fill=MUTED, weight=700))
P.append(text(60, 152, "DeepSeek-V3", 46, weight=800))
P.append(text(60, 210, "671B 的 MoE 只激活 37B，算法和系统一起压成本", 27, weight=600))
P.append(text(60, 244, "DeepSeek-AI · arXiv 2024-12-27 首发 · 本图依据 v2（2025-02-18）· DeepSeek-V3 Technical Report", 13.5, fill=MUTED))

P.append(rect(60, 272, 660, 196, PANEL, LINE, 1.4, 12))
P.append(text(84, 306, "一句话", 15, weight=700))
P.append(text(84, 342, ["沿用 V2 的 **MLA + DeepSeekMoE**，把规模放大到 671B 总参数、",
                        "每 token 激活 37B；算法上用**无辅助损失的负载均衡**和 **MTP** 提效果，",
                        "系统上用 **FP8 混合精度**和 **DualPipe** + 跨节点 all-to-all 降成本。",
                        "14.8T token 预训练，正式训练共 2.788M H800 GPU 小时，",
                        "全程没有不可恢复的 loss spike，也没有回滚。"], 16.5, lh=1.6))

P.append(text(60, 500, "目录", 15, weight=700, fill=MUTED))
toc = ["01 方法总览：继承什么、新增什么", "02 架构：MLA + DeepSeekMoE",
       "03 无辅助损失的负载均衡", "04 多 token 预测（MTP）",
       "05 FP8 混合精度训练", "06 DualPipe 与跨节点通信",
       "07 结果与成本"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 340, 528 + row * 26, t, 14.5))

# ---------------- right: four innovations ----------------
rx, ry, rw, rh = 770, 60, 770, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "在 V2 架构上新增的四处设计（§1 主要贡献）", 18, weight=700))
P.append(text(rx + 24, ry + 64, "蓝 = 架构 / 算法侧；橙 = 系统 / 训练效率侧；灰 = 要解决的问题", 13.5, fill=MUTED))

pillars = [
    ("问题 ① 路由", ["辅助损失太大", "会伤模型效果"], "无辅助损失的负载均衡", BLUE, BLUE_LL,
     ["每个专家一个 bias，只用来选 Top-K，不进门控权重",
      "按 batch 负载每步 ±γ 调整；另有 α = 0.0001 的序列级损失"]),
    ("问题 ② 目标", ["每个位置只学", "下一个 token"], "多 token 预测（MTP，D = 1）", BLUE, BLUE_LL,
     ["串行模块多预测 1 个 token，保留完整因果链",
      "推理可丢弃；或做投机解码，第 2 个 token 接受率 85%–90%"]),
    ("问题 ③ 算力", ["BF16 GEMM 慢、", "显存占用大"], "FP8 混合精度训练", ORANGE, ORANGE_LL,
     ["Linear 的三个 GEMM 用 FP8；1×128 / 128×128 细粒度缩放",
      "每 128 个元素提升到 CUDA Core 累加；相对 BF16 误差 < 0.25%"]),
    ("问题 ④ 通信", ["跨节点专家并行", "计算 : 通信 ≈ 1 : 1"], "DualPipe + 跨节点 all-to-all", ORANGE, ORANGE_LL,
     ["前向、反向 chunk 成对重叠，双向流水线，气泡更少",
      "IB + NVLink 两级转发，20 个 SM 就能跑满带宽"]),
]
py = ry + 88
ph = 120
for i, (k, prob, sol, col, fl, items) in enumerate(pillars):
    y = py + i * (ph + 12)
    P.append(rect(rx + 24, y, 200, ph, PANEL2, LINE, 1.2, 10))
    P.append(text(rx + 40, y + 34, k, 16, weight=800, fill=MUTED))
    P.append(text(rx + 40, y + 66, prob, 14.5, fill=INK, lh=1.5))
    P.append(arrow(rx + 228, y + ph / 2, rx + 262, y + ph / 2, col, 1.8))
    P.append(rect(rx + 266, y, rw - 290, ph, fl, col, 1.6, 10))
    P.append(text(rx + 286, y + 34, sol, 17, weight=800, fill=col))
    for j, it in enumerate(items):
        P.append(text(rx + 286, y + 68 + j * 28, "· " + it, 14.5))

# ---------------- bottom stat cards ----------------
cy = 716
stats = [("671B / 37B", "总参数 / 每 token 激活参数", "61 层；256 个路由专家选 8 个", INK),
         ("14.8T", "预训练 token", "序列长 4K，再扩展到 32K → 128K", INK),
         ("2.788M", "H800 GPU 小时（全部正式训练）", "预训练 2664K + 扩展 119K + 后训练 5K", ORANGE),
         ("$5.576M", "按 $2 / GPU·小时折算", "不含此前的研究与消融实验", ORANGE)]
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
