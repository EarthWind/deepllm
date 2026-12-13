"""06 · 高效架构扩展（Single-Pass mHC、Engram、DSpark，§2.4）与优化器改动（head-wise Muon、Sinkhorn 平衡更新，§2.5）"""
from lib import *

P = []
P.append(header("配套改动：残差少读一遍、记忆靠查表、草稿另训，embedding 不再用 Adam",
                "蓝 = 架构与推理效率（§2.4）；橙 = 优化器（§2.5、§4.2.2）。Single-Pass mHC 的访存量是论文给的式子，n = 4 时的数值为自己代入",
                6, "扩展 · §2.4.1–2.4.3 · §2.5 · 算法 1"))

# ---------------- ① Single-Pass mHC ----------------
P.append(rect(60, 172, 740, 330, "#FFFFFF", BLUE, 1.4, 12))
P.append(text(82, 204, "① Single-Pass mHC（§2.4.1）", 16, weight=800, fill=BLUE))
P.append(text(82, 238, "V4 的 mHC（式 2）：X_{l+1} = B_{l} X_{l} + C_{l} F_{l}(A_{l} X_{l})，(A_{l}, B_{l}, C_{l}) = H(X_{l})", 14, family=MATH))
P.append(text(82, 268, "V4.1（式 6）：X_{l+1} = B_{l} X_{l} + C_{l} F_{l}(A_{l−1} X_{l})", 14, family=MATH, fill=BLUE))
P.append(text(82, 296, ["问题：A_{l} 要等 H 对整条隐藏维度归约完才有，输入混合只能再读一遍 X_{l}。",
                        "改成用上一块的 A_{l−1}，每个 tile 读进来就能同时做输入混合和系数累加；论文称性能损失可忽略。"], 12.5, fill=INK, lh=1.55))
bars = [("V4 多 kernel 实现", 20, "(4n+4)d", GRAY), ("融合成两遍", 14, "(3n+2)d", "#93C5FD"),
        ("Single-Pass / 下界", 10, "(2n+2)d", BLUE)]
for j, (lab, v, f, col) in enumerate(bars):
    y = 356 + j * 44
    P.append(text(82, y + 22, lab, 13, weight=700))
    w = 18 * v
    P.append(rect(250, y + 2, w, 30, BLUE_L if col == BLUE else PANEL2, col, 1.4, 5))
    P.append(text(250 + w + 10, y + 23, f"{f} = {v}d", 14, weight=800, fill=col if col != GRAY else INK, family=MATH))
P.append(text(82, 492, "n = 4 条残差流时每块激活读写量（自己代入）；部署用单个 Mega-mHC kernel，还融合了 pre-norm 与 FP8 转换", 11.5, fill=MUTED))

# ---------------- ② Engram ----------------
P.append(rect(820, 172, 720, 330, "#FFFFFF", BLUE, 1.4, 12))
P.append(text(842, 204, "② Engram：条件记忆，把“记”和“算”分开（§2.4.2）", 16, weight=800, fill=BLUE))
flow = [("最近 2/3/4 个 token", 140), ("8 个哈希头", 100), ("查表（FP8）", 100), ("上下文门控", 100), ("写回残差流", 100)]
x = 842
for j, (s_, w) in enumerate(flow):
    P.append(box(x, 226, w, 46, s_, 12.5, fill=BLUE_LL if j else PANEL2, stroke=BLUE if j else LINE, color=INK, weight=700))
    if j < len(flow) - 1:
        P.append(arrow(x + w, 249, x + w + 20, 249, BLUE, 1.4))
    x += w + 24
items = ["196B 参数，平均分到两个模块，放在第 1 层与第 14 层（零起编号），平衡流水线显存",
         "每个 N-gram 阶数 8 个哈希头、总嵌入维 2048；每头一张约 16M 行的表，表长取不同素数",
         "沿用原设计（分词压缩、多头哈希、上下文门控、多分支融合），去掉短因果卷积",
         "地址只取决于输入 token → 推理时可经 RDMA 从主存预取，与第一个 Transformer 块重叠",
         "表与 embedding、预测头一样用“动量 + Sinkhorn 平衡”更新；Engram 学习率放大 5 倍"]
for j, s_ in enumerate(items):
    P.append(text(842, 304 + j * 38, s_, 12.5, fill=INK))
P.append(text(842, 492, "出处：Cheng et al., 2026（同团队的 Engram 论文）", 11.5, fill=MUTED))

# ---------------- ③ DSpark ----------------
P.append(rect(60, 518, 740, 236, "#FFFFFF", BLUE, 1.4, 12))
P.append(text(82, 550, "③ DSpark：取代 MTP 的投机解码模块（§2.4.3）", 16, weight=800, fill=BLUE))
ds = [("草稿器", "3 个 Transformer 块，滑窗 128；一次前向并行出 5 个草稿位置的 base logits"),
      ("Markov 头", "轻量地建模草稿 token 之间的依赖（半自回归）"),
      ("置信度头", "预测每个位置的条件接受概率 → 估计前缀存活概率"),
      ("调度器", "结合实测吞吐曲线，按当前负载给每个请求选验证长度，最大化整体吞吐"),
      ("训练", "预训练后单独训（冻结骨干）；后训练里随策略一起训，但梯度不回传骨干")]
for j, (k, v) in enumerate(ds):
    y = 586 + j * 32
    P.append(text(82, y, k, 13.5, weight=800, fill=BLUE))
    P.append(text(180, y, v, 12.5))
P.append(text(82, 742, "因此 V4.1 预训练时不再带 MTP；DSpark 同时加速线上服务和 RL / OPD 的 rollout", 11.5, fill=MUTED))

# ---------------- ④ optimizer ----------------
P.append(rect(820, 518, 720, 236, ORANGE_LL, ORANGE, 1.4, 12))
P.append(text(842, 550, "④ 优化器：每类参数各用各的（§2.5、§4.2.2）", 16, weight=800, fill=ORANGE))
opt = [("Muon", "骨干线性层、Engram 投影、视觉投影器；动量 0.95，更新 RMS 重标到 0.18"),
       ("head-wise Muon", "Q、K 权重按头拆开各自正交化：不同头不同预条件器，优于普通 Muon"),
       ("Sinkhorn 平衡更新", "Engram 表、token embedding、预测头：动量后交替行/列归一化（K = 11）"),
       ("AdamW", "归一化层权重、偏置与缩放因子等非矩阵参数（β = 0.9 / 0.95）")]
for j, (k, v) in enumerate(opt):
    y = 588 + j * 36
    P.append(text(842, y, k, 13.5, weight=800, fill=ORANGE))
    P.append(text(1000, y, v, 12.5))
P.append(text(842, 738, "Sinkhorn 更新只需一个动量缓冲，比 Adam 省显存，论文称效果还更好；行 = token / N-gram，列 = 特征", 11.5, fill=MUTED))

# ---------------- bottom: algorithm 1 + modality bias ----------------
by = 770
P.append(rect(60, by, 1480, 80, PANEL, LINE, 1.2, 12))
P.append(text(82, by + 30, "算法 1（自己概括）：M ← βM + (1−β)G；Ĝ ← βM + (1−β)G；屏蔽近零行；奇数步行归一化、偶数步列归一化，共 K 步；Δ = √n·U；W ← W − γη·Δ", 13, fill=INK))
P.append(text(82, by + 58, "多模态 MoE 负载均衡：图像与文本各一套专家修正偏置，各按自己的负载更新；偏置只管选专家，门控权重仍用原始分数（§2.1.1）", 13, fill=BLUE))

P.append(footer(6))
render("06-extensions-and-optimizer", "".join(P))
