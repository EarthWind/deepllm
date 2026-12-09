"""01 · 方法总览：继承自 V2 的部分 vs V3 新增（§1、§2）→ 训练流程（§4.2、§4.3、§5）→ 训练成本（表 1）"""
from lib import *

P = []
P.append(header("方法总览：V2 的骨架 + 四处新设计，预训练 → 长上下文 → SFT → RL",
                "灰 = 继承自 DeepSeek-V2；蓝 = 新增的架构 / 算法设计；橙 = 新增的系统 / 训练效率设计；黑 = 训练流程",
                1, "全流程 · §1 · §2 · §4 · §5"))

# ---------------- top: inherited vs new ----------------
ty = 172
P.append(rect(60, ty, 430, 214, PANEL2, LINE, 1.2, 12))
P.append(text(82, ty + 34, "继承自 V2（§2.1）", 17, weight=800, fill=MUTED))
P.append(rect(82, ty + 52, 386, 64, "#FFFFFF", LINE, 1.2, 10))
P.append(text(100, ty + 78, "MLA：多头潜在注意力", 15, weight=700))
P.append(text(100, ty + 102, "KV 联合压缩成 latent，推理时缓存小", 13, fill=MUTED))
P.append(rect(82, ty + 126, 386, 64, "#FFFFFF", LINE, 1.2, 10))
P.append(text(100, ty + 152, "DeepSeekMoE：细粒度专家 + 共享专家", 15, weight=700))
P.append(text(100, ty + 176, "其余未特别说明的细节也沿用 V2 设置", 13, fill=MUTED))

P.append(arrow(500, ty + 107, 538, ty + 107, INK, 1.8))

nx, nw = 548, W - 60 - 548
P.append(rect(nx, ty, nw, 214, "#FFFFFF", LINE, 1.2, 12))
P.append(text(nx + 22, ty + 34, "V3 新增（§1 主要贡献）", 17, weight=800))
P.append(text(nx + 230, ty + 34, "另有小改动：路由 affinity 改用 sigmoid；节点受限路由（≤ 4 节点）；训练与推理都不丢 token", 13, fill=MUTED))
news = [("无辅助损失的负载均衡", ["bias 只管选专家", "见第 3 页"], BLUE, BLUE_LL),
        ("多 token 预测（MTP）", ["多学 1 个未来 token", "见第 4 页"], BLUE, BLUE_LL),
        ("FP8 混合精度训练", ["首次在超大模型上验证", "见第 5 页"], ORANGE, ORANGE_LL),
        ("DualPipe + all-to-all 内核", ["计算与通信重叠", "见第 6 页"], ORANGE, ORANGE_LL)]
cw4 = (nw - 44 - 3 * 14) / 4
for i, (t, s, col, fl) in enumerate(news):
    x = nx + 22 + i * (cw4 + 14)
    P.append(rect(x, ty + 56, cw4, 136, fl, col, 1.6, 10))
    P.append(text(x + 16, ty + 92, t, 15.5, weight=800, fill=col))
    P.append(text(x + 16, ty + 128, s[0], 14))
    P.append(text(x + 16, ty + 166, s[1], 13, fill=MUTED))

# ---------------- middle: training pipeline ----------------
py = 412
P.append(text(60, py + 4, "训练流程", 16, weight=700))
stages = [
    ("① 预训练", "§4.1 · §4.2",
     ["**14.8T** token，序列长 **4K**", "lr：2K 步升到 2.2×10^{−4}，保持到 10T，",
      "　再 4.3T 余弦降到 2.2×10^{−5}，", "　最后 500B：2.2×10^{−5} → 7.3×10^{−6}",
      "batch：3072 → 15360（前 469B）", "目标：下一 token + MTP + 极小平衡损失"], "4K Base"),
    ("② 上下文扩展", "§4.3",
     ["YaRN，只作用于解耦的 RoPE key k^{R}", "阶段 1：4K → **32K**，batch 1920",
      "阶段 2：32K → **128K**，batch 480", "两阶段各 **1000** 步", "lr = 7.3×10^{−6}",
      "NIAH 测试：128K 内都表现良好"], "DeepSeek-V3-Base"),
    ("③ SFT", "§5.1",
     ["**1.5M** 条指令数据，多领域", "推理数据：由内部 **DeepSeek-R1** 生成，",
      "　经专家模型 + 拒绝采样控制长度与格式", "非推理数据：DeepSeek-V2.5 生成，",
      "　人工核验", "2 epoch，lr 5×10^{−6} → 1×10^{−6}"], "SFT checkpoint"),
    ("④ RL", "§5.2",
     ["算法：**GRPO**（不要 critic，组内基线）", "规则 RM：数学答案、代码测试用例",
      "模型 RM：从 V3 SFT checkpoint 训练，", "　偏好数据带推理过程（CoT）",
      "prompt 覆盖代码、数学、写作、", "　角色扮演、问答"], "DeepSeek-V3（Chat）"),
]
gap = 22
cw = (W - 120 - 3 * gap) / 4
for i, (ttl, sec, items, out) in enumerate(stages):
    x = 60 + i * (cw + gap)
    y = py + 20
    P.append(rect(x, y, cw, 46, INK, INK, 1, 10))
    P.append(text(x + 16, y + 31, ttl, 18, weight=800, fill="#FFFFFF"))
    P.append(text(x + cw - 14, y + 31, sec, 13, weight=600, fill="#FFFFFF", anchor="end"))
    P.append(rect(x, y + 56, cw, 196, PANEL, LINE, 1.2, 10))
    for j, it in enumerate(items):
        P.append(text(x + 16, y + 84 + j * 30, it, 13.5))
    P.append(rect(x + 30, y + 264, cw - 60, 36, "#FFFFFF", INK, 1.5, 18))
    P.append(ctext(x + cw / 2, y + 282, out, 14.5, weight=700))
    if i < 3:
        xa = x + cw
        P.append(arrow(xa + 2, y + 282, xa + gap - 2, y + 282, INK, 1.8))

# ---------------- bottom: cost table (Table 1) ----------------
by = 744
P.append(rect(60, by, 940, 108, "#FFFFFF", ORANGE, 1.4, 12))
P.append(text(80, by + 30, "训练成本（表 1，按 H800 租价 $2 / GPU·小时）", 15.5, weight=800, fill=ORANGE))
cols = [("", "H800 GPU 小时", "美元"), ("预训练", "2664K", "$5.328M"), ("上下文扩展", "119K", "$0.238M"),
        ("后训练", "5K", "$0.01M"), ("合计", "2788K", "$5.576M")]
xs = [80, 300, 470, 640, 800]
for k, (a, b, c) in enumerate(cols):
    wt = 800 if k == 4 else 600
    colr = ORANGE if k == 4 else INK
    P.append(text(xs[k], by + 56, a, 13.5, weight=700, fill=MUTED))
    P.append(text(xs[k], by + 78, b, 15, weight=wt if k else 400, fill=colr if k else MUTED))
    P.append(text(xs[k], by + 99, c, 15, weight=wt if k else 400, fill=colr if k else MUTED))

P.append(rect(1020, by, W - 60 - 1020, 108, ORANGE_LL, ORANGE, 1.4, 12))
P.append(text(1040, by + 30, "怎么读这个数", 15.5, weight=800, fill=ORANGE))
P.append(text(1040, by + 56, ["每 1T token 只要 180K GPU 小时 = 2048 卡跑 3.7 天；", "预训练不到两个月，占总量约 95.6%（自己算）；",
                              "只算正式训练，不含此前的架构 / 算法 / 数据研究与消融"], 13, lh=1.5))

P.append(footer(1))
render("01-method-overview", "".join(P))
