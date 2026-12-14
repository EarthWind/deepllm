"""00 · 封面：一句话 + JEPA 结构 + 六模块缩略 + 关键数字"""
from lib import *

P = []
P.append(text(60, 92, "论文方法图解 · 共 8 张", 17, fill=MUTED, weight=700))
P.append(text(60, 150, "A Path Towards", 40, weight=800))
P.append(text(60, 200, "Autonomous Machine Intelligence", 40, weight=800))
P.append(text(60, 250, "JEPA 的出处：在表示空间里预测，而不是在像素里生成", 23, weight=600))
P.append(text(60, 282, "Yann LeCun · NYU / Meta FAIR · 立场论文 · Version 0.9.2（OpenReview，2022-06-27）· 62 页", 13.5, fill=MUTED))

P.append(rect(60, 306, 680, 214, PANEL, LINE, 1.4, 12))
P.append(text(84, 340, "一句话", 15, weight=700))
P.append(text(84, 376, ["人和动物靠**世界模型**，很少试错就能学会新技能。作者提出一个由六个",
                        "可微模块组成的自主智能体，核心是 **JEPA**：两个编码器把 x、y 变成",
                        "表示，预测器只在**表示空间**里从 s_{x} 预测 s_{y}；预测不了的细节",
                        "交给编码器丢掉，或交给潜变量 z。",
                        "全文**没有实验**，是一份研究纲领。"], 16.5, lh=1.6))

P.append(text(60, 552, "目录", 15, weight=700, fill=MUTED))
toc = ["01 六个模块与三个挑战", "02 Mode-1 / Mode-2：反应与规划",
       "03 能量模型与坍缩", "04 JEPA：在表示空间预测",
       "05 非对比训练：四条准则与 VICReg", "06 H-JEPA 与分层规划",
       "07 立场、开放问题与后续工作"]
for i, t in enumerate(toc):
    col, row = i % 2, i // 2
    P.append(text(60 + col * 350, 580 + row * 26, t, 14.5))

# right: JEPA diagram
rx, ry, rw, rh = 790, 60, 750, 620
P.append(rect(rx, ry, rw, rh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(rx + 24, ry + 38, "论文图 12：联合嵌入预测架构（JEPA）", 18, weight=700))
P.append(text(rx + 24, ry + 64, "蓝 = 表示与预测；橙 = 能量（代价）；灰 = 原始观测；虚线圆 = 潜变量", 13.5, fill=MUTED))
P.append(jepa(rx + 90, ry + 120, 1.03))
P.append(rect(rx + 24, ry + 540, rw - 48, 58, ORANGE_LL, ORANGE_L, 1, 8))
P.append(ctext(rx + rw / 2, ry + 569, "能量 F(x, y) = min_{z} D(s_{y}, Pred(s_{x}, z))：x、y 相容时低，不相容时高", 16, fill=INK, weight=600))

# bottom numbers
nums = [("62 页", "立场论文，0 个实验、0 行官方代码"), ("6 个模块", "配置器 · 感知 · 世界模型 · 代价 · 记忆 · 行动者"),
        ("2 种模式", "Mode-1 反应式 · Mode-2 用世界模型规划"), ("4 条准则", "非对比训练 JEPA，防止能量坍缩")]
bw = (W - 120 - 3 * 20) / 4
for i, (a, b) in enumerate(nums):
    x = 60 + i * (bw + 20)
    P.append(rect(x, 712, bw, 118, PANEL, LINE, 1.2, 12))
    P.append(text(x + 22, 762, a, 30, weight=800))
    P.append(text(x + 22, 800, wrap(b, bw - 44, 14), 14, fill=MUTED))
P.append(footer(0))
render("00-cover", "".join(P))
