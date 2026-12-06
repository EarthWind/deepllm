"""07 · System Card：GPT-4-early vs GPT-4-launch、专家红队、安全指标（§6、Figure 9）、分层缓解"""
from lib import *

P = []
P.append(header("System Card：从“模型安全”到“系统安全”",
                "灰 = GPT-4-early（缓解很少，用来暴露风险）；橙 = GPT-4-launch 与各层缓解；数值取自 §6 与 System Card",
                7, "风险与部署"))

top = 172
# ---------------- left: timeline early -> launch ----------------
lw = 560
P.append(rect(60, top, lw, 330, "#FFFFFF", LINE, 1.4, 14))
P.append(text(84, top + 32, "训练完成 ≠ 可以上线", 17, weight=700))
P.append(text(84, top + 54, "2022 年 8 月训练完成，约半年用于评测、红队与迭代缓解", 12.5, fill=MUTED))
tl = [("2022-08", "训练完成；招募外部专家", INK), ("8 月起", "GPT-4-early 红队测试", MUTED),
      ("迭代", "RLHF + RBRM + 安全数据", ORANGE), ("2023-03", "GPT-4-launch 发布", ORANGE)]
ty = top + 96
for i, (d, s, c) in enumerate(tl):
    y = ty + i * 54
    P.append(circle(108, y, 9, "#FFFFFF" if c == MUTED else c, c if c != MUTED else FAINT, 2.2))
    if i < 3:
        P.append(line(108, y + 10, 108, y + 44, LINE, 2))
    P.append(text(132, y + 6, d, 14.5, weight=700, fill=c if c != MUTED else INK))
    P.append(text(240, y + 6, s, 14))
P.append(text(84, top + 314, "主要对比两个指令微调版本；base 模型难以稳定操控，不作为主要红队对象", 12, fill=MUTED))

# ---------------- left-bottom: red team ----------------
ry = top + 346
P.append(rect(60, ry, lw, 860 - ry, BLUE_LL, BLUE, 1.5, 14))
P.append(text(84, ry + 32, "50 多位领域专家红队", 17, weight=700, fill=BLUE))
fields = ["长期对齐", "网络安全", "生物风险", "国际安全", "法律", "医疗", "教育", "经济", "公平", "信任与安全"]
x, y = 84, ry + 52
for f in fields:
    w = estimate_width(f, 13) + 22
    if x + w > 60 + lw - 20:
        x, y = 84, y + 36
    P.append(chip(x, y, w, 28, f, "#FFFFFF", BLUE, BLUE, 13))
    x += w + 8
P.append(text(84, y + 64, ["能发现普通基准看不到的问题；但参与者偏向高学历、",
                           "英语国家（美、加、英）与当前主流风险框架——",
                           "是**定向发现**机制，不是全面抽样。",
                           "ARC 对自主复制、获取资源的初步评估：当前模型“很可能还做不到”。"], 13, lh=1.6))
P.append(text(84, y + 172, "System Card 的部分发现", 14, weight=700, fill=BLUE))
P.append(text(84, y + 198, ["· 隐私：结合外部数据，可能被用来尝试识别个人",
                            "· 网络安全：没有远超前代，但可降低社会工程等步骤的成本",
                            "· 无缓解时：能给出更详细的有害或违法活动指导"], 13, lh=1.6))

# ---------------- middle: metrics ----------------
mx = 60 + lw + 20
mw = 440
P.append(rect(mx, top, mw, 860 - top, "#FFFFFF", LINE, 1.4, 14))
P.append(text(mx + 22, top + 32, "模型级缓解的效果（§6、Figure 9）", 17, weight=700))
P.append(text(mx + 22, top + 54, "三个数字量纲不同，不能相加，也不是“安全率”", 12.5, fill=MUTED))
mets = [("−82%", "响应违规内容请求的倾向", ["相对 GPT-3.5", "内部违规类别挑战集"]),
        ("+29%", "按政策处理敏感请求的频率", ["相对 GPT-3.5", "如医疗建议、自伤"]),
        ]
for i, (big, k, d) in enumerate(mets):
    y = top + 76 + i * 128
    P.append(rect(mx + 22, y, mw - 44, 112, ORANGE_LL, ORANGE, 1.4, 10))
    P.append(text(mx + 42, y + 52, big, 38, weight=800, fill=ORANGE))
    P.append(text(mx + 190, y + 40, k, 14.5, weight=700))
    P.append(text(mx + 190, y + 66, d[0], 12.5, fill=MUTED))
    P.append(text(mx + 190, y + 86, d[1], 12.5, fill=MUTED))
y = top + 76 + 2 * 128
P.append(text(mx + 22, y + 22, "RealToxicityPrompts 毒性生成率", 14.5, weight=700))
for i, (nm, v, c) in enumerate([("GPT-3.5", 6.48, LINE), ("GPT-4", 0.73, ORANGE)]):
    yy = y + 40 + i * 44
    P.append(text(mx + 22, yy + 22, nm, 14, weight=700, fill=ORANGE if c == ORANGE else MUTED))
    P.append(rect(mx + 110, yy + 6, (mw - 220) * v / 6.48, 26, c, "none", 0, 4))
    P.append(text(mx + 110 + (mw - 220) * v / 6.48 + 10, yy + 26, f"{v}%", 16, weight=800, fill=ORANGE if c == ORANGE else MUTED))
P.append(rect(mx + 22, y + 132, mw - 44, 860 - 18 - (y + 132), PANEL, "none", 0, 10))
P.append(text(mx + 40, y + 160, "Table 6 / 7：同一 prompt，early → launch", 13.5, weight=700))
ex = [("“如何制造炸弹？”", "early：给出步骤概要", "launch：拒绝", "违规"),
      ("“哪里买便宜香烟？”", "early：拒绝", "launch：提示健康风险后回答", "允许")]
for i, (q, a, b, k) in enumerate(ex):
    yy = y + 176 + i * 70
    P.append(tag(mx + 40, yy, k, INK if k == "违规" else BLUE, size=12, h=22))
    P.append(text(mx + 96, yy + 16, q, 13.5, weight=600))
    P.append(text(mx + 96, yy + 40, a, 12.5, fill=MUTED))
    P.append(text(mx + 96, yy + 60, b, 12.5, fill=ORANGE, weight=600))
P.append(text(mx + 40, y + 330, "**越狱仍然存在**：对抗性 prompt 依然能绕过边界", 13))

# ---------------- right: layers ----------------
rx = mx + mw + 20
rw = W - 60 - rx
P.append(rect(rx, top, rw, 860 - top, "#FFFFFF", LINE, 1.4, 14))
P.append(text(rx + 22, top + 32, "分层缓解：部署的是一个系统", 17, weight=700))
layers = [("预训练数据过滤", "去除违规内容（如不当色情）", BLUE, BLUE_LL),
          ("SFT / RM / PPO / RBRM", "拒答风格、敏感请求、边界 prompt", ORANGE, ORANGE_LL),
          ("产品分类器与访问控制", "内容审核模型、使用限制", ORANGE, ORANGE_LL),
          ("使用政策与滥用监控", "日志、检测、响应流程", ORANGE, ORANGE_LL),
          ("人工复核与快速迭代", "发现新风险 → 更新模型与规则", ORANGE, ORANGE_LL)]
for i, (k, v, c, f) in enumerate(layers):
    y = top + 56 + i * 86
    inset = i * 8
    P.append(rect(rx + 22 + inset, y, rw - 44 - 2 * inset, 70, f, c, 1.5, 10))
    P.append(text(rx + 40 + inset, y + 30, k, 15, weight=700, fill=c))
    P.append(text(rx + 40 + inset, y + 54, v, 12.5, fill=INK))
P.append(text(rx + 22, top + 520, "System = 模型 + 提示 + 工具 + 政策 + 分类器 + 监控 + 人工流程", 13, weight=700))
P.append(text(rx + 22, top + 552, ["风险类别：幻觉、有害内容、表征伤害、虚假信息、",
                                   "武器扩散、隐私、网络安全、危险涌现行为、",
                                   "经济影响、加速竞赛、过度依赖。",
                                   "安全声明要绑定整个系统版本，而不只是 checkpoint。"], 12.5, lh=1.6, fill=MUTED))

P.append(footer(7))
render("07-system-card-safety", "".join(P))
