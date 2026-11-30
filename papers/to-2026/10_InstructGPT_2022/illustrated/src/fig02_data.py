"""02 · 数据与标注员（Table 1, 6, 7；Section 3.2–3.4；Appendix B）"""
from lib import *

P = []
P.append(header("数据与标注员：规模不大，难在“谁来标、按什么标”",
                "三份数据都以 prompt 为单位；真实用户的用法以开放式生成为主（Section 3.2–3.4, Table 1, Table 6, Appendix B）", 2, "数据与标注员"))
P.append(legend(W - 60, 62, ("hf", "base")))

P.append(panel(60, 172, 760, 330, "三份训练数据（Table 6，单位：prompt 条数）", 1))
sets = [("SFT", 11295, 1430, "标签：标注员写的示范", True), ("RM", 6623, 26584, "标签：4–9 个回答的排序", True), ("PPO", 0, 31144, "没有人工标签，只当输入", False)]
for i, (n, lab, cus, note, has) in enumerate(sets):
    y = 232 + i * 82
    P.append(text(84, y + 26, n, 20, weight=800))
    k = 480 / 34000
    x = 160
    if lab:
        P.append(rect(x, y, lab * k, 38, "#FFFFFF", MUTED, 1.4, 4, dash="5 3"))
        P.append(ctext(x + lab * k / 2, y + 19, f"{lab:,}", 14, weight=700))
    P.append(rect(x + lab * k, y, cus * k, 38, PANEL2, MUTED, 1.4, 4))
    if cus * k > 60:
        P.append(ctext(x + (lab + cus * k / k) * k - cus * k / 2, y + 19, f"{cus:,}", 14, weight=700))
    else:
        P.append(text(x + (lab + cus) * k + 8, y + 25, f"{cus:,}", 14, weight=700))
    P.append(text(x, y + 60, note, 13, fill=HF if has else MUTED, weight=700 if has else 400))
    P.append(text(796, y + 25, f"共 {lab + cus:,}", 14, fill=MUTED, anchor="end"))
P.append(rect(160, 474, 16, 14, "#FFFFFF", MUTED, 1.2, 3, dash="4 2"))
P.append(text(184, 486, "标注员写的 prompt", 13, fill=MUTED))
P.append(rect(340, 474, 16, 14, PANEL2, MUTED, 1.2, 3))
P.append(text(364, 486, "用户在 Playground 提交的 prompt（不用生产 API 数据）", 13, fill=MUTED))

P.append(panel(840, 172, 700, 330, "用户到底拿它做什么（Table 1，RM 数据集）", 2))
uc = [("生成", 45.6), ("开放问答", 12.4), ("头脑风暴", 11.2), ("聊天", 8.4), ("改写", 6.6), ("摘要", 4.2), ("分类", 3.5), ("其他", 3.5), ("闭域问答", 2.6), ("抽取", 1.9)]
for i, (n, v) in enumerate(uc):
    y = 224 + i * 23
    P.append(text(944, y + 14, n, 13, anchor="end"))
    P.append(rect(954, y, v * 8.2, 17, PANEL2, MUTED, 1, 3))
    P.append(text(962 + v * 8.2, y + 14, f"{v}%", 12, weight=700))
P.append(text(1150, 330, ["生成 + 头脑风暴约 57%", "分类 + 问答约 18%"], 17, weight=700, lh=1.7))
P.append(text(1150, 398, ["传统 NLP 数据集偏爱后者，", "因为好自动打分；", "这也是 FLAN / T0 输给", "InstructGPT 的原因之一"], 14, fill=MUTED, lh=1.55))

y2 = 522
P.append(panel(60, y2, 480, 320, "prompt 从哪来、怎么清洗", 3))
P.append(text(84, y2 + 76, "冷启动：标注员自己写三类", 15, weight=700))
P.append(text(84, y2 + 104, ["Plain：随便想任务，保证多样", "Few-shot：一条指令 + 多组问答", "User-based：照 API 候补名单里的用途写"], 14, lh=1.6))
P.append(text(84, y2 + 190, "清洗", 15, weight=700))
P.append(text(84, y2 + 218, ["按长公共前缀去重；每个用户最多 200 条", "按用户 ID 切分训练 / 验证 / 测试", "训练集过滤个人信息（PII）", "超过 96% 是英文"], 14, lh=1.6))

P.append(panel(560, y2, 480, 320, "约 40 位标注员（Upwork 和 Scale AI）", 4))
P.append(text(584, y2 + 76, "筛选：四项测试", 15, weight=700))
P.append(text(584, y2 + 104, ["敏感内容判断、排序与研究者一致（软线 75%）", "敏感 prompt 的示范质量（软线 6/7 分）", "自评能识别哪些群体的敏感言论"], 14, lh=1.6))
P.append(text(584, y2 + 196, "标注员之间的一致率", 15, weight=700))
for i, (n, v, e) in enumerate([("训练标注员", 72.6, "1.5"), ("held-out 标注员", 77.3, "1.3")]):
    y = y2 + 214 + i * 40
    P.append(text(584, y + 19, n, 13))
    P.append(rect(700, y, 250, 26, PANEL, LINE, 1, 4))
    P.append(rect(700, y, 2.5 * v, 26, HF_L, HF, 1.2, 4))
    P.append(ctext(700 + 1.25 * v, y + 13, f"{v} ± {e}%", 13, fill=HF, weight=700))
P.append(text(584, y2 + 304, "也就是说，约四分之一的比较，人和人自己都不一致", 13, fill=MUTED))

P.append(panel(1060, y2, 480, 320, "训练和评测，优先级不一样", 5))
for i, (t, order, n) in enumerate([("收集训练数据时", "有用 优先", "高于真实和无害"), ("最终评测时", "真实、无害 优先", "因为“这才是我们真正在意的”")]):
    y = y2 + 62 + i * 92
    P.append(rect(1084, y, 432, 76, HF_LL, HF, 1.2, 10))
    P.append(text(1104, y + 30, t, 14, fill=MUTED))
    P.append(text(1496, y + 32, order, 18, fill=HF, weight=800, anchor="end"))
    P.append(text(1496, y + 60, n, 13, anchor="end"))
P.append(text(1084, y2 + 264, ["结果：模型多数时候会照做，哪怕请求有害；", "论文把这列为“或许是最大的局限”。"], 14, lh=1.6))
P.append(footer(2))
render("02-data-and-labelers", "".join(P))
