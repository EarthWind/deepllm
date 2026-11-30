"""03 · 奖励模型：K 个回答的排序 → C(K,2) 个比较 → 标量分数（Section 3.5, Eq.1, Appendix C.2）"""
from lib import *

P = []
P.append(header("奖励模型：把“哪个更好”变成一个分数",
                "打绝对分难以校准，排名次容易；K 个回答的一次排序，等于 K(K−1)/2 次两两比较（Section 3.5, Eq. 1, Appendix C.2）", 3, "奖励模型"))
P.append(legend(W - 60, 62, ("hf", "base")))

P.append(panel(60, 172, 900, 370, "一次排序怎么用（K = 4 的示意）", 1))
P.append(rect(84, 226, 150, 260, PANEL, MUTED, 1.2, 10))
P.append(ctext(159, 256, "同一条 prompt", 15, weight=700))
names, rs = ["D", "C", "A", "B"], ["2.0", "1.0", "0.0", "−1.0"]
P.append(ctext(159, 282, "4 个回答", 13, fill=MUTED))
for i, n in enumerate(["A", "B", "C", "D"]):
    P.append(box(110, 302 + i * 44, 98, 34, f"回答 {n}", 14, "#FFFFFF", MUTED, 1.2, 6))
P.append(arrow(238, 356, 292, 356, HF, 2))
P.append(ctext(265, 334, "排序", 14, fill=HF, weight=700))
P.append(rect(298, 226, 130, 260, HF_LL, HF, 1.4, 10))
P.append(ctext(363, 256, "好 → 坏", 15, fill=HF, weight=700))
for i, n in enumerate(names):
    P.append(box(318, 280 + i * 50, 90, 36, n, 17, "#FFFFFF", HF, 1.4, 6, color=HF))
P.append(arrow(432, 356, 484, 356, HF, 2))
P.append(ctext(458, 334, "拆开", 14, fill=HF, weight=700))
P.append(text(496, 250, "6 个比较", 15, weight=700, fill=HF))
pairs = ["D > C", "D > A", "D > B", "C > A", "C > B", "A > B"]
for i, s in enumerate(pairs):
    P.append(box(494 + (i % 2) * 92, 270 + (i // 2) * 52, 84, 40, s, 15, HF_LL, HF, 1.2, 6, color=HF))
P.append(text(494, 456, ["K = 9 时有 36 个", "并列的对丢弃"], 13, fill=MUTED, lh=1.5))
P.append(arrow(682, 356, 722, 356, HF, 2))
P.append(rect(728, 226, 208, 260, "#FFFFFF", HF, 2, 10))
P.append(ctext(832, 254, "奖励模型（6B）", 16, fill=HF, weight=800))
P.append(ctext(832, 284, ["GPT-3 结构，去掉词表输出层", "换成一个标量"], 12, fill=MUTED))
for i, (n, r) in enumerate(zip(names, rs)):
    y = 312 + i * 40
    P.append(text(752, y + 18, f"r(x, {n})", 14, weight=600))
    P.append(line(846, y + 13, 846, y + 13, LINE))
    v = float(r.replace("−", "-"))
    P.append(rect(850 if v >= 0 else 850 + v * 22, y + 2, max(abs(v) * 22, 2), 22, HF_L, HF, 1, 3))
    P.append(text(922, y + 18, r, 13, weight=700, anchor="end"))
P.append(text(84, 522, "分数只为示意：模型只学“差值”，不学绝对高低", 13, fill=MUTED))

P.append(panel(980, 172, 560, 370, "损失函数（Eq. 1）", 2))
P.append(rect(1004, 224, 512, 72, PANEL, LINE, 1, 8))
P.append(ctext(1260, 260, "loss = − E [ log σ( r(x, y_{w}) − r(x, y_{l}) ) ]", 20, family=MATH))
P.append(text(1004, 326, "y_{w} 是更受偏好的回答，y_{l} 是另一个；对每条 prompt 的全部对取平均", 13, fill=MUTED))
P.append(text(1004, 360, "分差 r(y_{w}) − r(y_{l})", 14, weight=700))
P.append(text(1260, 360, "预测“前者更好”的概率 σ", 14, weight=700))
for i, (d, p) in enumerate([("0", 50.0), ("1", 73.1), ("2", 88.1)]):
    y = 374 + i * 32
    P.append(text(1030, y + 18, d, 15, weight=700))
    P.append(rect(1260, y, 180, 23, PANEL, LINE, 1, 4))
    P.append(rect(1260, y, 1.8 * p, 23, HF_L, HF, 1, 4))
    P.append(text(1452, y + 18, f"{p}%", 13, weight=700))
P.append(text(1004, 500, ["所有分数加同一个常数，损失不变；", "所以进入 RL 前加偏置，让人工示范的平均分为 0"], 13, fill=MUTED, lh=1.6))

y2 = 562
P.append(panel(60, y2, 720, 280, "关键技巧：同一条 prompt 的比较要放在一起", 3))
for i, (t, col, fill, ls) in enumerate([
    ("打散成独立样本", MUTED, PANEL2, ["同一个回答最多参与 K−1 次", "独立的梯度更新", "要 C(K,2) 次前向", "一个 epoch 就过拟合"]),
    ("整条 prompt 当一个 batch 元素", HF, HF_LL, ["每个回答只前向 1 次，共 K 次", "再用 K 个分数组成全部比较", "算得更省", "不再过拟合，验证准确率明显提高"])]):
    x = 84 + i * 344
    P.append(rect(x, y2 + 56, 328, 200, fill, col, 1.4, 10))
    P.append(text(x + 18, y2 + 88, t, 16, weight=800, fill=INK if col == MUTED else HF))
    P.append(text(x + 18, y2 + 124, ["· " + s for s in ls], 14, lh=1.9))

P.append(panel(800, y2, 740, 280, "它学得怎么样、学到的是什么", 4))
for i, (n, v, e) in enumerate([("预测训练组标注员的偏好", 72.4, "0.4"), ("预测没见过的标注员组", 69.6, "0.9")]):
    y = y2 + 60 + i * 42
    P.append(text(824, y + 20, n, 14))
    P.append(rect(1020, y, 400, 28, PANEL, LINE, 1, 4))
    P.append(rect(1020, y, 4 * v, 28, HF_L, HF, 1.2, 4))
    P.append(ctext(1020 + 2 * v, y + 14, f"{v} ± {e}%", 13, fill=HF, weight=700))
P.append(line(1020 + 4 * 72.6, y2 + 54, 1020 + 4 * 72.6, y2 + 134, INK, 1.4, dash="4 3"))
P.append(text(1020 + 4 * 72.6, y2 + 152, "标注员彼此一致率 72.6%", 12, anchor="middle"))
P.append(text(824, y2 + 182, ["5 组交叉验证：换一批人，准确率只降约 3 个点，说明没有只记住个别人。",
                             "但它学到的是“这批人、按这份规范的偏好”，不是客观真理；",
                             "多数比较只由 1 个人标（出于成本），分歧会被平均掉。"], 14, lh=1.75))
P.append(footer(3))
render("03-reward-model", "".join(P))
