"""02 · 数据：从 Common Crawl 迭代挖掘 120B 数学网页（§2.1、图 2、表 1）"""
from lib import *

P = []
P.append(header("数据：用 fastText 从 Common Crawl 迭代挖数学网页，4 轮得到 120B token",
                "§2.1，论文图 2 的四步循环。分类器负责召回，域名与 URL 路径负责补漏，补到的网页再当正例重训。蓝 = DeepSeekMath Corpus；灰 = 其他语料",
                2, "数据 · §2.1–2.2"))

ty = 176
lw = 900
P.append(card(60, ty, lw, 470, "迭代流水线（图 2）", "种子语料 → 分类器 → 召回 → 找数学域名 → 人工标 URL → 扩充种子 → 重训"))
# loop of 4 steps (2x2 grid)
L, R_ = 90, 430
T1, T2 = ty + 100, ty + 290
bw, bh = 260, 120
steps = [
    (L, T1, "1  训练 fastText", ["正例：OpenWebMath 随机 50 万页", "负例：Common Crawl 随机 50 万页", "dim 256 · lr 0.1 · n-gram 3 · 3 轮"]),
    (R_, T1, "2  召回数学网页", ["在去重后的 40B 个 HTML 页上打分", "按分数排序只留头部", "第 1 轮留 top 40B token"]),
    (R_, T2, "3  找数学相关域名", ["同一 base URL 视为一个域名", "第 1 轮收录比例 > 10% 的域名", "例：mathoverflow.net"]),
    (L, T2, "4  人工标 URL 路径", ["在这些域名里标出数学路径", "例：mathoverflow.net/questions", "路径下未收录的网页 → 加入种子"]),
]
for (x, y, t, lines) in steps:
    P.append(rect(x, y, bw, bh, BLUE_LL, BLUE, 1.5, 10))
    P.append(text(x + 16, y + 28, t, 16, weight=800, fill=BLUE))
    P.append(text(x + 16, y + 56, lines, 13, lh=1.5))
P.append(arrow(L + bw + 4, T1 + 60, R_ - 4, T1 + 60, BLUE, 2))
P.append(arrow(R_ + bw / 2, T1 + bh + 4, R_ + bw / 2, T2 - 4, BLUE, 2))
P.append(arrow(R_ - 4, T2 + 60, L + bw + 4, T2 + 60, BLUE, 2))
P.append(arrow(L + bw / 2, T2 - 4, L + bw / 2, T1 + bh + 4, BLUE, 2))
P.append(ctext((L + bw + R_) / 2, (T1 + bh + T2) / 2, "重复 4 轮", 14, fill=BLUE, weight=800))
cy = (T1 + T2 + bh) / 2
# side outputs
ox = R_ + bw + 70
P.append(rect(ox - 20, cy - 130, 150, 290, "#FFFFFF", BLUE, 1.6, 10))
P.append(ctext(ox + 55, cy - 98, "最终语料", 15, weight=800, fill=BLUE))
P.append(ctext(ox + 55, cy - 50, "35.5M", 26, weight=800, fill=BLUE))
P.append(ctext(ox + 55, cy - 24, "网页", 13, fill=MUTED))
P.append(ctext(ox + 55, cy + 22, "120B", 26, weight=800, fill=BLUE))
P.append(ctext(ox + 55, cy + 48, "token", 13, fill=MUTED))
P.append(ctext(ox + 55, cy + 110, ["第 4 轮约 98%", "已在第 3 轮收录", "→ 停止"], 12.5, fill=INK, weight=600))
P.append(arrow(R_ + bw + 4, cy, ox - 24, cy, BLUE, 2))
P.append(text(84, ty + 450, "种子 → 召回 → 补漏 → 新种子：人只标“域名下哪些路径是数学”，一次判断能覆盖一整片网页", 13.5, weight=600))

# right: decontamination
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(card(rx, ty, rw, 470, "去污染：删掉含评测题的文本", "§2.1 末"))
P.append(text(rx + 20, ty + 100, wrap("对照的评测：英文 GSM8K、MATH；中文 CMATH、AGIEval。", rw - 40, 14), 14, lh=1.5))
rules = [("≥ 10-gram", "训练文本中任一 10-gram 与评测文本的子串完全相同 → 删掉这段文本"),
         ("3–9 gram", "评测文本不足 10-gram 但至少 3-gram → 用精确匹配过滤")]
for i, (a, b) in enumerate(rules):
    y = ty + 140 + i * 110
    P.append(rect(rx + 20, y, rw - 40, 96, PANEL, LINE, 1.2, 10))
    P.append(text(rx + 36, y + 30, a, 17, weight=800, family=MONO))
    P.append(text(rx + 36, y + 56, wrap(b, rw - 72, 13.5), 13.5, lh=1.45))
P.append(rect(rx + 20, ty + 370, rw - 40, 84, "#FFFFFF", LINE, 1.2, 10, dash="5 4"))
P.append(text(rx + 36, ty + 398, wrap("只抓原文复制。改写、翻译、换数字的题目抓不到，所以这只能说明“做了精确匹配去污染”，不等于零泄漏。", rw - 72, 13), 13, fill=MUTED, lh=1.45))

# bottom: table 1
by = ty + 490
bh2 = H - 50 - by
P.append(rect(60, by, W - 120, bh2, "#FFFFFF", LINE, 1.2, 12))
P.append(text(84, by + 30, "语料质量怎么验证（表 1）：同一个 DeepSeek-LLM 1.3B、各训 150B token，只换数学语料，少样本 CoT", 16, weight=800))
rows = [("不做数学训练", "—", 2.9, 3.0, 12.3, FAINT), ("MathPile", "8.9B", 2.7, 3.3, 1.2, FAINT),
        ("OpenWebMath", "13.6B", 11.5, 8.9, 16.8, FAINT), ("Proof-Pile-2", "51.9B", 14.3, 11.2, 19.9, FAINT),
        ("DeepSeekMath Corpus", "120.2B", 23.8, 13.6, 41.5, BLUE)]
heads = [("GSM8K", 0, 30), ("MATH", 1, 30), ("CMATH", 2, 50)]
gx = [420, 800, 1180]
for j, (h, _, mx) in enumerate(heads):
    P.append(text(gx[j], by + 54, f"{h}（%）", 14, weight=700))
for i, r in enumerate(rows):
    y = by + 64 + i * 22
    best = r[5] == BLUE
    P.append(text(84, y + 15, r[0], 13.5, weight=700 if best else 400, fill=BLUE if best else INK))
    P.append(text(330, y + 15, r[1], 13, fill=MUTED, anchor="end"))
    for j, (h, k, mx) in enumerate(heads):
        v = r[2 + k]
        P.append(hbar(gx[j], y + 3, 300, 16, v / mx, BLUE if best else FAINT, f"{v}", 12.5, lcolor=BLUE if best else MUTED))
P.append(text(W - 84, by + 54, "规模 = 语料本身大小", 12.5, fill=MUTED, anchor="end"))

P.append(footer(2))
render("02-data-pipeline", "".join(P))
