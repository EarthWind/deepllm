"""03 · Masked LM：为什么普通 LM 不能双向、15% 选位与 80/10/10、Table 8 的掩码消融"""
from lib import *

P = []
P.append(header("Masked LM：先遮住，再猜回来，于是可以放心看两边",
                "随机选 15% 的 WordPiece 位置，只在这些位置上算交叉熵（Section 3.1，附录 A.1、C.2）",
                3, "预训练任务 1"))

y0, ph = 176, 500
pw = [450, 470, 520]
xs = [60, 60 + pw[0] + 20, 60 + pw[0] + pw[1] + 40]

# ---------------- ① why not a bidirectional LM ----------------
x = xs[0]
P.append(rect(x, y0, pw[0], ph, PANEL, LINE, 1.4, 14))
P.append(text(x + 22, y0 + 36, "① 双向 + 普通 LM = 抄答案", 19, weight=700))
P.append(text(x + 22, y0 + 60, "目标是预测第 3 个词 is；如果输入里还留着它：", 13, fill=MUTED))
cols = [x + 75, x + 175, x + 275, x + 375]
inp = ["my", "dog", "is", "hairy"]
ly_in, ly1, ly2 = y0 + 330, y0 + 230, y0 + 130
for i, cx in enumerate(cols):
    tgt = i == 2
    P.append(chip(cx - 40, ly_in, 80, 32, inp[i], fill=ORANGE_LL if tgt else "#FFFFFF",
                  stroke=ORANGE if tgt else LINE, color=ORANGE if tgt else INK, size=14, weight=700 if tgt else 400))
    P.append(box(cx - 36, ly1, 72, 40, "层 1", 13, fill=BLUE_LL, stroke=BLUE, color=BLUE))
    P.append(box(cx - 36, ly2, 72, 40, "层 2", 13, fill=BLUE_LL if i != 2 else BLUE_L, stroke=BLUE, color=BLUE))
    # faint full connectivity
    for j, cx2 in enumerate(cols):
        P.append(line(cx2, ly_in, cx, ly1 + 40, LINE, 1))
        P.append(line(cx2, ly1, cx, ly2 + 40, LINE, 1))
# leak path: input is -> layer1 @ dog -> layer2 @ is
P.append(path(f"M{cols[2]},{ly_in} L{cols[1]},{ly1 + 40}", ORANGE, 2.6))
P.append(path(f"M{cols[1]},{ly1} L{cols[2]},{ly2 + 40}", ORANGE, 2.6, arrow=True))
P.append(text(cols[2], ly2 - 14, "预测 is", 13, fill=ORANGE, weight=700, anchor="middle"))
P.append(text(x + 22, y0 + 404, ["第 1 层的 dog 已经看过 is，第 2 层的 is 再看 dog，", "答案就从旁边“绕”回来了：模型学不到东西。",
                                  "所以 GPT 只能单向，ELMo 只能两个单向拼接。"], 13.5, lh=1.6))
P.append(text(x + 22, y0 + 486, "解决：把要猜的词从输入里拿掉（遮住）。", 14, weight=700, fill=ORANGE))

# ---------------- ② 15% and 80/10/10 ----------------
x = xs[1]
P.append(rect(x, y0, pw[1], ph, ORANGE_LL, ORANGE, 1.5, 14))
P.append(text(x + 22, y0 + 36, "② 选 15%，再按 80 / 10 / 10 处理", 19, weight=700, fill=ORANGE))
P.append(text(x + 22, y0 + 60, "附录 A.1 的例子：句子 my dog is hairy，选中了 hairy", 13, fill=MUTED))
opts = [("80%", "换成 [MASK]", "my dog is [MASK]", ORANGE, ORANGE_L),
        ("10%", "换成随机词", "my dog is apple", INK, "#FFFFFF"),
        ("10%", "保持不变", "my dog is hairy", BLUE, BLUE_LL)]
for i, (pct, how, ex, col, fill) in enumerate(opts):
    y = y0 + 84 + i * 82
    P.append(rect(x + 22, y, pw[1] - 44, 68, fill, col, 1.4, 10))
    P.append(text(x + 40, y + 42, pct, 26, weight=800, fill=col))
    P.append(text(x + 120, y + 28, how, 15, weight=700))
    P.append(text(x + 120, y + 52, ex, 14, family=MONO, fill=INK))
P.append(text(x + 22, y0 + 350, "三种情况的标签都是原词 hairy，损失只算被选中的位置：", 13.5, weight=600))
P.append(rect(x + 22, y0 + 364, pw[1] - 44, 44, "#FFFFFF", ORANGE, 1.2, 8))
P.append(ctext(x + pw[1] / 2, y0 + 386, "L_{MLM} = − Σ_{i ∈ 选中} log p( x_{i} | 被改过的整句 )", 16, fill=ORANGE, weight=700, family=MATH))
P.append(text(x + 22, y0 + 436, ["为什么不全换成 [MASK]？微调时输入里没有 [MASK]，", "全换会造成预训练与微调不一致。模型也不知道哪些词被",
                                  "换过，只能为每个位置都保留好的上下文表示。"], 13, lh=1.55))

# ---------------- ③ Table 8 ----------------
x = xs[2]
P.append(rect(x, y0, pw[2], ph, "#FFFFFF", LINE, 1.4, 14))
P.append(text(x + 22, y0 + 36, "③ 换别的比例会怎样（Table 8）", 19, weight=700))
hdr = ["MASK", "SAME", "RND", "MNLI", "NER 微调", "NER 特征"]
rows = [("80%", "10%", "10%", "84.2", "95.4", "94.9"),
        ("100%", "0%", "0%", "84.3", "94.9", "94.0"),
        ("80%", "0%", "20%", "84.1", "95.2", "94.6"),
        ("80%", "20%", "0%", "84.4", "95.2", "94.7"),
        ("0%", "20%", "80%", "83.7", "94.8", "94.6"),
        ("0%", "0%", "100%", "83.6", "94.9", "94.6")]
cx0 = [x + 28, x + 98, x + 168, x + 250, x + 330, x + 425]
ty = y0 + 72
P.append(rect(x + 20, ty, pw[2] - 40, 34, PANEL2, "none", 0, 6))
for j, h in enumerate(hdr):
    P.append(text(cx0[j] + 4, ty + 23, h, 13, weight=700, fill=ORANGE if j < 3 else INK))
for i, r in enumerate(rows):
    y = ty + 40 + i * 40
    if i == 0:
        P.append(rect(x + 20, y, pw[2] - 40, 36, BLUE_LL, BLUE, 1.4, 6))
    if i == 1:
        P.append(rect(cx0[5] - 6, y + 2, 72, 32, ORANGE_LL, ORANGE, 1.2, 6))
    for j, v in enumerate(r):
        P.append(text(cx0[j] + 4, y + 24, v, 14, weight=700 if i == 0 else 400,
                      fill=BLUE if i == 0 else (ORANGE if (i == 1 and j == 5) else INK)))
P.append(text(x + 22, ty + 40 + 6 * 40 + 6, "BASE · Dev；蓝 = BERT 实际采用；NER 特征 = 冻结 BERT、拼最后 4 层", 12, fill=MUTED))
P.append(text(x + 22, y0 + 418, ["微调对比例很不敏感：MNLI 只差 0.8 以内。", "但只用 [MASK] 时，冻结特征的 NER 掉到 94.0，",
                                  "正是“[MASK] 微调时不出现”的错配；只用随机词也明显更差。"], 13.5, lh=1.6))

# ---------------- bottom: cost ----------------
cy = 700
P.append(rect(60, cy, W - 120, 150, PANEL, LINE, 1.2, 12))
P.append(text(84, cy + 36, "代价与回报：每批只有 15% 的词提供监督信号", 17, weight=700))
facts = [("15% × 80% = 12%", "的位置看到的是 [MASK]"),
         ("15% × 10% = 1.5%", "的位置被换成随机词，不影响语言理解"),
         ("收敛稍慢", "MLM 比从左到右 LM 慢一点，但准确率几乎立刻反超"),
         ("训得越久越好", "100 万步比 50 万步，MNLI 再高约 1.0（附录 C.1）")]
fw = (W - 168) / 4
for i, (a, b_) in enumerate(facts):
    fx = 84 + i * fw
    P.append(text(fx, cy + 82, a, 18, weight=800, fill=ORANGE if i < 2 else BLUE))
    words, lines, cur = b_, [], ""
    for ch in words:
        cur += ch
        if estimate_width(cur, 13) > fw - 30:
            lines.append(cur[:-1]); cur = ch
    lines.append(cur)
    P.append(text(fx, cy + 110, lines, 13, fill=INK, lh=1.5))

P.append(footer(3))
render("03-masked-lm", "".join(P))
