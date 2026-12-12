"""04 · 源句倒序：时间距离弧线（T = 5，示意），最短距离 T+1 → 2、平均不变（自己算），论文给出的困惑度 / BLEU 变化"""
from lib import *

P = []
P.append(header("源句倒序：平均距离不变，最短距离从 T+1 变成 2",
                "蓝 = 源词；黑 = 译词；橙 = 倒序后最近的一对与论文给出的效果。弧线连接互为译文的 a_{i} 与 α_{i}（单调对齐，T = 5，示意）",
                4, "关键技巧 · §2 / §3.3 / §3.7 / §5"))

T = 5
ty = 172
rh = 180


def row(y0, title, order, note):
    out = [rect(60, y0, W - 120, rh, "#FFFFFF", LINE, 1.2, 12), text(84, y0 + 34, title, 17, weight=800)]
    seq = [("a", i) for i in order] + [("eos", 0)] + [("t", i) for i in range(1, T + 1)]
    step = 116
    x0 = (W - (len(seq) - 1) * step) / 2
    X = lambda k: x0 + k * step
    by = y0 + 128
    lags = []
    for i in range(1, T + 1):
        ks, kt = order.index(i), T + i
        lags.append(kt - ks)
        h = 10 + (kt - ks) * 7
        col = ORANGE if kt - ks == min(abs(T + j - order.index(j)) for j in range(1, T + 1)) and "倒序" in title else mix(INK, "#FFFFFF", 0.15 + 0.1 * i)
        out.append(path(f"M{X(ks)},{by - 4} Q{(X(ks) + X(kt)) / 2},{by - 4 - 2 * h} {X(kt)},{by - 4}", col, 2.2))
    for k, (kind, i) in enumerate(seq):
        if kind == "a":
            out.append(chip(X(k) - 34, by, 68, 36, f"a{i}", fill=BLUE_LL, stroke=BLUE, color=BLUE, size=16, weight=700))
        elif kind == "eos":
            out.append(chip(X(k) - 40, by, 80, 36, "<EOS>", fill=PANEL2, stroke=FAINT, color=MUTED, size=14, weight=700))
        else:
            out.append(chip(X(k) - 34, by, 68, 36, f"α{i}", fill="#FFFFFF", stroke=INK, color=INK, size=16, weight=700))
    out.append(text(W - 84, y0 + 34, f"距离 {', '.join(map(str, lags))} · 最短 {min(lags)} · 平均 {sum(lags) / T:g} · 最长 {max(lags)}",
                    15, weight=700, anchor="end", fill=ORANGE if "倒序" in title else INK))
    out.append(text(W - 84, y0 + 60, note, 13, fill=MUTED, anchor="end"))
    return "".join(out)


P.append(row(ty, "原顺序：a1 a2 a3 a4 a5", list(range(1, T + 1)), "每个词都要隔 T+1 = 6 步才轮到它的译文：一开始就要跨很长的距离"))
P.append(row(ty + rh + 14, "倒序：a5 a4 a3 a2 a1（目标句不倒）", list(range(T, 0, -1)), "a1 紧挨着 α1（距离 2）：开头的几个词先“接上线”，后面的词仍然隔得远"))

by = ty + 2 * rh + 30
bh = H - 50 - by
c1w, c2w = 470, 520
c3w = W - 120 - c1w - c2w - 40

# --- panel 1: lag table (self-computed) ---
x = 60
P.append(rect(x, by, c1w, bh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(x + 22, by + 32, "① 时间距离（自己算）", 16.5, weight=800))
P.append(text(x + 22, by + 54, "源句占位置 1…T，第 i 个译词在位置 T+1+i", 12.5, fill=MUTED))
hdr = ["T", "原顺序 最短/平均", "倒序 最短/平均/最长"]
cols = [x + 30, x + 110, x + 290]
for c, h in zip(cols, hdr):
    P.append(text(c, by + 86, h, 13, weight=700, fill=MUTED))
for k, Tn in enumerate((5, 10, 30)):
    yy = by + 116 + k * 30
    P.append(text(cols[0], yy, str(Tn), 14.5, weight=700, family=MONO))
    P.append(text(cols[1], yy, f"{Tn + 1} / {Tn + 1}", 14.5, family=MONO))
    P.append(text(cols[2], yy, f"2 / {Tn + 1} / {2 * Tn}", 14.5, family=MONO, fill=ORANGE, weight=700))
P.append(text(x + 22, by + 216, ["论文的说法：对应词的平均距离不变，但开头几个词", "离得很近，“minimal time lag” 大大缩短"], 13, lh=1.5))

# --- panel 2: paper numbers ---
x = 60 + c1w + 20
P.append(rect(x, by, c2w, bh, ORANGE_LL, ORANGE, 1.3, 12))
P.append(text(x + 22, by + 32, "② 论文给出的效果（单个 LSTM）", 16.5, weight=800, fill=ORANGE))
stats = [("困惑度", "5.8", "4.7", "§3.3，测试集"), ("BLEU（解码后）", "25.9", "30.6", "§3.3"),
         ("BLEU，beam 12", "26.17", "30.59", "表 1")]
for k, (n, a, b, src) in enumerate(stats):
    yy = by + 78 + k * 50
    P.append(text(x + 22, yy, n, 14.5, weight=700))
    P.append(text(x + 200, yy, a, 20, weight=800, fill=MUTED))
    P.append(arrow(x + 262, yy - 7, x + 300, yy - 7, ORANGE, 2))
    P.append(text(x + 310, yy, b, 20, weight=800, fill=ORANGE))
    P.append(text(x + c2w - 22, yy, src, 12.5, fill=MUTED, anchor="end"))
P.append(text(x + 22, by + 230, "长句也受益：倒序训练的 LSTM 在长句上好得多（§3.3、§3.7）", 13, weight=600))

# --- panel 3: explanation + caveats ---
x = 60 + c1w + c2w + 40
P.append(rect(x, by, c3w, bh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(x + 22, by + 32, "③ 为什么有效：论文的猜测", 16.5, weight=800))
P.append(text(x + 22, by + 60, ["“we do not have a complete explanation”（§3.3）",
                                "· 短程依赖多了，反向传播更容易“建立联系”",
                                "· 原以为只有译文开头更自信、后半更差，",
                                "　结果长句反而更好 → 可能记忆利用得更好",
                                "· 结论（§5）：要找短程依赖最多的编码方式；",
                                "　倒序后普通 RNN 也许也能训（未做实验）"], 13, lh=1.55))

P.append(footer(4))
render("04-source-reversal", "".join(P))
