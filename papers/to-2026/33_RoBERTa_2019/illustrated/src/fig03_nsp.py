"""03 · 输入格式与 NSP（§4.2，Table 2）"""
from lib import *

P = []
P.append(header("输入格式与 NSP：去掉“下一句预测”不掉分，反而略涨",
                "四种输入构造对比；全部是 BERT_{BASE}、书 + 维基、1M 步、批量 256（§4.2，Table 2）",
                3, "§4.2 输入格式与 NSP"))

y0 = 176
lw = 860
P.append(rect(60, y0, lw, 560, "#FFFFFF", LINE, 1.4, 14))
P.append(text(84, y0 + 36, "一条输入里装什么（最长 512 token，示意）", 18, weight=700))
leg = [("文档 1 的句子", BLUE_L, BLUE), ("文档 2 的句子", ORANGE_L, ORANGE), ("填充/空位", "#F3F4F6", LINE)]
lgx = 84
for nm, f, s_ in leg:
    P.append(rect(lgx, y0 + 52, 18, 14, f, s_, 1.2, 3))
    P.append(text(lgx + 26, y0 + 64, nm, 12.5))
    lgx += estimate_width(nm, 12.5) + 56

bx, bw = 84, 560
X = lambda t: bx + bw * t / 512


def seq(y, pieces):
    out = [rect(bx, y, bw, 40, "#F3F4F6", "none", 0, 6)]
    for a, b_, kind, lab in pieces:
        if kind == "sep":
            out.append(rect(X(a) - 2, y - 4, 6, 48, INK, "none", 0, 2))
            continue
        f, s_ = (BLUE_L, BLUE) if kind == 1 else (ORANGE_L, ORANGE)
        out.append(rect(X(a) + 1, y + 2, X(b_) - X(a) - 2, 36, f, s_, 1.2, 5))
        if lab:
            out.append(ctext((X(a) + X(b_)) / 2, y + 20, lab, 12, fill=s_, weight=600))
    return "".join(out)


fmts = [("SEGMENT-PAIR + NSP", "BERT 原版：两段（可含多句），总长 < 512；50% 段 B 换成别的文档",
         [(0, 250, 1, "段 A"), (250, 250, "sep", ""), (250, 470, 2, "段 B（50% 来自别处）")], True, MUTED),
        ("SENTENCE-PAIR + NSP", "两段各只有一句，远短于 512；为对齐 token 数调大批量",
         [(0, 60, 1, "句 A"), (60, 60, "sep", ""), (60, 118, 2, "句 B")], True, MUTED),
        ("FULL-SENTENCES", "连续整句塞满 512，可跨文档，文档间插分隔符",
         [(0, 360, 1, "文档 1 的连续句子"), (360, 360, "sep", ""), (360, 512, 2, "文档 2 开头")], False, ORANGE),
        ("DOC-SENTENCES", "同上，但不跨文档；结尾处序列变短，靠动态调大批量补齐",
         [(0, 430, 1, "文档 1 的连续句子"), ], False, ORANGE)]
for i, (nm, desc, pieces, nsp, col) in enumerate(fmts):
    y = y0 + 96 + i * 112
    P.append(text(84, y + 4, nm, 15.5, weight=700, fill=col if not nsp else INK))
    P.append(text(84, y + 26, desc, 12.5, fill=MUTED))
    P.append(seq(y + 40, pieces))
    if nsp:
        P.append(rect(bx + bw + 24, y + 40, 150, 40, "#F3F4F6", MUTED, 1.2, 8))
        P.append(ctext(bx + bw + 99, y + 60, "+ NSP 损失", 14, fill=MUTED, weight=700))
    else:
        P.append(rect(bx + bw + 24, y + 40, 150, 40, ORANGE_LL, ORANGE, 1.2, 8, dash="5 4"))
        P.append(ctext(bx + bw + 99, y + 60, "只用 MLM", 14, fill=ORANGE, weight=700))
P.append(text(bx, y0 + 545, "0", 11, fill=FAINT))
P.append(text(bx + bw, y0 + 545, "512", 11, fill=FAINT, anchor="end"))

# ---------------- right: Table 2 ----------------
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(rect(rx, y0, rw, 560, BLUE_LL, BLUE, 1.5, 14))
P.append(text(rx + 22, y0 + 36, "结果（Table 2，开发集）", 18, weight=700, fill=BLUE))
P.append(text(rx + 22, y0 + 60, "SQuAD 为 F1（1.1 / 2.0），其余为准确率；5 个种子中位数", 12.5, fill=MUTED))
cols = [rx + 22, rx + 236, rx + 372, rx + 452, rx + 532]
for c, h in zip(cols, ["", "SQuAD 1.1/2.0", "MNLI-m", "SST-2", "RACE"]):
    P.append(text(c, y0 + 98, h, 13, weight=700))
rows = [("有 NSP", None),
        ("SEGMENT-PAIR", ["90.4/78.7", "84.0", "92.9", "64.2"]),
        ("SENTENCE-PAIR", ["88.7/76.2", "82.9", "92.1", "63.0"]),
        ("无 NSP", None),
        ("FULL-SENTENCES", ["90.4/79.1", "84.7", "92.5", "64.8"]),
        ("DOC-SENTENCES", ["90.6/79.7", "84.7", "92.7", "65.6"]),
        ("参照", None),
        ("BERT_{BASE}", ["88.5/76.3", "84.3", "92.8", "64.3"]),
        ("XLNet_{BASE}（K=7）", ["–/81.3", "85.8", "92.7", "66.1"])]
y = y0 + 112
for nm, vals in rows:
    if vals is None:
        P.append(text(rx + 22, y + 22, nm, 12.5, fill=MUTED, weight=700))
        y += 30
        continue
    hi = nm in ("FULL-SENTENCES", "DOC-SENTENCES")
    lowv = nm == "SENTENCE-PAIR"
    P.append(rect(rx + 12, y, rw - 24, 40, ORANGE_LL if hi else "#FFFFFF", "none", 0, 7))
    P.append(text(cols[0], y + 26, nm, 13.5, weight=700, fill=ORANGE if hi else INK))
    for c, v in zip(cols[1:], vals):
        P.append(text(c, y + 26, v, 14.5, weight=700 if hi else 400, fill=ORANGE if hi else (MUTED if lowv else INK)))
    y += 46
P.append(text(rx + 22, y0 + 540, "BERT_{BASE}、XLNet_{BASE} 数值取自 XLNet 论文。", 12, fill=MUTED))

# ---------------- bottom findings ----------------
cy = 754
fw = (W - 120 - 40) / 3
finds = [("① 单句输入明显更差", "SENTENCE-PAIR 比 SEGMENT-PAIR 低 0.8–2.5 分：", "作者认为模型学不到长距离依赖。"),
         ("② 去掉 NSP 持平或略好", "与 BERT 原文结论相反；作者推测原文去 NSP 时", "仍保留了段对输入格式。"),
         ("③ 选 FULL-SENTENCES", "DOC-SENTENCES 略好，但批量大小会变；", "为方便与其他工作比较，后续用 FULL-SENTENCES。")]
for i, (a, b_, c_) in enumerate(finds):
    x = 60 + i * (fw + 20)
    P.append(rect(x, cy, fw, 100, PANEL, LINE, 1.2, 12))
    P.append(text(x + 20, cy + 32, a, 16, weight=700, fill=ORANGE if i else INK))
    P.append(text(x + 20, cy + 60, [b_, c_], 13.5, lh=1.5))

P.append(footer(3))
render("03-input-format-nsp", "".join(P))
