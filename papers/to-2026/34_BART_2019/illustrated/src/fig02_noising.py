"""02 · 五种噪声函数（§2.2、Figure 2）及其单独使用时的效果（Table 1）"""
from lib import *

P = []
P.append(header("五种噪声：同一篇文档，五种弄坏的方法",
                "原文 A B C . D E . 由两句话组成；示例沿用论文 Figure 2。右侧数字是 base 模型单独用这种噪声时的结果（Table 1）",
                2, "§2.2 噪声函数"))

y0 = 176
lw = 1100
ORIG = ["A", "B", "C", ".", "D", "E", "."]
rows = [
    ("Token Masking", "按 BERT：随机词 → [MASK]", ["A", "_", "C", ".", "_", "E", "."],
     "占位符暴露了缺词的位置和个数，模型只需猜“缺的是什么”", 90.4, 7.08, False),
    ("Token Deletion", "随机词直接删掉", ["A", "C", ".", "E", "."],
     "不留占位符：模型还要判断“哪里缺了词”", 90.4, 6.90, False),
    ("Text Infilling", "span 长度 ~ Poisson(λ=3)，整段换成一个 [M]", ["A", "_", ".", "D", "_", "E", "."],
     "B C 两个词只剩一个 [M]；D 与 E 之间插入的 [M] 代表长度 0。要学“缺了几个词”", 90.8, 6.61, True),
    ("Sentence Permutation", "按句号切句，随机打乱顺序", ["D", "E", ".", "A", "B", "C", "."],
     "词都在，只是句子顺序乱了：要恢复篇章顺序", 85.4, 10.93, False),
    ("Document Rotation", "随机挑一个词，从它开始旋转", ["C", ".", "D", "E", ".", "A", "B"],
     "词和相对顺序都在：只需找到真正的开头", 77.2, 17.14, False),
]
for i, (nm, sub, toks, expl, sq, xs, hl) in enumerate(rows):
    y = y0 + 8 + i * 134
    P.append(rect(60, y, lw, 122, ORANGE_LL if hl else "#FFFFFF", ORANGE if hl else LINE, 1.8 if hl else 1.2, 12))
    P.append(text(80, y + 36, nm, 18, weight=700, fill=ORANGE if hl else INK))
    P.append(text(80, y + 60, sub, 12, fill=MUTED))
    s, xe = token_strip(330, y + 18, ORIG, w=36, gap=4, size=14, color=MUTED)
    P.append(s)
    P.append(arrow(xe + 10, y + 37, xe + 46, y + 37, ORANGE, 2))
    s, _ = token_strip(xe + 56, y + 18, toks, w=36, gap=4, size=14)
    P.append(s)
    P.append(text(330, y + 92, expl, 14, fill=INK))
    bad = sq < 88
    vc = MUTED if bad else (ORANGE if hl else INK)
    P.append(text(1010, y + 50, f"{sq}", 20, weight=800, fill=vc))
    P.append(text(1072, y + 50, "SQuAD F1↑", 11, fill=MUTED))
    P.append(text(1010, y + 84, f"{xs:.2f}", 20, weight=800, fill=vc))
    P.append(text(1072, y + 84, "XSum PPL↓", 11, fill=MUTED))
    if bad:
        P.append(tag(80, y + 78, "单独使用很差", "#9CA3AF", size=12, h=22))

# ---------------- right ----------------
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(rect(rx, y0 + 8, rw, 250, ORANGE_LL, ORANGE, 1.6, 14))
P.append(text(rx + 20, y0 + 42, "BART-large 只用两种（§5.1）", 17, weight=700, fill=ORANGE))
P.append(text(rx + 20, y0 + 78, ["① **Text Infilling**：遮住每篇文档", "**30%** 的词，span 长 ~ Poisson(3)",
                                  "② **Sentence Permutation**：", "打乱**全部**句子",
                                  "", "五种噪声是比较对象，不是全用；", "Figure 2 注明它们可以组合。"], 14.5, lh=1.6))

P.append(rect(rx, y0 + 276, rw, 402, "#FFFFFF", LINE, 1.2, 14))
P.append(text(rx + 20, y0 + 310, "怎么读这五行", 17, weight=700))
P.append(text(rx + 20, y0 + 346, ["① 最后两行单独用都很差：词还在，",  "模型不必真正理解语义就能完成",
                                   "大部分重建。", "",
                                   "② Deletion 比 Masking 更适合生成：", "XSum PPL 7.08 → 6.90。", "",
                                   "③ Infilling 在 SQuAD 和 XSum 上", "都是五种里最好。", "",
                                   "④ 句子打乱单独很弱，但和 Infilling", "组合后 CNN/DM PPL 5.83 → 5.41", "（见第 04 页）。"],
                  13.8, lh=1.5))

P.append(footer(2))
render("02-noising-functions", "".join(P))
