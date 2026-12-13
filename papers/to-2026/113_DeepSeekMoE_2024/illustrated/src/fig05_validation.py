"""05 · 2B 验证实验：表 1（与其他 MoE 比）、表 2（与更大的 GShard、Dense×16 比）、附录表 10"""
from lib import *

P = []
P.append(header("2B 验证：同参数同计算，DeepSeekMoE 追平 1.5 倍的 GShard",
                "§4。9 层、hidden 1280、100B token、8K 词表；所有模型同语料同超参。橙 = DeepSeekMoE；灰 = 基线。Pile loss 越低越好",
                5, "实验 · §4.1–§4.3"))

ty = 172
lw = 700
# ---------- left: table 1 ----------
P.append(card(60, ty, lw, 410, "表 1：与 Dense 和其他 MoE 架构比", "MoE 模型总参数都是 2.0B；括号内为激活参数 / 每 2K token 的 FLOPs"))
rows = [("Dense", "0.2B / 2.9T", 2.060, FAINT), ("Hash Layer（top-1 哈希）", "0.2B / 2.9T", 1.932, FAINT),
        ("Switch（top-1）", "0.2B / 2.9T", 1.881, FAINT), ("GShard（top-2）", "0.3B / 4.3T", 1.867, MUTED),
        ("DeepSeekMoE（1 + 63 选 7）", "0.3B / 4.3T", 1.808, ORANGE)]
for k, (n, sub, v, col) in enumerate(rows):
    y = ty + 84 + k * 48
    P.append(text(84, y + 16, n, 14.5, weight=800 if col == ORANGE else 600))
    P.append(text(84, y + 36, sub, 12, fill=MUTED))
    frac = (v - 1.7) / (2.1 - 1.7)
    P.append(hbar(330, y + 6, 300, 26, frac, col, f"{v:.3f}", 14.5, lcolor=col if col != FAINT else MUTED))
P.append(text(330, ty + 340, "横轴从 1.70 起", 12, fill=FAINT))
P.append(text(84, ty + 372, "GShard → DeepSeekMoE：HellaSwag 50.5 → 54.8，TriviaQA 10.2 → 16.6，NQ 3.2 → 5.7", 13.5, weight=600))
P.append(text(84, ty + 394, "论文的读法：同总参、同激活参数下，对 GShard 有“压倒性”优势", 12.5, fill=MUTED))

# ---------- right: table 2 ----------
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(card(rx, ty, rw, 410, "表 2：和“更贵”的模型比，看它离上界多近", "专家参数 / 激活专家参数 / 每 2K token FLOPs / Pile loss", accent=ORANGE))
hdr = [("", 0), ("GShard×1.5", 230), ("Dense×16", 390), ("DeepSeekMoE", 550)]
hy = ty + 96
for n, dx in hdr[1:]:
    P.append(text(rx + dx, hy, n, 14.5, weight=800, fill=ORANGE if n == "DeepSeekMoE" else INK))
P.append(line(rx + 20, hy + 10, rx + rw - 20, hy + 10, LINE, 1.2))
trs = [("专家结构", "0 + 16 选 2", "16 + 0（全激活）", "1 + 63 选 7"),
       ("专家大小", "1.5 × FFN", "1 × FFN", "0.25 × FFN"),
       ("专家总参数", "2.83B", "1.89B", "1.89B"),
       ("激活专家参数", "0.35B", "1.89B", "0.24B"),
       ("FLOPs / 2K token", "5.8T", "24.6T", "4.3T"),
       ("Pile loss", "1.808", "1.806", "1.808")]
for k, r in enumerate(trs):
    y = hy + 42 + k * 36
    if k % 2 == 0:
        P.append(rect(rx + 14, y - 24, rw - 28, 34, PANEL, "none", 0, 6))
    P.append(text(rx + 24, y, r[0], 14, weight=600, fill=MUTED))
    for j in range(3):
        last = k == len(trs) - 1
        P.append(text(rx + hdr[j + 1][1], y, r[j + 1], 15 if last else 14,
                      weight=800 if (last or j == 2) else 500, fill=ORANGE if j == 2 else INK))
P.append(rect(rx + 20, ty + 330, rw - 40, 64, ORANGE_LL, ORANGE, 1.3, 10))
P.append(text(rx + 38, ty + 356, "Dense×16 = 16 个共享专家、每个都是标准 FFN，相当于 MoE 在同等总参数下的性能上界", 13.5, weight=600))
P.append(text(rx + 38, ty + 380, "DeepSeekMoE 只用约 17.5% 的 FLOPs（4.3T / 24.6T，自己算）就几乎追平它", 13.5, weight=600, fill=ORANGE))

# ---------- bottom ----------
by = ty + 430
bh = H - 60 - by
half = (W - 120 - 20) / 2
P.append(rect(60, by, half, bh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(84, by + 32, "规模放大到 13B 总参数（附录表 10）", 16.5, weight=800))
P.append(text(84, by + 56, "同样 100B token；DeepSeekMoE 13.3B，GShard×1.2 15.9B，GShard×1.5 19.8B", 13, fill=MUTED))
r10 = [("HellaSwag", 66.6, 67.7, 69.1), ("ARC-easy", 56.8, 56.8, 58.8), ("HumanEval", 6.1, 6.1, 9.8), ("TriviaQA", 36.5, 36.7, 38.2)]
P.append(text(260, by + 88, "GShard×1.2", 13, weight=700, fill=MUTED))
P.append(text(380, by + 88, "GShard×1.5", 13, weight=700, fill=MUTED))
P.append(text(500, by + 88, "DeepSeekMoE", 13, weight=800, fill=ORANGE))
for k, (n, a, b, c) in enumerate(r10):
    y = by + 114 + k * 22
    P.append(text(84, y, n, 13.5, weight=600))
    P.append(text(260, y, f"{a}", 13.5))
    P.append(text(380, y, f"{b}", 13.5))
    P.append(text(500, y, f"{c}", 13.5, weight=800, fill=ORANGE))
P.append(text(660, by + 114, ["论文：规模更大时，", "DeepSeekMoE 明显", "超过 GShard×1.5", "（并非每项都赢，", "如 PIQA、MBPP", "低于 ×1.5）"], 13, fill=MUTED, lh=1.32))

x2 = 60 + half + 20
P.append(rect(x2, by, half, bh, "#FFFFFF", LINE, 1.2, 12))
P.append(text(x2 + 24, by + 32, "训练设置（§4.1.3）", 16.5, weight=800))
s, _ = bullets(x2 + 24, by + 64, ["9 层、hidden 1280、10 个头 × 128；所有 FFN 都换成 MoE",
                                  "专家总参数 = 16 × FFN，激活（含共享）= 2 × FFN ⇒ 约 2B 总参、0.3B 激活",
                                  "AdamW（β₁ 0.9，β₂ 0.95，wd 0.1），峰值 lr 1.08e-3；batch 2K × 2K = 4M token，25,000 步",
                                  "先 2K 步线性预热，在 80% 与 90% 处各乘 0.316",
                                  "参数全放一张 GPU：不丢 token，不用设备级损失，专家级 α₁ = 0.01",
                                  "评测：Pile 测试集 loss + 10 个零样本 / 少样本基准（§4.1.4、表 1）"], half - 56, 13.5, gap=4)
P.append(s)

P.append(footer(5))
render("05-validation-2b", "".join(P))
