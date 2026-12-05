"""07 · 扩展规模：多给 4 倍算力该怎么花（§3.6，Table 13；§3.7，Table 15）"""
from lib import *

P = []
P.append(header("多给 4 倍算力怎么花：加大模型最划算，训更久和集成也都有用",
                "以 2.2 亿参数的基线为起点，比较多训、加大批量、加大模型、集成（§3.6，Table 13）",
                7, "§3.6 扩展规模"))

y0 = 176
# ---------------- left: strategy cards ----------------
lw = 1000
P.append(rect(60, y0, lw, 470, "#FFFFFF", LINE, 1.4, 14))
P.append(text(84, y0 + 36, "七种配置（Table 13）：深色条 GLUE，浅色条 SuperGLUE；右列 CNNDM / EnDe", 17, weight=700))
P.append(text(84, y0 + 58, "更大模型按 BERT_{LARGE} 配置：d_{model} = 1024、d_{ff} = 4096、16 头，每栈 16 层（2×）或 32 层（4×）", 12.5, fill=MUTED))
t13 = [("基线", "1× 算力", 83.28, 71.36, 19.24, 26.98, "base"),
       ("1× 模型，4× 步数", "4×", 85.33, 74.72, 19.33, 27.08, None),
       ("1× 模型，4× 批量", "4×", 84.60, 74.64, 19.42, 27.07, None),
       ("2× 模型，2× 步数", "4×", 86.18, 77.18, 19.66, 27.52, "best"),
       ("4× 模型，1× 步数", "4×", 85.91, 78.04, 19.73, 27.47, "best"),
       ("4 个模型集成", "4×", 84.77, 71.74, 20.10, 28.05, "ens"),
       ("集成，只微调 4 次", "< 4×", 84.05, 71.55, 19.57, 27.55, None)]
lo, hi = 68, 88
bx, bwid = 340, 470
X = lambda v: bx + bwid * (v - lo) / (hi - lo)
for i, (nm, comp, g, sg, cn, ed, kind) in enumerate(t13):
    y = y0 + 80 + i * 54
    fill = {"base": BLUE_LL, "best": ORANGE_LL}.get(kind, "#FFFFFF")
    P.append(rect(72, y, lw - 24, 48, fill, ORANGE if kind == "best" else "none", 1.2, 8))
    P.append(text(88, y + 22, nm, 14, weight=700, fill=BLUE if kind == "base" else (ORANGE if kind == "best" else INK)))
    P.append(text(88, y + 40, f"计算量 {comp}", 11.5, fill=MUTED))
    col = BLUE if kind == "base" else ORANGE
    P.append(rect(bx, y + 8, X(g) - bx, 15, col, "none", 0, 3))
    P.append(text(X(g) + 6, y + 21, f"{g:.2f}", 12, weight=700))
    P.append(rect(bx, y + 27, X(sg) - bx, 13, BLUE_L if kind == "base" else ORANGE_L, "none", 0, 3))
    P.append(text(X(sg) + 6, y + 39, f"{sg:.2f}", 11.5, fill=MUTED))
    ok = kind == "ens"
    P.append(text(lw - 100, y + 30, f"{cn:.2f}", 13, weight=800 if ok else 400, fill=ORANGE if ok else INK, anchor="end"))
    P.append(text(lw - 20, y + 30, f"{ed:.2f}", 13, weight=800 if ok else 400, fill=ORANGE if ok else INK, anchor="end"))
P.append(text(lw - 100, y0 + 74, "CNNDM", 11.5, weight=700, fill=MUTED, anchor="end"))
P.append(text(lw - 20, y0 + 74, "EnDe", 11.5, weight=700, fill=MUTED, anchor="end"))
P.append(text(bx, y0 + 462, f"横轴从 {lo} 开始", 11, fill=MUTED))

# ---------------- right: takeaways ----------------
rx = 60 + lw + 20
rw = W - 60 - rx
P.append(rect(rx, y0, rw, 470, ORANGE_LL, ORANGE, 1.5, 14))
P.append(text(rx + 22, y0 + 36, "怎么读", 17, weight=700, fill=ORANGE))
P.append(text(rx + 22, y0 + 68, [
    "① 只要多花算力就有提升。多训 4 倍步数",
    "    和用 4 倍批量差不多，看不出谁更好。",
    "② 加大模型比只多训更进一步：",
    "    2× 模型 × 2× 步数 与 4× 模型差别不大，",
    "    说明“更大”和“更久”可以互补。",
    "③ 集成是另一条正交的路：CNNDM、EnDe、",
    "    EnRo 上，4 个独立模型的集成胜过其他一切；",
    "    但 SuperGLUE 上两种集成都没明显提升。",
    "④ 代价不同：大模型让微调和推理更贵；",
    "    小模型多训的成本可分摊到许多下游任务。",
    "⑤ §4.1 的总结：同样算力下，小模型多训",
    "    常常不如大模型少训几步。"], 13, lh=1.72))

# ---------------- bottom: Table 15 ----------------
by = y0 + 490
P.append(rect(60, by, W - 120, 184, BLUE_LL, BLUE, 1.5, 14))
P.append(text(84, by + 34, "规模之外，研究得出的选择也有用（§3.7，Table 15）", 17, weight=700, fill=BLUE))
P.append(text(84, by + 58, "Baseline-1T = 基线配方训到与 T5 相同的约 1T token；T5-Base = 同样大小，但换上 span corruption、多任务预训练等“非规模”改动", 12.5, fill=MUTED))
t15 = [("基线（34B token）", [83.28, 19.24, 80.88, 71.36, 26.98, 39.82, 27.65], MUTED),
       ("Baseline-1T", [84.80, 19.62, 83.01, 73.90, 27.46, 40.30, 28.34], BLUE),
       ("T5-Base", [85.97, 20.90, 85.44, 75.64, 28.37, 41.37, 28.98], ORANGE)]
hdr = ["GLUE", "CNNDM", "SQuAD", "SGLUE", "EnDe", "EnFr", "EnRo"]
cx0 = 400
for j, h in enumerate(hdr):
    P.append(text(cx0 + j * 135, by + 90, h, 12.5, weight=700, fill=MUTED, anchor="end"))
for i, (nm, vals, col) in enumerate(t15):
    y = by + 102 + i * 26
    P.append(text(84, y + 16, nm, 13.5, weight=700, fill=col))
    for j, v in enumerate(vals):
        P.append(text(cx0 + j * 135, y + 16, f"{v:.2f}", 13.5, weight=700 if col == ORANGE else 400,
                      fill=col if col != MUTED else INK, anchor="end"))
P.append(rect(1262, by + 84, W - 84 - 1262, 86, "#FFFFFF", ORANGE, 1.4, 10))
P.append(text(1278, by + 110, ["同样约 1T token，", "T5-Base 7 项全部更高：", "规模不是唯一原因。"], 13, weight=700, fill=ORANGE, lh=1.45))

P.append(footer(7))
render("07-scaling", "".join(P))
