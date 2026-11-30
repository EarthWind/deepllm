"""03 · 上下文学习：示例越多越好、模型越大越会用示例（Table 3.9, 3.10；Figure 1.2 示意）"""
from lib import *

P = []
P.append(header("上下文学习：例子给得越多越好，模型越大越会用例子",
                "这两组任务是作者自己造的，训练数据里几乎不可能原样出现；表中都是 175B 模型（Section 3.9.1–3.9.2, Table 3.9–3.10）",
                3, "上下文学习"))

SET = [("Zero-shot", "#BFDBFE"), ("One-shot", "#60A5FA"), ("Few-shot", BLUE)]
lx = W - 60
for name, col in reversed(SET):
    w = estimate_width(name, 13)
    lx -= w
    P.append(text(lx, 67, name, 13, fill=INK, weight=600))
    lx -= 22
    P.append(rect(lx, 55, 15, 15, col, BLUE, 1, 3))
    lx -= 24


def bars(x, y, w, h, cats, vals, ymax, ticks, title, note):
    out = [rect(x, y, w, h, "#FFFFFF", LINE, 1.2, 12), text(x + 24, y + 36, title, 17, weight=700),
           text(x + 24, y + 60, note, 13, fill=MUTED)]
    px, py, pw, ph = x + 70, y + 100, w - 100, h - 166
    for t in ticks:
        yy = py + ph - ph * t / ymax
        out.append(line(px, yy, px + pw, yy, "#EEF2F7", 1))
        out.append(text(px - 10, yy + 5, f"{t}", 12, fill=MUTED, anchor="end"))
    gw = pw / len(cats)
    bw = min(22, (gw - 14) / 3)
    for i, c in enumerate(cats):
        gx = px + i * gw + (gw - 3 * bw - 4) / 2
        for j, v in enumerate(vals[i]):
            bh = ph * v / ymax
            out.append(rect(gx + j * (bw + 2), py + ph - bh, bw, bh, SET[j][1], BLUE, 0.8, 2))
            if j == 2:
                out.append(text(gx + j * (bw + 2) + bw / 2, py + ph - bh - 6, f"{v:g}", 11, fill=BLUE,
                                weight=700, anchor="middle"))
        out.append(text(px + i * gw + gw / 2, py + ph + 22, c[0], 13, weight=700, anchor="middle"))
        out.append(text(px + i * gw + gw / 2, py + ph + 40, c[1], 11, fill=MUTED, anchor="middle"))
    out.append(line(px, py + ph, px + pw, py + ph, INK, 1.2))
    out.append(text(x + 24, py - 6, "准确率 %", 12, fill=MUTED))
    return "".join(out)


# ---- word manipulation (Table 3.10) ----
cats = [("CL", "字母轮转"), ("A1", "中间打乱"), ("A2", "中间打乱·难"), ("RI", "去插入符号"), ("RW", "倒写")]
vals = [(3.66, 21.7, 37.9), (2.28, 8.62, 15.1), (8.91, 25.9, 39.7), (8.26, 45.4, 67.2), (0.09, 0.48, 0.44)]
P.append(bars(60, 172, 620, 400, cats, vals, 80, [0, 20, 40, 60, 80],
              "① 拼字游戏（Table 3.10）", "例：lyinevitab = inevitably；s.u!c/c!e.s s i/o/n = succession；K = 100"))

# ---- arithmetic (Table 3.9) ----
cats2 = [("2D+", ""), ("2D−", ""), ("3D+", ""), ("3D−", ""), ("4D+", ""), ("4D−", ""), ("5D+", ""), ("5D−", ""),
         ("2D×", ""), ("1DC", "")]
vals2 = [(76.9, 99.6, 100.0), (58.0, 86.4, 98.9), (34.2, 65.5, 80.4), (48.3, 78.7, 94.2), (4.0, 14.0, 25.5),
         (7.5, 14.0, 26.8), (0.7, 3.5, 9.3), (0.8, 3.8, 9.9), (19.8, 27.4, 29.2), (9.8, 14.3, 21.3)]
P.append(bars(700, 172, 840, 400, cats2, vals2, 100, [0, 25, 50, 75, 100],
              "② 算术（Table 3.9）", "格式：Q: What is 48 plus 76? A: 124；每项 2000 道随机题，答案必须完全正确"))

# ======================= bottom-left: Figure 1.2 schematic =======================
y3, h3 = 592, 250
P.append(rect(60, y3, 620, h3, "#FFFFFF", LINE, 1.2, 12))
P.append(text(84, y3 + 34, "③ 越大越会“看例子”（Figure 1.2，示意）", 17, weight=700))
cx, cy, cw, ch = 110, y3 + 60, 400, 150
P.append(line(cx, cy + ch, cx + cw, cy + ch, INK, 1.2))
P.append(line(cx, cy, cx, cy + ch, INK, 1.2))
P.append(text(cx + cw, cy + ch + 22, "上下文里的示例数 K →", 12, fill=MUTED, anchor="end"))
P.append(text(cx - 8, cy - 6, "准确率", 12, fill=MUTED))
curves = [("175B", BLUE, [(0, .1), (.12, .62), (.5, .82), (1, .95)]),
          ("13B", "#60A5FA", [(0, .01), (.12, .08), (.5, .2), (1, .36)]),
          ("1.3B", "#BFDBFE", [(0, 0), (.12, .02), (.5, .04), (1, .07)])]
for name, col, pts in curves:
    d = "M" + " L".join(f"{cx + cw * a:.0f},{cy + ch - ch * b:.0f}" for a, b in pts)
    P.append(path(d, col, 3))
    P.append(text(cx + cw + 10, cy + ch - ch * pts[-1][1] + 5, name, 13, fill=BLUE if name == "175B" else MUTED, weight=700))
P.append(text(cx, cy + ch + 22, "0", 12, fill=MUTED))
P.append(text(560, y3 + 90, ["任务：去掉单词里", "插入的随机符号", "", "曲线越陡 =", "越会从上下文", "里学"], 13, fill=MUTED, lh=1.45))

# ======================= bottom-right: takeaways =======================
x4, w4 = 700, 840
P.append(rect(x4, y3, w4, h3, "#FFFFFF", LINE, 1.2, 12))
P.append(text(x4 + 24, y3 + 34, "④ 这些数字说明了什么", 17, weight=700))
tk = [("真在当场学", "拼字任务 zero-shot 几乎全军覆没（RI 8.26%），给 100 个例子升到 67.2%：能力来自上下文，不是背下来的。"),
      ("不是查表", "2000 道三位数加法在训练集里只搜到 17 道（0.8%）；错题常常是“忘了进位”，像在真的算。"),
      ("规模跳变", "13B 两位数加减只对一半，175B 接近 100%；第二大和最大模型之间差距最明显（Figure 3.10）。"),
      ("还有天花板", "倒写单词（RW）所有模型都不到 1%：BPE 把单词切成块，字母级操作对它很难。")]
for i, (k, v) in enumerate(tk):
    y = y3 + 58 + i * 46
    P.append(chip(x4 + 24, y, 104, 32, k, LM_LL, LM, LM, 13, 700))
    P.append(text(x4 + 142, y + 21, v, 13, fill=INK))

P.append(footer(3))
render("03-in-context-learning", "".join(P))
