"""01 · 方法总览：字符 CNN → biLM → 导出 3 层 → 任务内混合并拼接"""
from lib import *

P = []
P.append(header("方法总览：预训练一次，冻结，再让每个任务自己混合",
                "蓝色部分在大语料上预训练后冻结；橙色部分随下游任务训练（Section 3，Eq. 1）",
                1, "方法总览"))

pw, ph, gap, y0 = 347, 470, 30, 176
xs = [60 + i * (pw + gap) for i in range(4)]
titles = [("① 字符 CNN", "§3.4 · 词形 → 上下文无关表示", BLUE, BLUE_LL),
          ("② 两层双向 LM", "§3.1 · 正向、反向各自预测", BLUE, BLUE_LL),
          ("③ 导出全部内部层", "§3.2 · 每个词 3 个 1024 维向量", BLUE, BLUE_LL),
          ("④ 任务内混合 + 拼接", "§3.3 · 只训练 s、γ 和任务模型", ORANGE, ORANGE_LL)]
for i, (t, sub, col, fill) in enumerate(titles):
    x = xs[i]
    P.append(rect(x, y0, pw, ph, fill, col, 1.6, 14))
    P.append(text(x + 22, y0 + 36, t, 20, weight=700, fill=col))
    P.append(text(x + 22, y0 + 62, sub, 14, fill=MUTED))
    if i:
        P.append(arrow(x - gap + 5, y0 + 250, x - 5, y0 + 250, INK, 2.6))

# ---- ① char CNN
x = xs[0]; cx = x + pw / 2
P.append(chip(x + 30, y0 + 88, pw - 60, 34, "输入 token：unhelpful", fill="#FFFFFF", size=15, weight=600))
chars = list("unhelpful")
cw_ = 26
sx = cx - len(chars) * cw_ / 2
for k, ch in enumerate(chars):
    P.append(rect(sx + k * cw_, y0 + 140, cw_ - 3, 28, "#FFFFFF", LINE, 1, 4))
    P.append(ctext(sx + k * cw_ + (cw_ - 3) / 2, y0 + 154, ch, 14, family=MONO))
P.append(arrow(cx, y0 + 172, cx, y0 + 190, MUTED, 1.4))
P.append(box(x + 30, y0 + 194, pw - 60, 56, "2048 个字符卷积核", 15, fill="#FFFFFF", stroke=BLUE,
             sub="宽度 1–7 个字符 · 按时间 max-pool", sub_size=12))
P.append(arrow(cx, y0 + 250, cx, y0 + 266, MUTED, 1.4))
P.append(box(x + 30, y0 + 270, pw - 60, 44, "2 层 Highway", 15, fill="#FFFFFF", stroke=BLUE))
P.append(arrow(cx, y0 + 314, cx, y0 + 330, MUTED, 1.4))
P.append(box(x + 30, y0 + 334, pw - 60, 44, "线性投影 → x_{k} ∈ R^{512}", 15, fill=BLUE_L, stroke=BLUE, color=BLUE))
P.append(text(x + 22, y0 + 410, ["输入只有字符，任何词都能编码，", "包括训练集外的词（无输入 OOV）。"], 14, lh=1.55))

# ---- ② biLM
x = xs[1]; cx = x + pw / 2
toks = ["t₁", "t₂", "t₃", "t₄"]
tx0, tstep = x + 52, 80
for k, tk in enumerate(toks):
    tcx = tx0 + k * tstep
    P.append(chip(tcx - 22, y0 + 238, 44, 30, tk, fill="#FFFFFF", size=14))
    P.append(arrow(tcx, y0 + 236, tcx, y0 + 214, MUTED, 1.3))
    P.append(arrow(tcx, y0 + 270, tcx, y0 + 292, MUTED, 1.3))
for row, (lab, dy, d, ly) in enumerate([("正向 LSTM ×2", 296, 1, 372), ("反向 LSTM ×2", 160, -1, 150)]):
    yy = y0 + dy
    for k in range(4):
        P.append(rect(tx0 + k * tstep - 26, yy, 52, 52, BLUE_L if d > 0 else "#FFFFFF", BLUE, 1.4, 8,
                      dash=None if d > 0 else "5 3"))
        P.append(line(tx0 + k * tstep - 26, yy + 26, tx0 + k * tstep + 26, yy + 26, BLUE, 1, dash="2 3"))
    for k in range(3):
        a, b_ = (tx0 + k * tstep + 28, tx0 + (k + 1) * tstep - 28) if d > 0 else (tx0 + (k + 1) * tstep - 28, tx0 + k * tstep + 28)
        P.append(arrow(a, yy + 26, b_, yy + 26, BLUE, 1.8, dash=None if d > 0 else "5 3"))
    P.append(text(x + 22, y0 + ly, lab + ("：看左边，预测下一个词" if d > 0 else "：看右边，预测上一个词"), 13,
                  fill=BLUE, weight=600))
P.append(text(x + 22, y0 + 108, ["两层 LSTM：4096 单元，投影到 512 维，", "第一层到第二层有残差连接。"], 13, fill=INK, lh=1.5))
P.append(text(x + 22, y0 + 430, ["字符表示 Θ_{x} 与 Softmax Θ_{s} 两个方向共享，", "LSTM 参数各自独立（虚线 = 反向）。"], 13, lh=1.55))

# ---- ③ export layers
x = xs[2]; cx = x + pw / 2
layers = [("h_{k,2} · 第二层", "[正向₂ ; 反向₂]", BLUE_L),
          ("h_{k,1} · 第一层", "[正向₁ ; 反向₁]", mix(BLUE_L, "#FFFFFF", 0.35)),
          ("h_{k,0} · 字符层", "[x_{k} ; x_{k}]（复制拼接）", mix(BLUE_L, "#FFFFFF", 0.7))]
for li, (a, b_, fill) in enumerate(layers):
    y = y0 + 96 + li * 82
    P.append(box(x + 30, y, pw - 60, 66, a, 16, fill=fill, stroke=BLUE, color=BLUE, sub=b_, sub_size=13))
P.append(text(x + 22, y0 + 370, ["L = 2 层 biLM 原本有 2L+1 = 5 个向量；", "把每层正反向拼接后，", "变成 L+1 = 3 个同为 1024 维的层。"],
              14, lh=1.6))

# ---- ④ mix + task model
x = xs[3]; cx = x + pw / 2
P.append(rect(x + 30, y0 + 92, pw - 60, 86, "#FFFFFF", ORANGE, 1.6, 10))
P.append(ctext(cx, y0 + 118, "ELMo_{k} = γ · Σ_{j} s_{j} h_{k,j}", 18, fill=ORANGE, weight=700, family=MATH))
P.append(ctext(cx, y0 + 152, "s = softmax(w)：3 个层权重；γ：整体缩放", 13, fill=INK))
P.append(arrow(cx, y0 + 180, cx, y0 + 200, INK, 1.8))
P.append(box(x + 30, y0 + 204, pw - 60, 46, "[ x_{k} ; ELMo_{k} ]", 16, fill=ORANGE_L, stroke=ORANGE, color=ORANGE,
             weight=700))
P.append(text(x + pw - 30, y0 + 270, "原词向量 + ELMo", 12, fill=MUTED, anchor="end"))
P.append(arrow(cx, y0 + 252, cx, y0 + 284, INK, 1.8))
P.append(box(x + 30, y0 + 288, pw - 60, 50, "任务模型原有结构", 15, fill="#FFFFFF", stroke=ORANGE,
             sub="biRNN / 注意力 / CRF … 不改", sub_size=12))
P.append(arrow(cx, y0 + 338, cx, y0 + 356, INK, 1.8))
P.append(chip(x + 90, y0 + 358, pw - 180, 30, "任务输出", fill="#FFFFFF", size=14))
P.append(text(x + 22, y0 + 420, ["SNLI、SQuAD 还在 RNN 输出处", "再拼一份 ELMo（另一组 s、γ）。"], 13, lh=1.55))

# ---- bottom: three time scales
cy = 672
P.append(text(60, cy, "三个时间尺度：只有第一步昂贵，而且只做一次", 17, weight=700))
cards = [("大规模预训练", "1B Word Benchmark，约 3000 万句，10 个 epoch；平均困惑度 39.7", BLUE, BLUE_LL, None),
         ("可选：领域 LM 微调", "忽略标签，在任务文本上再训 1 个 epoch；SNLI 困惑度 72.1 → 16.8", BLUE, "#FFFFFF", "6 4"),
         ("下游监督训练", "biLM 冻结：梯度只更新 s、γ 和任务模型；可对 ELMo 加 dropout 与 λ‖w‖²", ORANGE, ORANGE_LL, None)]
cw = (W - 120 - 2 * 24) / 3
for i, (a, b_, col, fill, dash) in enumerate(cards):
    x = 60 + i * (cw + 24)
    P.append(rect(x, cy + 18, cw, 118, fill, col, 1.5, 12, dash=dash))
    P.append(step_badge(x + 30, cy + 54, i + 1, INK))
    P.append(text(x + 54, cy + 60, a, 17, weight=700, fill=col))
    P.append(text(x + 24, cy + 96, b_[:b_.index("；") + 1] if "；" in b_ else b_, 14, fill=INK))
    if "；" in b_:
        P.append(text(x + 24, cy + 122, b_[b_.index("；") + 1:], 14, fill=MUTED))
    if i:
        P.append(arrow(x - 20, cy + 77, x - 4, cy + 77, INK, 2))

P.append(footer(1))
render("01-method-overview", "".join(P))
