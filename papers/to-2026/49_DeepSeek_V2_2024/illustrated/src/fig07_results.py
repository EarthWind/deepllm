"""07 · 效率（§3.2.3）、Base 结果（表 2）、对齐与 Chat 结果（§4，表 3/4/5）"""
from lib import *

P = []
P.append(header("结果：比 67B 更强、更便宜、更快；21B 激活打平 70B 级 dense",
                "黑 = DeepSeek-V2；灰 = 对照模型；蓝 / 橙只用在可归因于 MLA / MoE 的效率数字上",
                7, "效率 · 基准 · 对齐"))

# ================= panel A: efficiency =================
ax, ay, aw, ah = 60, 178, 470, 520
P.append(rect(ax, ay, aw, ah, "#FFFFFF", LINE, 1.2, 12))
P.append(text(ax + 22, ay + 34, "① 对比 DeepSeek 67B（dense）", 17, weight=700))

def pair(y, title, a_lab, a, b_lab, b, col, unit, note):
    out = [text(ax + 22, y, title, 15, weight=700, fill=col)]
    m = max(a, b)
    for k, (lab, v, c) in enumerate([(a_lab, a, "#CBD5E1"), (b_lab, b, col)]):
        yy = y + 16 + k * 34
        w = max(4, 250 * v / m)
        out.append(text(ax + 22, yy + 20, lab, 13.5, fill=MUTED if k == 0 else INK, weight=400 if k == 0 else 700))
        out.append(rect(ax + 110, yy + 4, w, 22, c, c, 1, 3))
        out.append(text(ax + 118 + w, yy + 21, f"{v:g}{unit}", 14, weight=700, fill=INK if k == 0 else col))
    out.append(text(ax + 22, y + 104, note, 12.5, fill=MUTED))
    return "".join(out)

P.append(pair(ay + 76, "训练成本 −42.5%（K GPU 时 / 万亿 token）", "67B", 300.6, "V2", 172.8, ORANGE, "K", "H800 集群实测"))
P.append(pair(ay + 226, "部署 KV 缓存 −93.3%（KB / token）", "67B", 380, "V2", 25.3, BLUE, "", "按部署形状自己算，见第 4 页"))
P.append(pair(ay + 376, "最大生成吞吐 5.76×（相对值）", "67B", 1, "V2", 5.76, INK, "×", "8×H800：生成 > 50K token/s，预填充 > 100K token/s"))

# ================= panel B: base benchmarks (Table 2) =================
bx, by_, bw = 550, 178, 520
P.append(rect(bx, by_, bw, 520, PANEL, LINE, 1.2, 12))
P.append(text(bx + 22, by_ + 34, "② Base 模型（表 2，同一评测框架）", 17, weight=700))
cols = ["V2", "LLaMA3", "Mixtral", "DS 67B"]
subs = ["21B / 236B", "70B dense", "39B / 141B", "67B dense"]
cx0 = bx + 170
for j, (c, s) in enumerate(zip(cols, subs)):
    x = cx0 + j * 86
    P.append(text(x, by_ + 72, c, 14, weight=800 if j == 0 else 600, fill=INK if j == 0 else MUTED, anchor="middle"))
    P.append(text(x, by_ + 92, s, 11, fill=MUTED, anchor="middle"))
rows = [("MMLU", [78.5, 78.9, 77.6, 71.3]), ("BBH", [78.9, 81.0, 78.9, 68.7]),
        ("GSM8K", [79.2, 83.0, 80.3, 63.4]), ("MATH", [43.6, 42.2, 42.5, 18.7]),
        ("HumanEval", [48.8, 48.2, 53.1, 45.1]), ("MBPP", [66.6, 68.6, 64.2, 57.4]),
        ("C-Eval", [81.7, 67.5, 59.6, 66.1]), ("CMMLU", [84.0, 69.3, 60.0, 70.8])]
for i, (n, vs) in enumerate(rows):
    y = by_ + 130 + i * 42
    if i % 2 == 0:
        P.append(rect(bx + 14, y - 26, bw - 28, 40, "#FFFFFF", "none", 0, 6))
    P.append(text(bx + 30, y, n, 14.5, weight=600))
    best = max(vs)
    for j, v in enumerate(vs):
        x = cx0 + j * 86
        P.append(text(x, y, f"{v}", 15 if j == 0 else 14, weight=800 if v == best else 400,
                      fill=INK if j == 0 else MUTED, anchor="middle"))
P.append(text(bx + 22, by_ + 478, ["加粗 = 该行最高。英文知识略逊 LLaMA3 70B（V2 的英文 token 不到其 1/4），", "数学、代码大致持平，中文明显领先。"], 12.5, fill=INK, lh=1.5))

# ================= panel C: alignment =================
cx, cy, cw = 1090, 178, 450
P.append(rect(cx, cy, cw, 520, "#FFFFFF", LINE, 1.2, 12))
P.append(text(cx + 22, cy + 34, "③ 对齐：SFT → 两阶段 GRPO", 17, weight=700))
P.append(rect(cx + 22, cy + 52, cw - 44, 112, PANEL, "none", 0, 8))
P.append(text(cx + 36, cy + 78, "A_{i} = (r_{i} − mean(r)) / std(r)", 16, family=MATH, weight=700))
P.append(text(cx + 36, cy + 104, ["每题采样一组回答，用组内平均分当基线，省掉 critic", "阶段 1 推理：代码 / 数学奖励模型", "阶段 2 偏好：有用 + 安全 + 规则 三个奖励模型加权"], 12.5, lh=1.45))
P.append(text(cx + 22, cy + 196, "开放式对话（表 4 / 5）", 14.5, weight=700))
chat = [("MT-Bench", "8.97", "SFT 8.62 · LLaMA3-70B-Inst 8.95"),
        ("AlpacaEval 2.0 LC", "38.9", "SFT 30.0 · LLaMA3-70B-Inst 34.4"),
        ("AlignBench（中文）", "7.91", "GPT-4-1106 8.01 · GPT-4-0613 7.53")]
for i, (n, v, s) in enumerate(chat):
    y = cy + 232 + i * 62
    P.append(text(cx + 22, y, n, 14))
    P.append(text(cx + cw - 22, y + 4, v, 24, weight=800, anchor="end"))
    P.append(text(cx + 22, y + 24, s, 12, fill=MUTED))
P.append(line(cx + 22, cy + 410, cx + cw - 22, cy + 410, LINE, 1))
P.append(text(cx + 22, cy + 436, "RL 前后（表 3，SFT → RL）", 14.5, weight=700))
P.append(text(cx + 22, cy + 464, ["HumanEval 76.8 → 81.1 · MATH 52.7 → 53.9", "LiveCodeBench 28.7 → 32.5 · BBH 81.3 → 79.7（对齐税）"], 12.5, lh=1.5))

# ================= bottom =================
yb = 718
P.append(rect(60, yb, W - 120, 120, PANEL, "none", 0, 12))
P.append(text(84, yb + 34, "读结果时注意", 15.5, weight=700))
P.append(text(84, yb + 66, ["· 5.76× 是“最大吞吐”，来自缓存变小后能塞下更大 batch，不等于单个请求快 5.76 倍；FP8 权重和 6 bit KV 量化也参与其中。",
                            "· SFT 数据少于 1 万条时 IFEval 明显下降（§4.4）；在线 RL 明显优于离线。MMLU 道德类子集偏低，作者归因于预训练数据去偏（附录 E）。"], 13.5, lh=1.6))
P.append(footer(7))
render("07-results", "".join(P))
