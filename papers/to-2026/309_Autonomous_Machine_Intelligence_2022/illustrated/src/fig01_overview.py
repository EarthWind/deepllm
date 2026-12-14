"""01 · 六个模块（论文图 2）与三个挑战"""
from lib import *

P = [header("六个可微模块组成一个自主智能体", "论文图 2 / §3：所有模块都能拿到代价对自己输出的梯度；世界模型是最复杂的一块", 1, "01 · 方法总览")]

# architecture panel
ax, ay, aw, ah = 60, 180, 930, 640
P.append(rect(ax, ay, aw, ah, PANEL, LINE, 1.2, 12))
def mod(x, y, w, h, name, sub, color=INK, fill="#FFFFFF"):
    return (rect(x, y, w, h, fill, color, 1.8, 12) + text(x + 18, y + 32, name, 19, fill=color, weight=800)
            + text(x + 18, y + 58, wrap(sub, w - 36, 13.5), 13.5, fill=MUTED, lh=1.4))
P.append(mod(330, 200, 300, 96, "配置器 configurator", "按任务调节其他模块的参数和注意力（执行控制）"))
P.append(mod(90, 370, 220, 120, "感知 perception", "从传感器估计当前世界状态，只取与任务相关的部分", BLUE, BLUE_LL))
P.append(mod(370, 340, 300, 150, "世界模型 world model", "补全看不到的状态；预测动作序列之后的未来状态。必须能表示多种可能的未来", BLUE, BLUE_LL))
P.append(mod(720, 340, 240, 150, "代价 cost", "输出标量“能量”= 不适程度", ORANGE, ORANGE_LL))
P.append(rect(736, 420, 100, 54, "#FFFFFF", ORANGE, 1.4, 6) + ctext(786, 438, "内在代价 IC", 13.5, fill=ORANGE, weight=700) + ctext(786, 458, "写死·不可训练", 12, fill=MUTED))
P.append(rect(846, 420, 100, 54, "#FFFFFF", ORANGE, 1.4, 6) + ctext(896, 438, "评论家 TC", 13.5, fill=ORANGE, weight=700) + ctext(896, 458, "预测未来 IC", 12, fill=MUTED))
P.append(mod(370, 560, 300, 96, "行动者 actor", "提出动作序列；找使预测代价最小的序列，执行第一个动作"))
P.append(mod(720, 560, 240, 96, "短期记忆", "存 (时间, 状态, 内在能量)，供评论家训练"))
# arrows
P.append(arrow(310, 430, 368, 420, BLUE, 2))
P.append(arrow(670, 415, 718, 415, ORANGE, 2))
P.append(poly_arrow([(520, 558), (520, 492)], INK, 2))
P.append(poly_arrow([(840, 558), (840, 492)], MUTED, 1.6, dash="5 4"))
P.append(poly_arrow([(480, 296), (480, 338)], MUTED, 1.6, dash="5 4"))
P.append(poly_arrow([(330, 248), (200, 248), (200, 368)], MUTED, 1.6, dash="5 4"))
P.append(poly_arrow([(630, 248), (840, 248), (840, 338)], MUTED, 1.6, dash="5 4"))
P.append(path("M760,492 C760,530 700,560 672,590", ORANGE, 2, arrow=True, dash="7 5"))
P.append(text(706, 530, "∂能量/∂动作", 13, fill=ORANGE, weight=700))
P.append(arrow(200, 720, 200, 492, MUTED, 1.8))
P.append(text(200, 742, "percept 感知输入", 14, fill=MUTED, anchor="middle"))
P.append(poly_arrow([(520, 658), (520, 740), (430, 740)], INK, 2))
P.append(text(420, 745, "action 动作", 14, fill=INK, anchor="end", weight=600))
P.append(text(84, 800, "虚线 = 配置器的调节；橙色虚线 = 代价梯度穿过世界模型传到动作（Mode-2 规划的前提）", 13.5, fill=MUTED))

# right: challenges
cx, cy, cw = 1020, 180, 520
P.append(text(cx, cy + 22, "§2：三个挑战 → 本文的回答", 19, weight=800))
rows = [("挑战 1", "怎样主要靠**观察**学会表示世界、预测和行动？", "自监督训练的世界模型：JEPA（§4.4–4.5）", BLUE),
        ("挑战 2", "怎样以和**梯度学习兼容**的方式推理和规划？", "Mode-2：对动作序列做能量最小化（§3.1）", ORANGE),
        ("挑战 3", "怎样在多个抽象层次、多个时间尺度上表示感知和计划？", "H-JEPA 与分层规划（§4.6–4.7）", BLUE)]
y = cy + 50
for k, q, a, col in rows:
    P.append(rect(cx, y, cw, 150, "#FFFFFF", LINE, 1.2, 12))
    P.append(tag(cx + 18, y + 16, k, fill=INK, size=13))
    P.append(text(cx + 18, y + 72, wrap(q, cw - 36, 16), 16, lh=1.45))
    P.append(rect(cx + 18, y + 108, cw - 36, 30, BLUE_LL if col == BLUE else ORANGE_LL, "none", 0, 6))
    P.append(text(cx + 30, y + 128, "→ " + a, 14.5, fill=col, weight=700))
    y += 166
P.append(text(cx, y + 8, wrap("作者自述：几乎所有想法前人都提过，本文的贡献是把它们拼成一个一致的整体（§1、§7）", cw, 13.5), 13.5, fill=MUTED))
P.append(footer(1))
render("01-method-overview", "".join(P))
