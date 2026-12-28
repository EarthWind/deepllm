"""Drift-JEPA v1 · 用标准库核对式 2–6、9、11 和表 1。

配对误差、检索和硬掩码均用教学数据。没有拟合网络，也不模拟梯度。
"""
from math import dist, hypot, isclose, sqrt
from statistics import mean

# 论文表 1，三种子的均值与标准差（%）。列顺序与原表的行顺序一致。
RESULTS = (
    ("Reach", (44.8, 8.9), (58.2, 9.3), (90.7, 0.9)),
    ("Reach-Wall", (35.1, 9.4), (41.6, 10.0), (69.7, 1.2)),
    ("Button-Press-Wall", (30.2, 4.9), (23.5, 6.7), (44.7, 1.7)),
    ("Door-Close", (4.3, 2.2), (14.3, 4.7), (55.7, 4.2)),
    ("Push-T", (66.0, 4.7), (70.1, 2.8), (73.7, 2.9)),
    ("Wall", (64.1, 4.6), (78.8, 3.9), (85.0, 2.2)),
)
# 某一时距，四个位置的二维特征。令这一帧目标为原点。
TARGET = ((0, 0),) * 4
AR = ((3, 3), (2, -2), (1, -1), (.5, .5))
TF = ((2.9, 2.9), (.4, -.4), (1.2, -1.2), (.1, .1))
# 演示估计器输出的 logits 和训练掩码。为方便手算，固定噪声为零。
LOGITS = ((1, 0, -1), (1, 2, 3), (-1, 0, 0), (2, 1, 0))
WEIGHTS = (.2, .3, .5)
# 描述符均已归一化，查询的上下文与动作都沿第一轴。
POOL = (((1, 0), (.4, sqrt(.84))), ((.6, .8), (1, 0)))


def paired_rollout(actions):
    """真实过程 z'=z+a，玩具预测器每次多走 0.1，使用同一动作串。"""
    clean = ar = 0.
    for action in actions:
        tf = clean + action + .1
        ar = ar + action + .1
        clean += action
        yield clean, ar, tf, max(0., abs(ar-clean) - abs(tf-clean))


def measure(ar, tf, goal):
    """先沿特征维算 RMS，再截断差值。回放保留完整的 AR 残差。"""
    if not len(ar) == len(tf) == len(goal) or not goal:
        raise ValueError("需要三个等长的非空向量")
    a, b = (dist(v, goal) / sqrt(len(goal)) for v in (ar, tf))
    return a, b, max(a-b, 0.), tuple(x-y for x, y in zip(ar, goal))


def ranknorm(values):
    """演示约定：并列取平均名次，按 0 至 n−1 缩放。"""
    if len(values) < 2:
        raise ValueError("至少两个位置")
    return [(sum(y < x for y in values) + (values.count(x)-1)/2) /
            (len(values)-1) for x in values]


def dot(x, y):
    if len(x) != len(y):
        raise ValueError("向量维度不匹配")
    return sum(a*b for a, b in zip(x, y))


def cosine(x, y):
    return dot(x, y) / (hypot(*x) * hypot(*y))


def match(c, a, weight=.7):
    return [weight*cosine(c, cb) + (1-weight)*cosine(a, ab) for cb, ab in POOL]


def hard_mask(scores, k):
    """确定性 top-k，仅演示前向。论文训练使用 straight-through Gumbel top-k。"""
    if not 0 <= k <= len(scores):
        raise ValueError("k 必须在位置数以内")
    ids = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:k]
    return [int(i in ids) for i in range(len(scores))]


def replay(tokens, mask, offsets):
    if not len(tokens) == len(offsets) == len(mask):
        raise ValueError("位置数不匹配")
    out = []
    for token, selected, offset in zip(tokens, mask, offsets):
        if len(token) != len(offset) or selected not in (0, 1):
            raise ValueError("检查通道数和二值掩码")
        out.append(tuple(x + selected*y for x, y in zip(token, offset)))
    return out


def main():
    steps = list(paired_rollout([1, 1, 1]))
    for h, (z, ar, tf, d) in enumerate(steps, 1):
        print(f"h={h}  观测={z:.1f}  AR={ar:.1f}  TF={tf:.1f}  正超额={d:.1f}")
    assert isclose(steps[0][-1], 0.) and isclose(steps[-1][-1], .2)

    rows = [measure(*triple) for triple in zip(AR, TF, TARGET)]
    risks = ranknorm([row[2] for row in rows])
    for name, (ar, tf, excess, offset), risk in zip("ABCD", rows, risks):
        print(f"{name}  AR={ar:.1f}  TF={tf:.1f}  d={excess:.1f}  q={risk:.3f}  Δz={offset}")
    assert risks == [1/3, 1., 0., 2/3]
    assert ranknorm([0, 0, 1]) == [.25, .25, 1.]
    assert measure((1,), (-1,), (0,))[2:] == (0., (1,))

    scores = match((1, 0), (1, 0))
    print("检索甲、乙", [round(s, 2) for s in scores])
    assert scores[0] > scores[1]
    logits = [dot(row, WEIGHTS) for row in LOGITS]
    mask = hard_mask(logits, 1)
    tokens = [(1, 1), (5, 4), (1, 0), (2, 3)]
    result = replay(tokens, mask, [row[3] for row in rows])
    print("加权分数", [round(v, 2) for v in logits], "掩码", mask, "回放后", result)
    assert mask == [0, 1, 0, 0] and result[1] == (7, 2)
    assert replay(tokens, [0]*4, [row[3] for row in rows]) == tokens

    dino, jepa, drift = ([row[i][0] for row in RESULTS] for i in range(1, 4))
    avg = mean(drift)
    best = mean(max(a, b) for a, b in zip(dino, jepa))
    print(f"表 1 等权均值  DINO-WM={mean(dino):.3f}%  JEPA-WM={mean(jepa):.3f}%  Drift-JEPA={avg:.3f}%")
    print(f"相对固定 JEPA-WM +{avg-mean(jepa):.1f} 点，逐项择优后 +{avg-best:.2f} 点")
    print(f"图 7  最佳窗口相对降幅 {1-3.743/4.906:.1%}，改善窗口占比 {216/256:.1%}")
    assert round(avg, 1) == 69.9 and isclose(avg-best, 21.05)


if __name__ == "__main__":
    main()
