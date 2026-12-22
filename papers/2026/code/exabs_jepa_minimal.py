"""ExAbs-JEPA v1 数值练习。仅使用 Python 标准库，所有示例输入均为教学假设。

从预先给定的风险率、锚点误差和效果差异开始，演示评分与动态规划。
不训练神经网络，不调用模拟器，也不代表作者实现。
"""
from math import exp, log, isclose, prod
from statistics import mean, pstdev

EPS = 1e-6
ANCHORS = (0.20, 0.21, 0.36, 0.43)
EFFECTS = (0.80, 0.10, 0.40, 0.70)
HAZARDS = (0.20, 0.30, 0.40)
EDGES = {(0, 2): .90, (2, 6): .30, (0, 3): .70, (3, 6): .80,
         (0, 4): .60, (4, 6): .75}
PLANS = ((.10, .25), (.24, .85))


def cdf(hazards):
    """B2。第 0 项代表还未执行动作。"""
    out = [0.]
    for h in hazards:
        if not 0 <= h <= 1:
            raise ValueError("hazard outside [0, 1]")
        out.append(out[-1] + (1 - out[-1]) * h)
    return out


def nll(hazards, time, hit):
    """B3。单条记录的负对数似然，批次应累加后除以总风险步数。"""
    if not 1 <= time <= len(hazards):
        raise ValueError("time outside observed steps")
    f = cdf(hazards)
    return -log(max(EPS, f[time] - f[time-1] if hit else 1 - f[time]))


def am_scores(logits, a=1., b=0., beta_seg=.1, beta_plan=.1, lam_u=.1):
    """B2、B4。每行是一个头在第 1 到 B 步的 logits，标定系数属于预算 B。"""
    def sigmoid(x):
        return 1 / (1 + exp(-x)) if x >= 0 else exp(x) / (1 + exp(x))

    def calibrate(p):
        p = min(1 - EPS, max(EPS, p))
        return sigmoid(a * log(p / (1 - p)) + b)

    if not logits or not logits[0] or len({len(row) for row in logits}) != 1 or a <= 0:
        raise ValueError("expected equal nonempty horizons and a positive slope")
    raw = [cdf(map(sigmoid, row))[-1] for row in logits]
    avg = cdf(sigmoid(mean(step)) for step in zip(*logits))[-1]
    base = calibrate(avg)
    u = pstdev(map(calibrate, raw))
    score = log(max(EPS, min(1., base - beta_seg * u))) - lam_u * u
    rho = min(1., max(0., base - beta_plan * pstdev(raw)))
    return avg, score, rho


def segment(scores, end, count, lo, hi):
    """式 2 / C1。固定起点 0、终点与段数，按段长升序处理平局。"""
    if not (1 <= lo <= hi and count >= 1 and count*lo <= end <= count*hi):
        raise ValueError("infeasible window")
    prev, parent = {0: 0.}, {}
    for n in range(1, count + 1):
        cur = {}
        for j in range(n*lo, min(n*hi, end) + 1):
            for d in range(lo, hi + 1):
                i = j - d
                if i in prev and (i, j) in scores:
                    val = prev[i] + scores[i, j]
                    if val > cur.get(j, -float("inf")):
                        cur[j], parent[n, j] = val, i
        prev = cur
    if end not in prev:
        raise ValueError("no complete partition")
    path = [end]
    for n in range(count, 0, -1):
        path.append(parent[n, path[-1]])
    return path[::-1], prev[end]


def local(anchors, effects, omega=.1, limit=128, residual=None):
    """D2、式 4。单个动力学成员的候选池，输入是已算好的 A、D。"""
    n = len(anchors)
    if not n or len(effects) != n or limit < 1 or not 0 <= omega <= 1:
        raise ValueError("invalid pool")
    residual = [0.] * n if residual is None else residual
    if len(residual) != n:
        raise ValueError("one residual per candidate")
    ids = sorted(range(n), key=anchors.__getitem__)[:limit]
    aa, dd = ([xs[i] for i in ids] for xs in (anchors, effects))
    ma, md = mean(aa), mean(dd)
    sa, sd = max(EPS, pstdev(aa)), max(EPS, pstdev(dd))
    costs = list(anchors)
    for i in ids:
        scaled = ma + sa * min(2., max(-2., (effects[i] - md) / sd))
        costs[i] = max(0., (1 - omega) * anchors[i] + omega * scaled)
    return [x + r for x, r in zip(costs, residual)]


def high(goal, rho, weight=.2, barrier=.1, threshold=.6):
    """式 6。权重与阈值为算例取值。"""
    return (goal - weight * log(max(EPS, rho))
            + barrier * max(0., threshold - rho) / max(1 - threshold, .001))


def demo():
    f = cdf(HAZARDS)
    assert isclose(f[-1], .664) and isclose(exp(-nll(HAZARDS, 3, True)), .224)
    assert isclose(exp(-nll(HAZARDS, 3, False)), .336)
    print("累计命中概率", [round(p, 3) for p in f])
    raw, score, rho = am_scores([[0., 0.], [0., 0.]])
    assert isclose(raw, .75) and isclose(exp(score), rho) and isclose(rho, .75)
    raw, score, rho = am_scores([[0., 0.], [2., 2.]], a=1.3, b=-.25)
    assert isclose(raw, 1 - (1 + exp(1))**-2) and 0 < exp(score) < rho < 1
    path, best = segment({e: log(q) for e, q in EDGES.items()}, 6, 2, 2, 4)
    assert path == [0, 3, 6] and isclose(exp(best), prod([.7, .8]))
    print("最优边界", path, "分数取指数", round(exp(best), 3))
    costs = local(ANCHORS, EFFECTS)
    assert local(ANCHORS, EFFECTS, omega=0) == list(ANCHORS)
    assert local(ANCHORS, EFFECTS, limit=2)[2:] == list(ANCHORS[2:])
    assert costs.index(min(costs)) == 1
    print("局部代价", [round(x, 4) for x in costs])
    values = [high(*p) for p in PLANS]
    assert values[1] < values[0] and high(.2, 0) > high(.2, 1)
    print("高层代价", [round(x, 4) for x in values])


if __name__ == "__main__":
    demo()
