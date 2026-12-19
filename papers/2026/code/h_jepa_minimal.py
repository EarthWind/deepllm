"""H-JEPA v2 数值练习。Python 3.9+，只用标准库。

式 1 的时间对齐、附录 K 的一维投影统计量、式 4–6 的两层规划和式 7。
手写动力学与编码器，用穷举替代梯度优化，仅展示接口和目标，不复现论文成绩。
"""
from itertools import product
from math import cos, dist, exp, isclose, sin
from random import Random


def windows(n, stride=2, width=1):
    """n 个状态与 n-1 个动作。动作从本窗口末尾开始，到下一窗口末尾之前停止。"""
    if min(n, stride, width) < 1 or n < width:
        raise ValueError("需要正步幅和可容纳至少一个窗口的状态序列")
    states = [tuple(range(t, t + width)) for t in range(0, n - width + 1, stride)]
    actions = [tuple(range(u[-1], v[-1])) for u, v in zip(states, states[1:])]
    return states, actions


def clip_length(levels, top=4, stride=2, width=1, block=5):
    """附录 C.1，返回底层状态数、含两个端点的环境步数。"""
    if min(levels, top, stride, width, block) < 1:
        raise ValueError("层数、状态数和各时间参数必须为正")
    n = top
    for _ in range(levels - 1):
        n = (n - 1) * stride + width
    return n, (n - 1) * block + 1


def projected_stat(samples):
    """一维样本的 Epps–Pulley 统计量。完整 SIGReg 还需对随机方向和时间取均值。"""
    n = len(samples)
    total = 0.0
    for j in range(17):
        t = 3 * j / 16
        gaussian = exp(-0.5 * t * t)
        re = sum(cos(t * x) for x in samples) / n
        im = sum(sin(t * x) for x in samples) / n
        weight = (1 if j in (0, 16) else 2) * 3 / 16
        total += weight * gaussian * ((re - gaussian) ** 2 + im**2)
    return n * total


def project(state):
    # 教学设定：上层只保留位置，忽略脚的相位。
    x, _phase = state
    return x


def step(state, action):
    x, phase = state
    return x + action, -phase


def subgoal_cost(rollout, targets, stride=2, beta=0.5):
    """式 5、6 的 w=1 情形。rollout[0] 是起点，targets 从首个未来路标开始。"""
    if stride < 1 or not targets or beta < 0:
        raise ValueError("需正步幅、至少一个路标和非负中间权重")
    if len(rollout) != 1 + stride * len(targets):
        raise ValueError("下层预测步数与上层目标数不匹配")
    errors = [(project(rollout[i * stride]) - q) ** 2
              for i, q in enumerate(targets, start=1)]
    return errors[-1] + beta * sum(errors[:-1])


def plan(start, goal):
    """上层一步对应底层两步。上层搜索两步，底层只追第一处路标。"""
    here = project(start)
    def macro_cost(u):
        return ((here + sum(u) - goal) ** 2, abs(u[0] - u[1]), abs(here + u[0] - goal))

    macro = min(product(range(-2, 3), repeat=2), key=macro_cost)
    subgoal = here + macro[0]

    def cost(actions):
        rollout = [start]
        for action in actions:
            rollout.append(step(rollout[-1], action))
        return (subgoal_cost(rollout, [subgoal]), sum(a * a for a in actions),
                abs(here + actions[0] - subgoal))

    # 平局时优先平滑或省力，再优先早到，避免每次都把移动推迟到下一步。
    return subgoal, min(product((-1, 0, 1), repeat=2), key=cost)


def frechet(path, expert):
    """离散 Fréchet 距离。输入为含原点的累计坐标，允许两条路径的采样时刻错开。"""
    if not path or not expert:
        raise ValueError("路径不能为空")
    prev = [0.0] + [float("inf")] * len(expert)
    for p in path:
        row = [float("inf")]
        for j, q in enumerate(expert, 1):
            row.append(max(dist(p, q), min(prev[j], prev[j - 1], row[-1])))
        prev = row
    return prev[-1]


def fidelity(path, expert):
    if not path or not expert:
        raise ValueError("路径不能为空")
    still = [expert[0]]
    baseline = frechet(still, expert)
    if baseline == 0:
        raise ValueError("静止专家轨迹无法用作归一化分母")
    return 1 - frechet(path, expert) / baseline


def main():
    states, actions = windows(5)
    assert states == [(0,), (2,), (4,)] and actions == [(0, 1), (2, 3)]
    assert windows(6, 2, 2)[1] == [(1, 2), (3, 4)]
    print("状态窗口与动作区间", states, actions)
    lengths = [clip_length(i) for i in range(1, 5)]
    assert lengths == [(4, 16), (7, 31), (13, 61), (25, 121)]
    print("各深度的 (L1 状态数, 含端点长度)", lengths)

    rng = Random(42)
    background = [rng.gauss(0, 1) for _ in range(256)]
    constant = [0.0] * 256
    # 两帧保留完全相同的场景编码，每个时刻仍能通过边际分布检查。
    assert projected_stat(background) < projected_stat(constant)
    print("单方向统计量，常数 / 场景编码",
          round(projected_stat(constant), 3), round(projected_stat(background), 3))
    ratio = projected_stat(background * 4) / projected_stat(background)
    assert isclose(ratio, 4)
    print(f"重复 4 帧后合并检验，统计量为逐时刻检验的 {ratio:.1f} 倍")

    # 目标是第 2 步到达位置 2、第 4 步回到位置 0。静止能匹配终点，不能匹配途中的路标。
    targets = [2, 0]
    detour = [(0, 1), (1, -1), (2, 1), (1, -1), (0, 1)]
    still = [(0, 1)] * 5
    assert subgoal_cost(detour, targets) == subgoal_cost(still, targets, beta=0) == 0
    assert subgoal_cost(still, targets, beta=0.5) == 2
    print("中间路标权重 0.5，往返 / 静止的代价",
          subgoal_cost(detour, targets), subgoal_cost(still, targets))

    state = (0, 1)
    for _ in range(8):
        waypoint, actions = plan(state, 4)
        print(f"当前位置 {state[0]}，子目标 {waypoint}，规划 {actions}，只执行 {actions[0]}")
        state = step(state, actions[0])
        if project(state) == 4:
            break
    assert project(state) == 4

    origin = (0, 0, 0)
    expert = [origin, (0, 0, -1), (1, 0, -1), (1, 0, 0)]
    direct = [origin, expert[-1]]
    scores = [fidelity(path, expert) for path in ([origin], direct, expert)]
    assert isclose(scores[0], 0) and 0 < scores[1] < scores[2] == 1
    print("静止 / 直达 / 示范的保真度", " / ".join(f"{s:.1%}" for s in scores))


if __name__ == "__main__":
    main()
