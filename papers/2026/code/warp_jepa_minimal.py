"""WARP-JEPA v1 机制练习，Python 3.9+，仅标准库。

一维冻结动力学，手写候选头代替 Transformer 和 MLP。展示式 1–5 的
候选、打分、分层交接和梯度，不使用论文权重或环境，不预测基准成绩。
"""
from dataclasses import dataclass
from math import isclose
from statistics import mean


@dataclass(frozen=True)
class Plan:
    actions: tuple
    states: tuple  # 包含起点，states[1] 对应父层交给下层的目标
    cost: float


def rollout(start, actions):
    """手写的同尺度单步预测器 P(z, a) = z + a。"""
    states = [start]
    for action in actions:
        states.append(states[-1] + action)
    return tuple(states)


def propose(start, goal, h, gains, warm=()):
    """模拟并行的 K 条轨迹。每步读回各自预测的状态，最终直接复用终点。"""
    if h < 2 or not gains or (warm and len(warm) != h):
        raise ValueError("需要至少两步、一个候选，热启动长度必须等于 h")
    n = len(gains) + int(bool(warm))
    states = [[start] for _ in range(n)]
    actions = [[] for _ in range(n)]
    for t in range(h):
        for k in range(n):
            z = states[k][-1]
            action = gains[k] * (goal - z) / (h - t) if k < len(gains) else warm[t]
            actions[k].append(action)
            states[k].append(z + action)
    return [Plan(tuple(a), tuple(z), (z[-1] - goal) ** 2) for a, z in zip(actions, states)]


def bridge(start, subgoal, macro, candidates, weight=0.2):
    """两块动作拼成一步宏动作。示例中投影为恒等，动作编码为相加。"""
    plans = []
    for pair in candidates:
        if len(pair) != 2:
            raise ValueError("桥接需要两个动作块")
        states = rollout(start, pair)
        terminal = (states[-1] - subgoal) ** 2
        consistency = (sum(pair) - macro) ** 2
        plans.append(Plan(pair, states, terminal + weight * consistency))
    return min(plans, key=lambda p: p.cost)


def training_loss(plans, expert, eps=0.05, bc=0.05):
    """按式 3 的未归一化形式计算，两个最小值可来自不同的候选。"""
    if not plans or any(len(p.actions) != len(expert) for p in plans):
        raise ValueError("缺少候选或示范长度不匹配")
    costs = [p.cost for p in plans]
    errors = [sum((a - b) ** 2 for a, b in zip(p.actions, expert)) for p in plans]
    wta = (1 - eps) * min(costs) + eps * mean(costs)
    return wta + bc * min(errors), costs.index(min(costs)), errors.index(min(errors))


def gradient_check():
    """冻结 P(z,a)=z+a 仍能对输入 a 求导。用中心差分验证一个候选头。"""
    def loss(a):
        return (rollout(1, (a, 2))[-1] - 6) ** 2

    a, delta = 1.0, 1e-5
    analytic = 2 * (1 + a + 2 - 6)
    numeric = (loss(a + delta) - loss(a - delta)) / (2 * delta)
    assert isclose(analytic, numeric, abs_tol=1e-8)
    assert loss(a - 0.1 * analytic) < loss(a)
    return analytic


def main():
    plans = propose(0, 8, 4, (0.5, 1.0, 1.5))
    assert all(p.states == rollout(0, p.actions) for p in plans)
    best = min(plans, key=lambda p: p.cost)
    assert best.states == (0, 2, 4, 6, 8)
    print("顶层预测", best.states, "首个子目标", best.states[1])
    child = bridge(0, best.states[1], best.actions[0], ((0, 0), (1, 1), (2, 1)))
    assert child.actions == (1, 1)
    print("下层执行", child.actions, "到达", child.states[-1])
    # 重新观测后，上一计划去掉已执行的第一个宏动作，作为额外候选。
    next_pool = propose(child.states[-1], 8, 3, (0.5, 1.5), warm=best.actions[1:])
    assert min(next_pool, key=lambda p: p.cost) == next_pool[-1]
    print("再次规划，热启动胜出", next_pool[-1].actions)

    # 终点为 4，示范为 (1, 2)。下标从 0 开始。
    examples = [Plan(a, rollout(0, a), (sum(a) - 4) ** 2)
                for a in ((2, 2), (1, 2), (0, 1))]
    loss, wm_head, bc_head = training_loss(examples, (1, 2))
    assert (wm_head, bc_head) == (0, 1) and isclose(loss, 1 / 6)
    print(f"世界模型选 {wm_head}，模仿项选 {bc_head}，总损失 {loss:.6f}")
    print("冻结预测器的动作梯度", gradient_check())
    # 表 S2、S7。用成功次数算百分点，避免相减两项已经舍入的百分比。
    print(f"AntMaze L2 增量 {(118 - 68) / 150 * 100:.1f} 个百分点")
    print(f"Push-T L2 耗时比（取表中显示值）{25.27 / 1.34:.2f} 倍")


if __name__ == "__main__":
    main()
