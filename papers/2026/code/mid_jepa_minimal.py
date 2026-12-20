"""Mid-JEPA v1 teaching demo. Python 3.8+, no weights or simulator required.

Scalar toy latents illustrate the tree, loss reduction and feedback timing.
The scores below are published means, not results of training this script.
"""
from collections import defaultdict
from statistics import mean

TASKS = ('PointMaze', 'Ant', 'Cube', 'LIBERO-Goal')
# Table 1. Rows 0..6 use fixed k; row 7 cycles through 6,5,...,0.
NATIVE = [
    (66.00, 85.33, 90.93, 18.67),
    (78.53, 92.53, 96.40, 23.47),
    (81.20, 93.60, 97.87, 25.47),
    (82.00, 94.27, 98.27, 27.27),
    (82.53, 94.80, 98.27, 26.27),
    (83.33, 95.07, 99.07, 25.00),
    (83.60, 95.87, 99.47, 21.80),
    (84.80, 96.00, 99.20, 22.47),
]
# Table 2. Each frozen encoder receives a separately trained common GC head.
GC = {
    'Direct': (59.73, 76.53, 93.60, 32.13),
    'Sequential': (66.93, 92.67, 99.07, 31.73),
    'LeWM': (82.00, 0.00, 58.13, 2.87),
    'DINOv2-S/14': (50.93, 66.00, 1.73, 34.87),
    'Mid-JEPA': (80.93, 94.00, 99.73, 39.80),
}


def midpoint(u, v):
    return (u + v) / 2  # Eq. 3 with the learned residual set to zero.


def training_tree(z, actions, M=midpoint, A=lambda u, v: v-u, S=lambda u, v: v-u):
    """Algorithm S1, one window of standardized scalar actions. No autograd/SIGReg."""
    if len(z) != len(actions) + 1 or not actions:
        raise ValueError('Expected H+1 observations and H positive-length actions')
    levels = {k: defaultdict(list) for k in 'AMS'}
    nodes = []

    def visit(l, r, u, v, depth):
        length = r - l
        pairs = [(z[l], z[r])]
        if depth:
            pairs.append((u, v))
        nodes.append((depth, l, r, u, v))
        first = actions[l]
        levels['A'][depth].append(sum((A(x, y) - first)**2 for x, y in pairs))
        if depth:
            total = sum(actions[l:r])
            levels['S'][depth].append(sum(((S(x, y)-total)/length)**2 for x, y in pairs))
        if length == 1:
            return
        m = (l + r) // 2
        w = M(u, v)
        levels['M'][depth].append((w-z[m])**2)
        visit(l, m, u, w, depth+1)
        visit(m, r, w, v, depth+1)

    visit(0, len(actions), z[0], z[-1], 0)
    losses = {name: mean(mean(vals) for vals in by_depth.values())
              for name, by_depth in levels.items() if by_depth}
    return nodes, losses


def targets(u, v, k, M=midpoint):
    """Eq. 6. Preserve order by concatenating the left and right lists."""
    if k < 0:
        raise ValueError('depth must be nonnegative')
    if k == 0:
        return [v]
    w = M(u, v)
    return targets(u, w, k-1, M) + targets(w, v, k-1, M)


def rollout(x, goal, schedule, budget, M=midpoint):
    """Each action moves at most one unit. Replan only between lists."""
    if not schedule:
        raise ValueError('empty schedule')
    history = []
    cycle = 0
    while x != goal and len(history) < budget:
        k = schedule[cycle % len(schedule)]
        queue = targets(x, goal, k, M)
        for target in queue:
            if x == goal or len(history) >= budget:
                break
            action = max(-1, min(1, target-x))
            history.append((cycle, x, target, action))
            x += action
        cycle += 1
    return history


def tail(lengths, r):
    """Fraction of action positions more than r steps from the next target."""
    return sum(max(0, n-r) for n in lengths) / sum(lengths)


def gain(new, old):
    return mean(a-b for a, b in zip(new, old))


def check():
    for h in range(1, 65):
        nodes, _ = training_tree(list(range(h+1)), [1]*h)
        assert len(nodes) == 2*h-1
        assert sum(r-l > 1 for _, l, r, *_ in nodes) == h-1
    nodes, loss = training_tree([0, 1, 4], [1, 3])
    assert loss == {'A': 5.0, 'M': 1.0, 'S': 1.0}
    assert nodes[1][4] == nodes[2][3] == 2
    assert targets(0, 8, 2) == [2, 4, 6, 8]
    assert targets(0, 8, 0) == [8]
    assert targets(0, 8, 1, lambda u, v: 10) == [10, 8]
    assert [p[2] for p in rollout(0, 8, [2], 5)] == [2, 4, 6, 8, 5]
    assert len(rollout(0, 1, [0], 5)) == 1
    assert sum(2**k for k in range(7)) == 127
    assert tail([2, 2, 2, 2], 2) == 0 and tail([1, 1, 1, 5], 2) == 3/8
    assert round(gain(GC['Mid-JEPA'], GC['Direct']), 1) == 13.1
    assert round(gain(list(map(max, zip(*NATIVE))), NATIVE[0]), 1) == 11.7


if __name__ == '__main__':
    check()
    print('S1 toy losses:', training_tree([0, 1, 4], [1, 3])[1])
    print('plan, observation, target, action:', rollout(0, 8, [2], 5))
    print('GC vs Direct (pp):', round(gain(GC['Mid-JEPA'], GC['Direct']), 4))
    for label, scores in [('fixed k=6', NATIVE[6]), ('PLAN(6)', NATIVE[7]),
                          ('per-task best', list(map(max, zip(*NATIVE))))]:
        print(label, 'vs plan(0) (pp):', round(gain(scores, NATIVE[0]), 4))
