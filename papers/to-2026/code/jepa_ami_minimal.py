"""A Path Towards Autonomous Machine Intelligence (LeCun, 2022) 的零依赖最小演示。

论文是立场论文，没有实验、也没有官方代码。这里只把文中几个机制写成可运行的小例子，
数字都是玩具设定，不代表论文结果：

1. JEPA 能量（式 10–12）：在表示空间里预测，离散潜变量 z 给出 K 个能量井；
2. 潜变量坍缩（§4.5 的思想实验）：z 的容量不受限时，能量处处为 0；
3. VICReg（§4.5.1）：方差 / 不变 / 协方差三项，坍缩的表示会被方差项惩罚；
4. Mode-2 规划（§3.1.2）：对动作序列做梯度下降，最小化预测状态的代价之和；
5. Mode-2 → Mode-1（§3.1.3）：用规划出的动作训练一个反应式策略（摊销推断）。

运行：python3 jepa_ami_minimal.py
"""
import math
import random


# ---------------------------------------------------------------- 1. JEPA 能量
def enc_x(x):
    """x 的编码器：只保留“车的位置”，丢掉路边的树等无关细节（这里直接取第 0 维）。"""
    return x[0]


def enc_y(y):
    return y[0]


def pred(sx, z):
    """预测器：车到岔路口后，z=0 走左支（位置 -1），z=1 走右支（位置 +1）。"""
    return sx + (-1.0 if z == 0 else 1.0)


def energy(x, y, latents=(0, 1)):
    """F(x, y) = min_z D(s_y, Pred(s_x, z))，D 取平方误差。返回 (能量, 最优 z)。"""
    sx, sy = enc_x(x), enc_y(y)
    best = min(latents, key=lambda z: (sy - pred(sx, z)) ** 2)
    return (sy - pred(sx, best)) ** 2, best


# ---------------------------------------------------------------- 2. 潜变量坍缩
def collapsed_energy(sy):
    """预测器忽略 s_x、直接输出 z；z 与 s_y 同维且不受约束时，取 ž = s_y，能量恒为 0。"""
    z_star = sy
    return (sy - z_star) ** 2


# ---------------------------------------------------------------- 3. VICReg
def mean(v):
    return sum(v) / len(v)


def vicreg(batch_x, batch_y, gamma=1.0, eps=1e-4):
    """batch_*：N 个 d 维向量。返回 (不变项, 方差项, 协方差项)。"""
    n, d = len(batch_x), len(batch_x[0])
    inv = mean([sum((a - b) ** 2 for a, b in zip(u, v)) for u, v in zip(batch_x, batch_y)])

    def var_cov(batch):
        cols = [[row[j] for row in batch] for j in range(d)]
        mus = [mean(c) for c in cols]
        std = [math.sqrt(mean([(e - m) ** 2 for e in c]) + eps) for c, m in zip(cols, mus)]
        var_term = mean([max(0.0, gamma - s) for s in std])
        cov = 0.0
        for i in range(d):
            for j in range(d):
                if i != j:
                    cij = sum((cols[i][k] - mus[i]) * (cols[j][k] - mus[j]) for k in range(n)) / (n - 1)
                    cov += cij ** 2
        return var_term, cov / d

    vx, cx = var_cov(batch_x)
    vy, cy = var_cov(batch_y)
    return inv, vx + vy, cx + cy


# ---------------------------------------------------------------- 4. Mode-2 规划
GOAL = 5.0


def rollout(s0, actions):
    """世界模型 s[t+1] = Pred(s[t], a[t]) = s[t] + a[t]（一维小车）。"""
    states = [s0]
    for a in actions:
        states.append(states[-1] + a)
    return states


def cost(s, a):
    """内在代价：离目标的距离（“饥饿”）+ 用力过猛的“疼痛”。"""
    return (s - GOAL) ** 2 + 0.5 * a ** 2


def total_energy(s0, actions):
    states = rollout(s0, actions)
    return sum(cost(s, a) for s, a in zip(states[1:], actions))


def plan(s0, horizon=5, steps=300, lr=0.05):
    """对动作序列做梯度下降（梯度沿展开的世界模型反传，这里手写解析梯度）。"""
    acts = [0.0] * horizon
    for _ in range(steps):
        states = rollout(s0, acts)
        grads = []
        for t in range(horizon):
            # a[t] 影响 s[t+1..T]，每个 s 的代价梯度 2(s-GOAL)；再加上 a[t] 自身的 1.0*a
            g = sum(2 * (states[k] - GOAL) for k in range(t + 1, horizon + 1)) + 1.0 * acts[t]
            grads.append(g)
        acts = [a - lr * g for a, g in zip(acts, grads)]
    return acts


# ---------------------------------------------------------------- 5. Mode-2 → Mode-1
def distill(samples, steps=2000, lr=0.01):
    """用 (状态, Mode-2 最优首个动作) 训练线性策略 A(s) = k (GOAL - s) + b，最小化平方散度 D。"""
    k, b = 0.0, 0.0
    for _ in range(steps):
        gk = gb = 0.0
        for s, a_star in samples:
            err = k * (GOAL - s) + b - a_star
            gk += 2 * err * (GOAL - s)
            gb += 2 * err
        k -= lr * gk / len(samples)
        b -= lr * gb / len(samples)
    return k, b


def main():
    print("1) JEPA 能量：车在 s_x=0，岔路左支 -1、右支 +1")
    for sy in (-1.0, -0.5, 0.0, 0.5, 1.0, 2.0):
        e, z = energy([0.0, 7.3], [sy, -2.1])     # 第 1 维是“路边的树”，编码器直接丢掉
        print(f"   s_y={sy:+.1f}  F={e:.2f}  ž={z}")

    print("2) 潜变量容量不受限：任意 s_y 的能量都是", {collapsed_energy(v) for v in (-3.0, 0.4, 9.9)})

    random.seed(0)
    xs = [[random.gauss(0, 1) for _ in range(4)] for _ in range(64)]
    ys = [[v + random.gauss(0, 0.1) for v in row] for row in xs]
    const = [[0.3] * 4 for _ in range(64)]
    for name, bx, by in (("正常表示", xs, ys), ("坍缩为常数", const, const)):
        inv, var, cov = vicreg(bx, by)
        print(f"3) VICReg {name}：不变 {inv:.3f}  方差 {var:.3f}  协方差 {cov:.3f}")

    acts = plan(0.0)
    print("4) Mode-2 规划出的动作序列:", [round(a, 2) for a in acts],
          " 总能量", round(total_energy(0.0, acts), 2), "(全 0 动作为", round(total_energy(0.0, [0.0] * 5), 2), ")")
    print("   只执行第一个动作 a[0] =", round(acts[0], 2), "，下一步重新规划（滚动时域 MPC）")

    samples = [(s, plan(s)[0]) for s in (-4.0, -2.0, 0.0, 2.0, 4.0, 6.0)]
    k, b = distill(samples)
    print(f"5) 蒸馏出的 Mode-1 策略 A(s) = {k:.3f}·(GOAL - s) + {b:.3f}")
    for s in (1.0, 3.0):
        print(f"   s={s}: 策略 {k * (GOAL - s) + b:.3f}  vs  Mode-2 {plan(s)[0]:.3f}")


if __name__ == "__main__":
    main()
