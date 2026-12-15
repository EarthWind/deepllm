"""I-JEPA 最小演示（零依赖，纯 Python 标准库）。

对应论文：Assran et al., Self-Supervised Learning from Images with a
Joint-Embedding Predictive Architecture (arXiv:2301.08243, ICCV 2023)。

这里不训练 ViT，只把论文里能“数出来”的机制跑一遍：
  1. multi-block 掩码：在 16x16 的图块网格上采 4 个目标块和 1 个上下文块，
     去掉上下文里与目标重叠的部分，统计上下文平均占比（论文表 6 写的是 0.25）。
  2. 四种掩码策略的上下文占比对比（表 6 的 Avg. Ratio 列）；再按官方 collator 的做法，
     把一个批次里所有上下文截断到批内最短的长度，看占比怎样掉到 0.25 左右。
  3. 损失：只在目标块的图块上算预测表示与目标表示的平方距离，再对 M 个块取平均（式 1）；
     官方代码实际用的是 smooth L1，并先对目标做 layer norm。
  4. EMA 目标编码器：动量从 0.996 线性升到 1.0，目标编码器“记得”多少步以前的上下文编码器。
所有数字都是示意，不是论文结果。
"""

import math
import random

GRID = 16  # 224 / 14 = 16，ViT-H/14 的图块网格


# ---------------------------------------------------------------- 1. multi-block 掩码
def sample_block(rng, scale, aspect, grid=GRID):
    """按面积比例 scale 和长宽比 aspect 采一个矩形块，返回图块下标集合。"""
    s = rng.uniform(*scale)
    ar = rng.uniform(*aspect)
    n = s * grid * grid
    h = max(1, min(grid, round(math.sqrt(n * ar))))
    w = max(1, min(grid, round(math.sqrt(n / ar))))
    top = rng.randint(0, grid - h)
    left = rng.randint(0, grid - w)
    return {(top + i) * grid + (left + j) for i in range(h) for j in range(w)}


def multi_block(rng, n_targets=4, t_scale=(0.15, 0.2), t_aspect=(0.75, 1.5), c_scale=(0.85, 1.0)):
    """论文 §3：4 个目标块 + 1 个上下文块，上下文去掉与任一目标重叠的图块。"""
    targets = [sample_block(rng, t_scale, t_aspect) for _ in range(n_targets)]
    context = sample_block(rng, c_scale, (1.0, 1.0))
    for t in targets:
        context -= t
    return context, targets


def show(context, targets, grid=GRID):
    rows = []
    for i in range(grid):
        row = ""
        for j in range(grid):
            k = i * grid + j
            hit = [n for n, t in enumerate(targets) if k in t]
            row += str(hit[0] + 1) if hit else ("x" if k in context else ".")
        rows.append(row)
    return "\n".join(rows)


# ---------------------------------------------------------------- 2. 四种策略的上下文占比
def rasterized(rng):
    """图切成四个象限，用一个象限预测其余三个。"""
    q = rng.randrange(4)
    half = GRID // 2
    quads = []
    for a in range(2):
        for b in range(2):
            quads.append({(a * half + i) * GRID + b * half + j for i in range(half) for j in range(half)})
    return quads[q], [quads[i] for i in range(4) if i != q]


def single_block(rng):
    """一个占 60% 的目标块，上下文是它的补集。"""
    t = sample_block(rng, (0.6, 0.6), (1.0, 1.0))
    return set(range(GRID * GRID)) - t, [t]


def random_mask(rng):
    """随机 60% 的图块做目标，上下文是补集。"""
    t = set(rng.sample(range(GRID * GRID), int(0.6 * GRID * GRID)))
    return set(range(GRID * GRID)) - t, [t]


def avg_context_ratio(fn, trials=2000, seed=0):
    rng = random.Random(seed)
    return sum(len(fn(rng)[0]) for _ in range(trials)) / trials / (GRID * GRID)


def batch_truncated_ratio(batch=128, batches=100, seed=0):
    """官方 MaskCollator 把同一批次的上下文掩码都截成批内最短长度（cm[:min_keep_enc]），
    这样才能拼成一个张量。每张卡 128 张图时，实际喂给编码器的上下文明显变短。"""
    rng = random.Random(seed)
    out = []
    for _ in range(batches):
        out.append(min(len(multi_block(rng)[0]) for _ in range(batch)) / (GRID * GRID))
    return sum(out) / len(out)


# ---------------------------------------------------------------- 3. 损失（式 1）
def jepa_loss(pred, target, blocks):
    """pred / target: {图块下标: 表示向量}；blocks: M 个目标块。返回 (1/M) Σ_i Σ_{j∈B_i} ||ŝ_j − s_j||²。"""
    total = 0.0
    for b in blocks:
        total += sum(sum((p - t) ** 2 for p, t in zip(pred[j], target[j])) for j in b)
    return total / len(blocks)


def layer_norm(v, eps=1e-6):
    mu = sum(v) / len(v)
    var = sum((x - mu) ** 2 for x in v) / len(v)
    return [(x - mu) / math.sqrt(var + eps) for x in v]


def smooth_l1(a, b, beta=1.0):
    """官方代码 F.smooth_l1_loss 的逐元素形式，再取平均。"""
    out = []
    for x, y in zip(a, b):
        d = abs(x - y)
        out.append(0.5 * d * d / beta if d < beta else d - 0.5 * beta)
    return sum(out) / len(out)


# ---------------------------------------------------------------- 4. EMA 目标编码器
def ema_momentum(step, total, start=0.996, end=1.0):
    return start + (end - start) * step / total


def main():
    rng = random.Random(3)
    context, targets = multi_block(rng)
    print("1) 一次 multi-block 采样（16x16 图块；数字 = 第几个目标块，x = 上下文，. = 都不是）")
    print(show(context, targets))
    print(f"   上下文 {len(context)} 个图块，占 {len(context) / GRID**2:.2f}；"
          f"目标块大小 {[len(t) for t in targets]}")

    print("\n2) 上下文平均占比（2000 次采样；论文表 6 的 Avg. Ratio：0.25 / 0.25 / 0.4 / 0.4）")
    for name, fn in [("multi-block", lambda r: multi_block(r)), ("rasterized", rasterized),
                     ("block", single_block), ("random", random_mask)]:
        print(f"   {name:<12s} {avg_context_ratio(fn):.2f}")
    print("   multi-block 单张图约 0.46，比表 6 高；按官方 collator 截到批内最短后：")
    for b in [16, 64, 128]:
        print(f"   每卡 {b:>3d} 张图  {batch_truncated_ratio(b):.2f}")

    print("\n3) 损失只算目标块上的图块")
    rng = random.Random(0)
    dim = 4
    blocks = [{0, 1, 2}, {5, 6}]
    target = {j: layer_norm([rng.gauss(0, 1) for _ in range(dim)]) for j in range(8)}
    good = {j: [x + rng.gauss(0, 0.1) for x in target[j]] for j in target}
    bad = {j: [rng.gauss(0, 1) for _ in range(dim)] for j in target}
    print(f"   预测接近目标：L2 损失 {jepa_loss(good, target, blocks):.3f}")
    print(f"   随机预测：    L2 损失 {jepa_loss(bad, target, blocks):.3f}")
    print(f"   同一对向量的 smooth L1（官方代码用的）：{smooth_l1(bad[0], target[0]):.3f}")
    const = layer_norm([3.0, 3.0, 3.0, 3.0])
    print(f"   常数表示经过 layer norm 变成 {[round(x, 3) for x in const]}："
          f"layer norm 本身挡不住坍缩，靠的是 EMA 目标编码器 + 预测器的不对称")

    print("\n4) EMA 动量 0.996 → 1.0（假设训练共 300 epoch × 625 步）")
    total = 300 * 625
    for frac in [0.0, 0.5, 0.9, 1.0]:
        m = ema_momentum(int(frac * total), total)
        mem = "∞（不再更新）" if m >= 1.0 else f"约 {1 / (1 - m):.0f} 步"
        print(f"   训练进度 {frac:>4.0%}：m = {m:.4f}，目标编码器的平均记忆 {mem}")


if __name__ == "__main__":
    main()
