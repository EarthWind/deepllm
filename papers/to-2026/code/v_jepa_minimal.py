"""V-JEPA 最小演示（零依赖，纯 Python 标准库）。

对应论文：Bardes et al., Revisiting Feature Prediction for Learning Visual
Representations from Video (arXiv:2404.08471, 2024)。

这里不训练 ViT，只把论文里能“数出来”的机制跑一遍：
  1. 视频切 token：16 帧 × 224 × 224，用 2×16×16 的时空块切成 8×14×14 = 1568 个 token（附录 B、图 7）。
  2. 3D multi-block 掩码：按官方 MaskCollator 的做法采 short-range（8 块 × 0.15）和
     long-range（2 块 × 0.7）两种掩码，块在时间上贯穿整段视频；统计平均掩码率（论文说约 90%）
     和截到批内最短后的上下文、目标长度。
  3. 为什么要遮大块：比较 random-tube[0.9] 与 multi-block 下，被遮 token 离最近可见 token 有多远。
     离得越近，越能靠“抄邻居”猜出答案（论文 §3.2 所说的信息泄漏）。
  4. L1 损失与最优预测器：L1 下最优常数预测是中位数，L2 下是均值（§3.1 的理论动机）。
  5. 调度器拉长 25%：学习率、权重衰减、EMA 动量都按 112,500 步计算，但只训到 90,000 步，
     看训练结束时它们停在哪里（附录 C）。
  6. 预训练看过多少样本：批大小 × 步数，对上表 5、表 15、表 16 的 270M / 210M。
所有数字都是示意，不是论文结果。
"""

import math
import random

T_FRAMES, RES, PATCH, TUBELET = 16, 224, 16, 2
D = T_FRAMES // TUBELET   # 8 个时间位置
H = W = RES // PATCH      # 14 × 14 个空间位置


# ---------------------------------------------------------------- 2. 3D multi-block 掩码
def block_size(rng, spatial_scale, aspect=(0.75, 1.5), h=H, w=W):
    """官方 _sample_block_size：同一批次内所有块大小相同，只有位置不同。"""
    keep = int(h * w * spatial_scale)
    ar = rng.uniform(*aspect)
    bh = min(h, int(round(math.sqrt(keep * ar))))
    bw = min(w, int(round(math.sqrt(keep / ar))))
    return bh, bw


def sample_mask(rng, n_blocks, size, h=H, w=W, d=D):
    """n_blocks 个空间块的并集，时间上贯穿全部 d 个位置（temporal_scale = 1.0）。返回被遮 token 下标集合。"""
    bh, bw = size
    spatial = set()
    for _ in range(n_blocks):
        top, left = rng.randint(0, h - bh), rng.randint(0, w - bw)
        spatial |= {(top + i) * w + left + j for i in range(bh) for j in range(bw)}
    return {t * h * w + s for t in range(d) for s in spatial}


def batch_stats(rng, n_blocks, scale, batch):
    """一个批次：同一个块大小，每个样本各自采位置；返回截断前后的平均上下文、目标长度。"""
    size = block_size(rng, scale)
    masks = [sample_mask(rng, n_blocks, size) for _ in range(batch)]
    L = D * H * W
    ctx = [L - len(m) for m in masks]
    tgt = [len(m) for m in masks]
    return sum(tgt) / batch / L, sum(ctx) / batch, min(ctx), sum(tgt) / batch, min(tgt)


def show_frame(masked, h=H, w=W):
    return "\n".join("".join("#" if r * w + c in masked else "." for c in range(w)) for r in range(h))


# ---------------------------------------------------------------- 3. 信息泄漏：离最近可见 token 多远
def nearest_visible(masked, h=H, w=W, d=D):
    """被遮 token 到最近可见 token 的平均切比雪夫距离（时空三维）。"""
    visible = [(t, r, c) for t in range(d) for r in range(h) for c in range(w)
               if t * h * w + r * w + c not in masked]
    if not visible:
        return float("inf")
    total = 0
    for k in masked:
        t, rest = divmod(k, h * w)
        r, c = divmod(rest, w)
        total += min(max(abs(t - vt), abs(r - vr), abs(c - vc)) for vt, vr, vc in visible)
    return total / len(masked)


def random_tube(rng, ratio=0.9, h=H, w=W, d=D):
    """random-tube[r]：随机去掉比例 r 的空间位置，时间上贯穿。"""
    spatial = set(rng.sample(range(h * w), int(ratio * h * w)))
    return {t * h * w + s for t in range(d) for s in spatial}


def random_token(rng, ratio=0.9, h=H, w=W, d=D):
    """对照：逐个 token 随机遮（不贯穿时间），VideoMAE 之前的图像式做法。"""
    return set(rng.sample(range(d * h * w), int(ratio * d * h * w)))


# ---------------------------------------------------------------- 4. L1 与最优预测器
def best_constant(ys, loss):
    """在 ys 的取值范围里网格搜索使平均损失最小的常数预测。"""
    lo, hi = min(ys), max(ys)
    grid = [lo + (hi - lo) * i / 2000 for i in range(2001)]
    return min(grid, key=lambda p: sum(loss(p - y) for y in ys) / len(ys))


# ---------------------------------------------------------------- 5. 调度器
def lr_at(step, warmup=12000, t_max=112500, start=2e-4, ref=6.25e-4, final=1e-6):
    """官方 WarmupCosineSchedule：线性预热，然后余弦衰减到 final。"""
    if step < warmup:
        return start + step / warmup * (ref - start)
    p = (step - warmup) / (t_max - warmup)
    return max(final, final + (ref - final) * 0.5 * (1 + math.cos(math.pi * p)))


def wd_at(step, t_max=112500, ref=0.04, final=0.4):
    """官方 CosineWDSchedule：余弦曲线从 0.04 升到 0.4（附录正文写的是“线性”）。"""
    return min(final, final + (ref - final) * 0.5 * (1 + math.cos(math.pi * step / t_max)))


def ema_at(step, t_max=112500, start=0.998, end=1.0):
    return start + step * (end - start) / t_max


def main():
    print("1) 视频切 token（附录 B）")
    print(f"   输入 {T_FRAMES} 帧 × {RES} × {RES} × 3，时空块 {TUBELET} × {PATCH} × {PATCH}")
    print(f"   → {D} × {H} × {W} = {D * H * W} 个 token；每帧 {H * W} 个空间位置")
    print(f"   16 帧、步长 4 → 覆盖 64 帧原视频，30 fps 下约 {64 / 30:.1f} 秒")

    rng = random.Random(0)
    print("\n2) 3D multi-block 掩码（# = 被遮，即要预测的 y；. = 可见，即上下文 x；每个时间位置都一样）")
    for name, n, s in [("short-range：8 块 × 0.15", 8, 0.15), ("long-range：2 块 × 0.7", 2, 0.7)]:
        size = block_size(rng, s)
        m = sample_mask(rng, n, size)
        print(f"   {name}，块大小 {size[0]}×{size[1]}，本次遮掉 {len(m) / (D * H * W):.0%}")
        print("   " + show_frame({k for k in m if k < H * W}).replace("\n", "\n   "))
    print("   2000 个批次（每卡 24 个样本，对应官方 128 卡 × 24 = 3072）的平均：")
    for name, n, s in [("short-range", 8, 0.15), ("long-range", 2, 0.7)]:
        rows = [batch_stats(random.Random(i), n, s, 24) for i in range(2000)]
        avg = lambda k: sum(r[k] for r in rows) / len(rows)
        print(f"   {name:<11s} 掩码率 {avg(0):.0%}；上下文平均 {avg(1):.0f} 个 token，截到批内最短后 {avg(2):.0f}；"
              f"目标平均 {avg(3):.0f}，截断后 {avg(4):.0f}")
    print("   官方 collator 把上下文和目标都截到批内最短：有一小部分被遮的 token 实际不算损失")

    print("\n3) 遮法与信息泄漏：被遮 token 到最近可见 token 的平均距离（单位：token，越小越容易“抄邻居”）")
    rng = random.Random(1)
    cases = [("逐 token 随机 90%", lambda r: random_token(r)),
             ("random-tube[0.9]", lambda r: random_tube(r)),
             ("multi-block short", lambda r: sample_mask(r, 8, block_size(r, 0.15))),
             ("multi-block long", lambda r: sample_mask(r, 2, block_size(r, 0.7)))]
    for name, fn in cases:
        vals = [nearest_visible(fn(rng)) for _ in range(20)]
        print(f"   {name:<18s} {sum(vals) / len(vals):.2f}")
    print("   随机遮的 token 几乎都紧挨着可见 token（距离≈1）；大块遮挡迫使模型从远处推断")

    print("\n4) L1 与 L2 的最优常数预测（§3.1：L1 下最优预测器是条件中位数）")
    rng = random.Random(2)
    ys = [rng.gauss(-1, 0.2) for _ in range(70)] + [rng.gauss(2, 0.2) for _ in range(30)]
    p1 = best_constant(ys, abs)
    p2 = best_constant(ys, lambda e: e * e)
    med = sorted(ys)[len(ys) // 2]
    mean = sum(ys) / len(ys)
    print(f"   两团目标：70% 在 −1 附近，30% 在 +2 附近")
    print(f"   L1 最优 {p1:+.2f}（中位数 {med:+.2f}）；L2 最优 {p2:+.2f}（均值 {mean:+.2f}）")
    print(f"   L1 的预测落在一团数据上，L2 的预测落在两团中间、哪个都不像")

    print("\n5) 调度器按 112,500 步计算，只训 90,000 步（附录 C：“scale all schedules 25% beyond”）")
    for step in [0, 12000, 45000, 90000, 112500]:
        tag = "  ← 训练在这里停止" if step == 90000 else ("  （从未到达）" if step == 112500 else "")
        print(f"   第 {step:>6d} 步：lr {lr_at(step):.2e}  wd {wd_at(step):.3f}  EMA m {ema_at(step):.5f}"
              f"（平均记忆约 {'∞' if ema_at(step) >= 1 else f'{1 / (1 - ema_at(step)):.0f}'} 步）{tag}")

    print("\n6) 预训练看过多少样本（表 5、15、16）")
    for name, bs in [("ViT-L/16、ViT-H/16", 3072), ("ViT-H/16-384", 2400)]:
        n = bs * 90000
        print(f"   {name:<16s} {bs} × 90,000 = {n / 1e6:.0f}M 个片段")
    print("   对照：VideoMAE ViT-L 410M，OmniMAE 2400M，VideoMAEv2 1600M，DINOv2 1900M，OpenCLIP 39000M")


if __name__ == "__main__":
    main()
