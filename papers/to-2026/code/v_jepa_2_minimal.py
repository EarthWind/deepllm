"""V-JEPA 2 最小演示（零依赖，纯 Python 标准库）。

对应论文：Assran et al., V-JEPA 2: Self-Supervised Video Models Enable Understanding,
Prediction and Planning (arXiv:2506.09985, 2025)。

这里不训练任何网络，只把论文里能“数出来”和能用玩具模型复现的机制跑一遍：
  1. 四个放大要素的累计账（图 3）：84.2 → 88.2。
  2. 渐进分辨率省多少算力（§2.4、图 5 中）：按 token 数和注意力的平方项估算，对照论文的 8.4×。
  3. V-JEPA 2-AC 的输入：每帧 256 个 patch token + 1 个动作 + 1 个状态 token，
     帧级块因果注意力（block-causal）掩码；teacher forcing 损失和两步 rollout 损失各算哪些帧（式 2–4）。
  4. 动作约束是“方盒”不是“L1 球”：论文说每步动作在半径 0.075 的 L1 球里、最大位移约 13 cm；
     只有每轴独立截断（L∞ 方盒，官方代码的做法）才能走到 0.075·√3 ≈ 0.13。
  5. 用 CEM 在玩具世界模型上做 MPC（§3.2、式 5）：每步只执行第一个动作再重规划；
     世界模型对坐标轴有旋转误差时（附录 B.4），距离仍单调下降，但每步走得不是最优。
  6. 规划速度（表 3）：Cosmos 每个动作 4 分钟、V-JEPA 2-AC 16 秒，折算到每次世界模型前向。
所有数字都是示意，不是论文结果；标“论文”的数字直接抄自论文。
"""

import math
import random

# ---------------------------------------------------------------- 1. 放大要素
def scaling_chain():
    base = 84.2  # 论文图 3：ViT-L/16、VM2M、90K 步的 V-JEPA 基线，6 项任务平均
    steps = [("数据 2M → 22M 视频（VM22M）", 1.0),
             ("模型 ViT-L 300M → ViT-g 1B", 1.5),
             ("训练 90K → 252K 步", 0.8),
             ("分辨率 256 → 384、16 → 64 帧", 0.7)]
    acc = base
    print(f"  起点 {acc:.1f}（V-JEPA 配方，ViT-L）")
    for name, d in steps:
        acc += d
        print(f"  + {name:<28s} +{d:.1f} → {acc:.1f}")
    print(f"  累计 +{acc - base:.1f}（论文：88.2，+4.0）")


# ---------------------------------------------------------------- 2. 渐进分辨率
def tokens(frames, res, tubelet=2, patch=16):
    return (frames // tubelet) * (res // patch) ** 2


def progressive_cost():
    lo, hi = tokens(16, 256), tokens(64, 384)
    print(f"  主训练 16 帧 × 256²：{lo} 个 token；冷却 64 帧 × 384²：{hi} 个 token（{hi / lo:.0f} 倍）")
    warm, const, cool = 12_000, 228_000, 12_000  # 论文 §2.4：预热 12K + 恒定 228K + 冷却 12K = 252K
    total = warm + const + cool

    def cost(n, attn_frac):
        # 每个 token 的计算 = 线性部分（MLP、投影）+ 注意力部分（随 n 线性增长）
        # attn_frac：在 n = lo 时注意力占的比例
        return n * ((1 - attn_frac) + attn_frac * n / lo)

    for f in (0.0, 0.1, 0.2):
        full = total * cost(hi, f)
        prog = (warm + const) * cost(lo, f) + cool * cost(hi, f)
        print(f"  注意力在 2048 token 时占 {f:>4.0%}：全程高分辨率 / 渐进 = {full / prog:.1f}×")
    print("  论文图 5（中）：8.4×（文中）或“最多 8×”（图注）；我的粗估在 6.5×–11× 之间，量级一致")


# ---------------------------------------------------------------- 3. AC 预测器的输入与掩码
def block_causal_mask(T, per_frame):
    """官方 build_action_block_causal_attention_mask：同一帧内全连，只能看当前和之前的帧。"""
    n = T * per_frame
    return [[(j // per_frame) <= (i // per_frame) for j in range(n)] for i in range(n)]


def ac_inputs():
    hw = 16 * 16  # 256×256 的帧，patch 16 → 16×16 个 patch；每帧当成 2 帧的“视频”送进编码器
    per = hw + 2  # + 动作 token + 状态 token（不用相机外参时）
    for frames in (16, 8):
        T = frames - 1  # 预测器的输入是前 T 帧，预测后 T 帧
        print(f"  {frames} 帧片段：预测器输入 {T} 帧 × {per} = {T * per} 个 token")
    print("  论文 §3.1 写 4 秒 16 帧；官方 droid-256px-8f.yaml 用 8 帧（2 秒）")
    m = block_causal_mask(3, 3)  # 玩具：3 帧，每帧 3 个 token
    allowed = sum(map(sum, m))
    print(f"  玩具 3 帧 × 3 token 的块因果掩码，允许 {allowed}/{len(m) ** 2} 对：")
    for row in m:
        print("    " + " ".join("■" if v else "·" for v in row))

    # teacher forcing（T=15）：输入真实 z1..z15，逐帧预测 ẑ2..ẑ16
    # rollout（auto_steps=2）：先用真实 z1 预测 ẑ2，再把 ẑ2 当输入预测 ẑ3；只回传一步递归
    print("  teacher forcing：输入 z1…z15（真实），目标 z2…z16")
    print("  rollout（两步）：z1 → ẑ2；[z1, ẑ2] → ẑ3；目标 z2、z3（官方代码 z_ar 两帧都算损失）")


# ---------------------------------------------------------------- 4. L1 球还是方盒
def ball_vs_box():
    r = 0.075
    print(f"  L1 球（|dx|+|dy|+|dz| ≤ {r}）：最大欧氏位移 = {r:.3f} m")
    print(f"  L∞ 方盒（每轴 |d| ≤ {r}）：最大欧氏位移 = {r * math.sqrt(3):.3f} m（论文说“约 13 cm”）")
    print("  官方仓库 notebooks/utils/mpc_utils.py 的 cem 对 x、y、z 各自 clip 到 ±maxnorm：是方盒；姿态三维直接置 0，只规划 xyz + 夹爪")


# ---------------------------------------------------------------- 5. CEM + MPC
def cem(state, goal, model, rng, samples=800, iters=10, topk=10, box=0.075):
    """规划视野 1（论文与官方配置都用 1）：只找下一步动作。能量 = 预测位置到目标的 L1 距离（式 5 的玩具版）。"""
    mu, sd = [0.0, 0.0], [box, box]  # 官方：均值 0，标准差初始化为 maxnorm（论文图 7 写的是单位方差）
    for _ in range(iters):
        cand = []
        for _ in range(samples):
            a = [max(-box, min(box, rng.gauss(mu[k], sd[k]))) for k in range(2)]
            p = model(state, a)
            cand.append((abs(p[0] - goal[0]) + abs(p[1] - goal[1]), a))
        cand.sort(key=lambda c: c[0])
        top = [a for _, a in cand[:topk]]
        new_mu = [sum(a[k] for a in top) / topk for k in range(2)]
        new_sd = [math.sqrt(sum((a[k] - new_mu[k]) ** 2 for a in top) / (topk - 1)) for k in range(2)]
        mu = [0.75 * new_mu[k] + 0.25 * mu[k] for k in range(2)]   # 官方 momentum_mean = 0.25
        sd = [0.05 * new_sd[k] + 0.95 * sd[k] for k in range(2)]   # 官方 momentum_std = 0.95
    return mu


def rotate(v, deg):
    t = math.radians(deg)
    return [v[0] * math.cos(t) - v[1] * math.sin(t), v[0] * math.sin(t) + v[1] * math.cos(t)]


def mpc_demo():
    rng = random.Random(0)
    start, goal = [0.0, 0.0], [0.0, -0.30]  # 目标在 30 cm 外（只在 x-y 平面上）
    for err in (0, 20, 40):
        # 世界模型以为动作 a 会把手移到 state + rot(a, err)；真实世界是 state + a
        model = lambda s, a, e=err: [s[0] + rotate(a, e)[0], s[1] + rotate(a, e)[1]]
        s, trace = start[:], []
        for _ in range(6):
            a = cem(s, goal, model, rng, samples=300)
            s = [s[0] + a[0], s[1] + a[1]]  # 执行第一个动作（真实世界）
            trace.append(math.dist(s, goal))
        print(f"  坐标轴误差 {err:>2d}°：每步后到目标的距离（cm）" + " ".join(f"{d * 100:5.1f}" for d in trace))
    print("  误差越大，每步走得越歪、离目标收得越慢；到达之前距离一直在降（对应论文图 8 和附录 B.4）")
    print("  0° 时第 4 步已到目标，之后只在毫米级来回抖动")


# ---------------------------------------------------------------- 6. 规划速度
def planning_speed():
    cosmos = 4 * 60 / (80 * 10)
    vj = 16 / (800 * 10)
    print(f"  Cosmos：80 样本 × 10 轮 = 800 次前向 / 4 分钟 → 每次约 {cosmos:.2f} 秒（论文表 3）")
    print(f"  V-JEPA 2-AC：800 样本 × 10 轮 = 8000 次前向 / 16 秒 → 每次约 {vj * 1000:.0f} 毫秒")
    print(f"  每次前向快约 {cosmos / vj:.0f} 倍；每个动作快 {240 / 16:.0f} 倍（批量并行，非严格的单次延迟）")
    print("  一次 pick-&-place 18 步：Cosmos 约 72 分钟，V-JEPA 2-AC 约 5 分钟（只算规划时间）")


def main():
    print("1. 四个放大要素（图 3）")
    scaling_chain()
    print("\n2. 渐进分辨率的算力账（§2.4）")
    progressive_cost()
    print("\n3. V-JEPA 2-AC 的输入、块因果掩码与两种损失（§3.1）")
    ac_inputs()
    print("\n4. 每步动作的约束（§4.1）")
    ball_vs_box()
    print("\n5. CEM + MPC，玩具世界模型（§3.2、附录 B.4）")
    mpc_demo()
    print("\n6. 规划速度（表 3）")
    planning_speed()


if __name__ == "__main__":
    main()
