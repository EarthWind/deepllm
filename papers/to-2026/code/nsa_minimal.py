"""NSA（Native Sparse Attention）最小演示（零依赖，纯 Python 标准库）。

对应论文：Yuan et al., Native Sparse Attention: Hardware-Aligned and Natively Trainable
Sparse Attention (arXiv:2502.11089v2, 2025)。

这里不训练模型，也不写 GPU kernel，只把论文里能“算出来”的东西跑一遍：
  1. 解码一步要读多少 token：压缩 (s−l)/d + 选择 n·l′ + 滑窗 w，复现表 4 的 2048 / 2560 / 3584 / 5632
     和 4× / 6.4× / 9.1× / 11.6×；再算“32k 序列里按位置平均”的激活 token 数，对上 §4.3 LongBench 的 2560。
  2. 训练 / 预填充的理论计算量：全注意力每个 query 看 t 个 key，NSA 看 N_t 个；按位置求和得到
     理论加速上限，和图 6 实测的 9.0× 前向、6.0× 反向对照。
  3. 式 9：压缩块（l=32, d=16）的注意力分数怎样变成选择块（l′=64）的重要性分数；
     按空间重叠直接算一遍，和式 9 的 1,2,2,2,1 加权对照。
  4. 一个 query 的完整 NSA 前向：在 4096 个 token 里埋一个“针”，看压缩分支能否把针所在的块
     选出来，三个分支的输出和全注意力差多少，被选中的 token 覆盖了全注意力多少权重。
  5. GQA 下为什么要组内共享选择（式 10）：每个头各选各的，组内要读的块是并集；共享分数后只读 n 块。
压缩函数 φ 在这里用均值池化代替（论文是带块内位置编码的可学习 MLP），门控用固定值代替
（论文是 MLP + sigmoid）。所有数字都是示意，除非注明“论文”。
"""

import math
import random

# 论文 §4.1 / §5 的 NSA 超参
L_CMP, STRIDE, L_SLC, N_SLC, WIN = 32, 16, 64, 16, 512
N_FIXED_INIT, N_FIXED_LOCAL = 1, 2        # n = 16 里固定包含 1 个开头块和 2 个本地块


# ---------------------------------------------------------------- 1. 解码一步读多少 token
def nsa_tokens(s, l=L_CMP, d=STRIDE, lp=L_SLC, n=N_SLC, w=WIN):
    """§5.2：最多读 (s−l)/d 个压缩 token、n·l′ 个选择 token、w 个邻近 token（三者分开计数）。"""
    cmp = max(0, (s - l) // d)
    return cmp + min(s, n * lp) + min(s, w)


def part1():
    print("1) 解码一步要读多少 token（表 4）")
    print("   序列长度   全注意力   NSA    预期加速")
    paper = {8192: (2048, "4×"), 16384: (2560, "6.4×"), 32768: (3584, "9.1×"), 65536: (5632, "11.6×")}
    for s in (8192, 16384, 32768, 65536):
        t = nsa_tokens(s)
        print(f"   {s:>8}   {s:>8}   {t:>5}   {s / t:5.1f}×   （论文 {paper[s][0]}，{paper[s][1]}）")
    avg = sum(nsa_tokens(t) for t in range(1, 32769)) / 32768
    print(f"   32k 序列里按位置平均：每个 query 激活约 {avg:.0f} 个 token")
    print("   → 接近 §4.3 给 LongBench 稀疏基线设的预算 2560（论文说这是 NSA 在 32k 下的平均激活数）")
    print("   注：三部分分开计数，滑窗和选择里的 2 个本地块有重叠，实际读到的不同 token 更少一点\n")


# ---------------------------------------------------------------- 2. 训练 / 预填充的理论计算量
def part2():
    print("2) 训练 / 预填充：按位置累加每个 query 看到的 key 数，得到理论加速上限")
    print("   序列长度   全注意力 / NSA   图 6 实测前向   图 6 实测反向")
    meas = {8192: ("2.1×", "1.1×"), 16384: ("3.8×", "2.0×"), 32768: ("6.3×", "3.4×"), 65536: ("9.0×", "6.0×")}
    for s in (8192, 16384, 32768, 65536):
        full = s * (s + 1) / 2
        nsa = sum(nsa_tokens(t) for t in range(1, s + 1))
        print(f"   {s:>8}   {full / nsa:13.1f}×   {meas[s][0]:>12}   {meas[s][1]:>12}")
    print("   前向实测已经很接近按 token 数算的理论上限；反向明显低于它，")
    print("   我的推测：反向要把梯度按被选中的块分散累加回 K/V，访存不如前向规整（论文没有拆开讲反向的瓶颈）\n")


# ---------------------------------------------------------------- 3. 式 9：压缩分数 → 选择分数
def cmp_span(i, l=L_CMP, d=STRIDE):
    """第 i 个压缩块覆盖的 token 区间 [i·d, i·d + l)（0 起）。"""
    return i * d, i * d + l


def slc_score_by_overlap(p_cmp, j, l=L_CMP, d=STRIDE, lp=L_SLC):
    """按“每个长度为 d 的小段”累加覆盖它的压缩块分数（与式 9 的双重求和等价，只是下标从 0 起、按区间对齐）。"""
    total = 0.0
    lo, hi = j * lp, (j + 1) * lp
    for start in range(lo, hi, d):                 # 选择块里的 l′/d = 4 个小段
        for i, p in enumerate(p_cmp):
            a, b = cmp_span(i)
            if a <= start and start + d <= b:      # 这个压缩块完整覆盖该小段
                total += p
    return total


def part3():
    print("3) 式 9：压缩块分数怎样变成选择块分数（l=32, d=16, l′=64）")
    n_cmp = 20
    onehot_weights = []
    for i in range(n_cmp):
        p = [0.0] * n_cmp
        p[i] = 1.0
        onehot_weights.append(slc_score_by_overlap(p, 2))
    nz = [(i, int(w)) for i, w in enumerate(onehot_weights) if w]
    print(f"   选择块 j=2 覆盖 token [128, 192)；对它有贡献的压缩块及权重：{nz}")
    print("   每个选择块含 l′/d = 4 个小段，每个小段被 l/d = 2 个压缩块覆盖 → 5 个压缩块按 1,2,2,2,1 加权")
    print("   （式 9 写成 Σ_m Σ_n p_cmp[(l′/d)·j − m − n]，权重结构相同；下标起点取决于约定）\n")


# ---------------------------------------------------------------- 4. 一个 query 的完整 NSA 前向
def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def softmax(xs):
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    s = sum(e)
    return [x / s for x in e]


def attend(q, ks, vs, scale):
    w = softmax([dot(q, k) * scale for k in ks])
    dim = len(vs[0])
    return [sum(w[i] * vs[i][c] for i in range(len(vs))) for c in range(dim)], w


def cos(a, b):
    return dot(a, b) / math.sqrt(dot(a, a) * dot(b, b))


def part4():
    rng = random.Random(0)
    T, dk = 4096, 16
    scale = 1 / math.sqrt(dk)
    # 背景 key 是随机噪声；在 token 1000–1039 埋一段和 query 很像的“针”
    q = [rng.gauss(0, 1) for _ in range(dk)]
    keys, vals = [], []
    for t in range(T):
        k = [rng.gauss(0, 1) for _ in range(dk)]
        if 1000 <= t < 1040:
            k = [3.0 * x + 0.3 * y for x, y in zip(q, k)]
        keys.append(k)
        vals.append([rng.gauss(0, 1) for _ in range(dk)])
    t_now = T - 1

    # 压缩分支：φ 用均值池化代替；覆盖 [i·d, i·d+l) 的块只在完全落在过去时才可用
    n_cmp = (t_now + 1 - L_CMP) // STRIDE + 1
    kc = [[sum(keys[t][c] for t in range(i * STRIDE, i * STRIDE + L_CMP)) / L_CMP for c in range(dk)] for i in range(n_cmp)]
    vc = [[sum(vals[t][c] for t in range(i * STRIDE, i * STRIDE + L_CMP)) / L_CMP for c in range(dk)] for i in range(n_cmp)]
    o_cmp, p_cmp = attend(q, kc, vc, scale)

    # 选择分支：式 9 得到块分数，固定选开头 1 块 + 最近 2 块，其余按分数取 top-n
    n_blk = (t_now + 1 + L_SLC - 1) // L_SLC
    p_slc = [slc_score_by_overlap(p_cmp, j) for j in range(n_blk)]
    forced = {0, n_blk - 1, n_blk - 2}
    rest = sorted((j for j in range(n_blk) if j not in forced), key=lambda j: -p_slc[j])
    chosen = sorted(forced | set(rest[:N_SLC - len(forced)]))
    idx = [t for j in chosen for t in range(j * L_SLC, min((j + 1) * L_SLC, t_now + 1))]
    o_slc, _ = attend(q, [keys[t] for t in idx], [vals[t] for t in idx], scale)

    # 滑窗分支：最近 w 个 token
    win = list(range(t_now + 1 - WIN, t_now + 1))
    o_win, _ = attend(q, [keys[t] for t in win], [vals[t] for t in win], scale)

    # 门控（论文：MLP + sigmoid，按 token 输出三个门；这里固定为示意值）
    g = {"cmp": 0.3, "slc": 0.6, "win": 0.1}
    o_nsa = [g["cmp"] * a + g["slc"] * b + g["win"] * c for a, b, c in zip(o_cmp, o_slc, o_win)]

    o_full, w_full = attend(q, keys, vals, scale)
    covered = set(idx) | set(win)
    mass = sum(w_full[t] for t in covered)
    needle_blocks = sorted({t // L_SLC for t in range(1000, 1040)})
    print("4) 一个 query 的 NSA 前向（T=4096，针埋在 token 1000–1039）")
    print(f"   压缩 token {n_cmp} 个；选择块 {len(chosen)} 个 = {len(idx)} 个 token；滑窗 {WIN} 个")
    print(f"   针所在的选择块 {needle_blocks} 是否被选中：{all(b in chosen for b in needle_blocks)}")
    print(f"   分数最高的 5 个块：{rest[:5]}")
    print(f"   全注意力权重被“选择 ∪ 滑窗”覆盖了 {mass:.1%}（只算了 {len(covered)} / {T} 个 token）")
    print(f"   与全注意力输出的余弦相似度：选择分支 {cos(o_slc, o_full):.3f}，压缩分支 {cos(o_cmp, o_full):.3f}，"
          f"滑窗分支 {cos(o_win, o_full):.3f}，门控合成 {cos(o_nsa, o_full):.3f}")
    print("   压缩分支自己只给出粗略的答案，但它的注意力分数把针所在的块找了出来；选择分支再在原始 token 上细看\n")


# ---------------------------------------------------------------- 5. GQA：组内共享选择
def part5():
    rng = random.Random(1)
    heads, n_blk = 16, 1024              # 一个 GQA 组 16 个头（论文 §5：h = 16）；64k / 64 = 1024 个选择块
    common = [rng.random() for _ in range(n_blk)]
    per_head = [[0.5 * c + 0.5 * rng.random() for c in common] for _ in range(heads)]
    top = lambda s: set(sorted(range(n_blk), key=lambda j: -s[j])[:N_SLC])
    union = set().union(*(top(s) for s in per_head))
    shared = top([sum(s[j] for s in per_head) for j in range(n_blk)])
    print("5) GQA 组内 16 个头共享一份 KV：选择要不要统一（式 10）")
    print(f"   每个头各选 top-{N_SLC}（Quest 式）：组内要读的块是并集 = {len(union)} 块 = {len(union) * L_SLC} 个 token")
    print(f"   按式 10 把 16 个头的分数相加后统一选：只读 {len(shared)} 块 = {len(shared) * L_SLC} 个 token")
    print(f"   计算量一样（每个头都只算 {N_SLC} 块），但解码的瓶颈是读 KV：读的量差了 {len(union) / len(shared):.1f} 倍")


if __name__ == "__main__":
    part1()
    part2()
    part3()
    part4()
    part5()
