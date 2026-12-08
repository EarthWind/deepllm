#!/usr/bin/env python3
"""Executable teaching examples for "GLU Variants Improve Transformer"
(Noam Shazeer, 2020, arXiv:2002.05202).

Standard library only. What the script checks:

1. The eight FFN variants of Eqs. (2), (3), (6): ReLU / GELU / Swish (two
   matrices) and GLU / Bilinear / ReGLU / GEGLU / SwiGLU (three matrices),
   all without bias, exactly as written in the paper.
2. Parameter and FLOP matching (Section 2 / 3.1): with d_model = 768,
   d_ff = 3072 for two-matrix FFNs and d_ff = 2048 for three-matrix GLU FFNs,
   parameters and multiply-adds per token are identical. Also how LLaMA-style
   models round 2/3 * 4d to a hardware-friendly multiple.
3. What a gate does: the element-wise product makes each hidden unit a
   product of two linear functions of x, i.e. a quadratic form. A toy
   regression on a multiplicative target (y = x0 * x1) shows a tiny SwiGLU /
   Bilinear FFN fitting it far better than a ReLU FFN with the same
   parameter count. This is an illustration, not a result from the paper.
4. Table 1 re-read: improvement of each variant over the ReLU baseline in
   held-out log-perplexity, measured in units of the run-to-run standard
   deviation the paper reports at 65,536 steps.

Run:
    python3 papers/to-2026/code/glu_variants_minimal.py
"""

from __future__ import annotations

import math
import random
from typing import Callable, Dict, List, Tuple

Vec = List[float]
Mat = List[List[float]]


# ---------------------------------------------------------------------------
# 1. Activations and the eight FFN variants (no bias, as in the paper)
# ---------------------------------------------------------------------------

def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def relu(z: float) -> float:
    return z if z > 0 else 0.0


def gelu(z: float) -> float:
    """Exact GELU: z * Phi(z)."""
    return 0.5 * z * (1.0 + math.erf(z / math.sqrt(2.0)))


def swish(z: float, beta: float = 1.0) -> float:
    """Swish_beta(z) = z * sigmoid(beta z); the paper uses beta = 1 (= SiLU)."""
    return z * sigmoid(beta * z)


def identity(z: float) -> float:
    return z


def matvec(x: Vec, W: Mat) -> Vec:
    """x (d_in) times W (d_in x d_out) -> d_out, row-vector convention like the paper."""
    d_out = len(W[0])
    out = [0.0] * d_out
    for i, xi in enumerate(x):
        if xi == 0.0:
            continue
        row = W[i]
        for j in range(d_out):
            out[j] += xi * row[j]
    return out


def ffn_two(x: Vec, W1: Mat, W2: Mat, act: Callable[[float], float]) -> Vec:
    """Eqs. (2)-(3): act(x W1) W2."""
    h = [act(v) for v in matvec(x, W1)]
    return matvec(h, W2)


def ffn_glu(x: Vec, W: Mat, V: Mat, W2: Mat, act: Callable[[float], float]) -> Vec:
    """Eq. (6): (act(x W) ⊗ x V) W2. act = sigmoid/identity/relu/gelu/swish."""
    a = matvec(x, W)
    b = matvec(x, V)
    h = [act(ai) * bi for ai, bi in zip(a, b)]
    return matvec(h, W2)


TWO_MATRIX = {"ReLU": relu, "GELU": gelu, "Swish": swish}
THREE_MATRIX = {"GLU": sigmoid, "Bilinear": identity, "ReGLU": relu, "GEGLU": gelu, "SwiGLU": swish}


def rand_mat(rows: int, cols: int, rng: random.Random, scale: float | None = None) -> Mat:
    s = scale if scale is not None else 1.0 / math.sqrt(rows)
    return [[rng.gauss(0.0, s) for _ in range(cols)] for _ in range(rows)]


def section_variants() -> None:
    print("=" * 72)
    print("1. 八种 FFN 变体（无 bias，按论文式 2、3、6）")
    print("=" * 72)
    print("激活函数在几个点上的取值（Swish 取 β = 1）：")
    print(f"{'z':>6} {'ReLU':>8} {'GELU':>8} {'Swish':>8} {'sigmoid':>8}")
    for z in (-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0):
        print(f"{z:>6.1f} {relu(z):>8.4f} {gelu(z):>8.4f} {swish(z):>8.4f} {sigmoid(z):>8.4f}")
    print("GELU、Swish 在负半轴有小的负值，在 0 附近平滑；ReLU 在 0 处折断。")

    rng = random.Random(0)
    d, d_ff2, d_ff3 = 8, 12, 8          # toy sizes keeping 2*d*12 = 3*d*8
    x = [rng.gauss(0, 1) for _ in range(d)]
    W1, W2a = rand_mat(d, d_ff2, rng), rand_mat(d_ff2, d, rng)
    W, V, W2b = rand_mat(d, d_ff3, rng), rand_mat(d, d_ff3, rng), rand_mat(d_ff3, d, rng)
    print(f"\n玩具尺寸 d_model = {d}：两矩阵 d_ff = {d_ff2}，三矩阵 d_ff = {d_ff3}")
    for name, act in TWO_MATRIX.items():
        y = ffn_two(x, W1, W2a, act)
        print(f"  FFN_{name:<9} 参数 {2 * d * d_ff2:>4}  输出前 3 维 {[round(v, 3) for v in y[:3]]}")
    for name, act in THREE_MATRIX.items():
        y = ffn_glu(x, W, V, W2b, act)
        print(f"  FFN_{name:<9} 参数 {3 * d * d_ff3:>4}  输出前 3 维 {[round(v, 3) for v in y[:3]]}")


# ---------------------------------------------------------------------------
# 2. Parameter / FLOP matching
# ---------------------------------------------------------------------------

def round_up(n: float, multiple: int) -> int:
    return int(multiple * math.ceil(n / multiple))


def section_matching() -> None:
    print("\n" + "=" * 72)
    print("2. 等参数、等计算量：d_ff 乘 2/3")
    print("=" * 72)
    d = 768
    p_two = 2 * d * 3072
    p_three = 3 * d * 2048
    print(f"T5-base 两矩阵 FFN：2 × 768 × 3072 = {p_two:,} 参数/层")
    print(f"GLU 三矩阵 FFN：    3 × 768 × 2048 = {p_three:,} 参数/层")
    print(f"相等：{p_two == p_three}；每 token 乘加次数与参数数相同，所以计算量也相等。")
    print("（逐元素的激活与乘法是 O(d_ff)，相对 O(d·d_ff) 的矩阵乘可以忽略）")

    print("\n后来的模型怎样取 d_ff ≈ (2/3)·4d：")
    rows = [("LLaMA-7B", 4096, 256, 11008), ("LLaMA-13B", 5120, 256, 13824),
            ("LLaMA-65B", 8192, 256, 22016)]
    print(f"{'模型':<11}{'d':>6}{'(2/3)·4d':>12}{'向上取整到 256 的倍数':>22}{'公开配置':>10}")
    for name, dm, mult, official in rows:
        raw = 2 / 3 * 4 * dm
        print(f"{name:<11}{dm:>6}{raw:>12.1f}{round_up(raw, mult):>22}{official:>10}")
    print("三者都和公开配置一致：SwiGLU 的 2/3 规则就是从这篇论文的等参数设定来的。")


# ---------------------------------------------------------------------------
# 3. Why a gate helps: a toy regression with a multiplicative target
# ---------------------------------------------------------------------------

class TinyFFN:
    """1-hidden-layer FFN on R^2 -> R, trained with plain SGD and manual gradients."""

    def __init__(self, kind: str, hidden: int, rng: random.Random):
        self.kind = kind
        self.h = hidden
        s = 0.5
        self.W = [[rng.gauss(0, s) for _ in range(hidden)] for _ in range(2)]
        self.V = [[rng.gauss(0, s) for _ in range(hidden)] for _ in range(2)] if kind != "ReLU" else None
        self.W2 = [rng.gauss(0, s) for _ in range(hidden)]

    def n_params(self) -> int:
        return 2 * self.h + (2 * self.h if self.V is not None else 0) + self.h

    def forward(self, x: Vec):
        a = [x[0] * self.W[0][j] + x[1] * self.W[1][j] for j in range(self.h)]
        if self.kind == "ReLU":
            g = [relu(v) for v in a]
            h = g
            b = None
        else:
            b = [x[0] * self.V[0][j] + x[1] * self.V[1][j] for j in range(self.h)]
            act = swish if self.kind == "SwiGLU" else identity
            g = [act(v) for v in a]
            h = [gi * bi for gi, bi in zip(g, b)]
        y = sum(hj * w for hj, w in zip(h, self.W2))
        return y, a, b, g, h

    def step(self, x: Vec, target: float, lr: float) -> float:
        y, a, b, g, h = self.forward(x)
        err = y - target
        for j in range(self.h):
            dh = err * self.W2[j]
            self.W2[j] -= lr * err * h[j]
            if self.kind == "ReLU":
                da = dh * (1.0 if a[j] > 0 else 0.0)
            else:
                if self.kind == "SwiGLU":
                    s = sigmoid(a[j])
                    dact = s + a[j] * s * (1 - s)
                else:
                    dact = 1.0
                da = dh * b[j] * dact
                db = dh * g[j]
                self.V[0][j] -= lr * db * x[0]
                self.V[1][j] -= lr * db * x[1]
            self.W[0][j] -= lr * da * x[0]
            self.W[1][j] -= lr * da * x[1]
        return 0.5 * err * err


def section_gate_toy() -> None:
    print("\n" + "=" * 72)
    print("3. 门控在做什么：拟合 y = x0 · x1（示意，不是论文实验）")
    print("=" * 72)
    print("GLU 的每个隐单元是两个线性函数的乘积 (x·w)(x·v)，天生能表示二次交互；")
    print("ReLU FFN 只能用折线去拼。参数量对齐：ReLU 隐层 10（3×10），GLU 类隐层 6（5×6），都是 30 个参数。")
    data_rng = random.Random(1)
    train = [[data_rng.uniform(-2, 2), data_rng.uniform(-2, 2)] for _ in range(400)]
    test = [[data_rng.uniform(-2, 2), data_rng.uniform(-2, 2)] for _ in range(400)]
    configs = [("ReLU", 10), ("Bilinear", 6), ("SwiGLU", 6)]
    print(f"{'FFN':<10}{'隐层':>5}{'参数':>6}{'测试 MSE（3 个种子的中位数）':>30}")
    for kind, hidden in configs:
        mses = []
        for seed in range(3):
            rng = random.Random(100 + seed)
            net = TinyFFN(kind, hidden, rng)
            order = list(range(len(train)))
            for epoch in range(60):
                rng.shuffle(order)
                lr = 0.02 if epoch < 40 else 0.005
                for i in order:
                    x = train[i]
                    net.step(x, x[0] * x[1], lr)
            mse = sum((net.forward(x)[0] - x[0] * x[1]) ** 2 for x in test) / len(test)
            mses.append(mse)
        mses.sort()
        print(f"{kind:<10}{hidden:>5}{net.n_params():>6}{mses[1]:>30.4f}")
    print("目标的方差约为 (4/3)^2 ≈ 1.78；门控结构把误差压到远低于 ReLU 的水平。")
    print("这只说明“乘法交互”是门控带来的表达方式，论文本身没有给出机制解释。")


# ---------------------------------------------------------------------------
# 4. Table 1 re-read
# ---------------------------------------------------------------------------

TABLE1: Dict[str, Tuple[float, float, float]] = {
    # name: (65,536-step mean, stddev over 4 runs, 524,288-step)
    "ReLU": (1.997, 0.005, 1.677),
    "GELU": (1.983, 0.005, 1.679),
    "Swish": (1.994, 0.003, 1.683),
    "GLU": (1.982, 0.006, 1.663),
    "Bilinear": (1.960, 0.005, 1.648),
    "GEGLU": (1.942, 0.004, 1.633),
    "SwiGLU": (1.944, 0.010, 1.636),
    "ReGLU": (1.953, 0.003, 1.645),
}


def section_table1() -> None:
    print("\n" + "=" * 72)
    print("4. 重读表 1：相对 ReLU 基线的 log-perplexity 改善")
    print("=" * 72)
    base65, base_sd, base524 = TABLE1["ReLU"]
    print(f"{'FFN':<10}{'65K 步':>8}{'Δ':>8}{'Δ/σ':>7}{'524K 步':>9}{'Δ':>8}{'ppl 比':>8}")
    for name, (m65, sd, m524) in sorted(TABLE1.items(), key=lambda kv: kv[1][2]):
        d65 = m65 - base65
        d524 = m524 - base524
        sigma = max(sd, base_sd)
        ratio = math.exp(d524)
        print(f"{name:<10}{m65:>8.3f}{d65:>+8.3f}{d65 / sigma:>+7.1f}{m524:>9.3f}{d524:>+8.3f}{ratio:>8.3f}")
    print("σ 取该变体与 ReLU 中较大的 65K 步标准差。GLU 系列（含不加激活的 Bilinear）")
    print("全部优于三种单矩阵 FFN；只换激活（GELU、Swish）几乎没有改善。")
    print("ppl 比 = exp(Δ)：GEGLU / SwiGLU 的困惑度约为 ReLU 的 96%。")


def main() -> None:
    section_variants()
    section_matching()
    section_gate_toy()
    section_table1()


if __name__ == "__main__":
    main()
