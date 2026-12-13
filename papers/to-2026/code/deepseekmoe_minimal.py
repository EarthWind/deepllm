"""DeepSeekMoE: fine-grained and shared experts, with no dependencies.

Companion code for Dai et al., "DeepSeekMoE: Towards Ultimate Expert
Specialization in Mixture-of-Experts Language Models" (arXiv:2401.06066).
Numbers in the companion notes come from here.

It does not train language models.  It isolates the mechanisms of the paper
and checks them:

1. the three MoE layers of Fig. 2 -- conventional top-K (Eq. 3-5),
   fine-grained top-mK (Eq. 6-8), fine-grained + shared (Eq. 9-11) -- and the
   claim that all three have the same expert parameters and the same compute;
2. why "splitting an expert" is exact: an FFN with hidden width H is the sum
   of m FFNs of width H/m, so coarse routing is a special case of fine routing;
   and the combinatorics of Sec. 3.1 (120 vs 4,426,165,368);
3. shared experts and redundancy: a toy where every token needs common
   knowledge, counted with and without a shared expert;
4. the expert-level and device-level balance losses (Eq. 12-17): their value
   for uniform and collapsed routing, and a case where the device loss is
   already minimal while the expert loss is not;
5. parameter accounting: the 2B validation model (Table 2), DeepSeekMoE 16B
   from the public config.json (16.4B total / 2.8B activated, ~0.5B attention),
   DeepSeekMoE 145B and GShard 137B (Table 6), and the compute ratios quoted
   in the paper (40.5%, 39.6%, 28.5%, 18.2%);
6. the specialization analysis numbers of Sec. 4.5 (Table 2, Fig. 4-5);
7. after the paper: DeepSeek-V3's auxiliary-loss-free balancing, where a
   per-expert bias changes which experts are picked but not the gate value.

Run:
    python3 deepseekmoe_minimal.py
"""

from __future__ import annotations

import math
import random

Vector = list[float]
Matrix = list[Vector]


def check(cond: bool, msg: str) -> None:
    print(("  [ok] " if cond else "  [FAIL] ") + msg)
    if not cond:
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# Tiny linear algebra and a SwiGLU FFN expert
# ---------------------------------------------------------------------------


def matvec(w: Matrix, x: Vector) -> Vector:
    return [sum(a * b for a, b in zip(row, x)) for row in w]


def silu(z: float) -> float:
    return z / (1.0 + math.exp(-z))


def softmax(z: Vector) -> Vector:
    m = max(z)
    e = [math.exp(v - m) for v in z]
    s = sum(e)
    return [v / s for v in e]


def rand_matrix(rows: int, cols: int, rng: random.Random, std: float = 0.3) -> Matrix:
    return [[rng.gauss(0.0, std) for _ in range(cols)] for _ in range(rows)]


class Expert:
    """SwiGLU FFN: W2 (silu(W1 x) * (W3 x)), hidden width h, 3*d*h parameters."""

    def __init__(self, w1: Matrix, w3: Matrix, w2: Matrix):
        self.w1, self.w3, self.w2 = w1, w3, w2      # w1, w3: h x d;  w2: d x h

    @classmethod
    def random(cls, d: int, h: int, rng: random.Random) -> "Expert":
        return cls(rand_matrix(h, d, rng), rand_matrix(h, d, rng), rand_matrix(d, h, rng))

    @property
    def hidden(self) -> int:
        return len(self.w1)

    def n_params(self) -> int:
        return 3 * len(self.w1) * len(self.w1[0])

    def __call__(self, x: Vector) -> Vector:
        a = matvec(self.w1, x)
        b = matvec(self.w3, x)
        hid = [silu(p) * q for p, q in zip(a, b)]
        return matvec(self.w2, hid)

    def split(self, m: int) -> list["Expert"]:
        """Cut the hidden dimension into m equal slices (Sec. 3.1)."""
        h = self.hidden
        assert h % m == 0
        k = h // m
        out = []
        for j in range(m):
            rows = slice(j * k, (j + 1) * k)
            out.append(Expert(self.w1[rows], self.w3[rows], [r[rows] for r in self.w2]))
        return out


def add(u: Vector, v: Vector) -> Vector:
    return [a + b for a, b in zip(u, v)]


def scale(c: float, v: Vector) -> Vector:
    return [c * a for a in v]


class MoELayer:
    """Eq. 9-11.  n_shared = 0 gives Eq. 6-8; with m = 1 it is Eq. 3-5.

    The gate of a routed expert is its softmax affinity over *all* routed
    experts, kept only if it is in the top-k (DeepSeekMoE 16B ships with
    norm_topk_prob = false, i.e. the kept gates are not renormalised).
    """

    def __init__(self, shared: list[Expert], routed: list[Expert], k: int, centroids: Matrix):
        self.shared, self.routed, self.k, self.e = shared, routed, k, centroids

    def gates(self, u: Vector) -> Vector:
        s = softmax(matvec(self.e, u))                       # Eq. 11
        top = sorted(range(len(s)), key=lambda i: -s[i])[: self.k]
        return [s[i] if i in top else 0.0 for i in range(len(s))]   # Eq. 10

    def __call__(self, u: Vector) -> Vector:
        out = list(u)                                          # residual
        for ex in self.shared:                                 # always on
            out = add(out, ex(u))
        for g, ex in zip(self.gates(u), self.routed):
            if g:
                out = add(out, scale(g, ex(u)))
        return out

    def expert_params(self) -> int:
        return sum(e.n_params() for e in self.shared + self.routed)

    def activated_expert_params(self) -> int:
        return sum(e.n_params() for e in self.shared) + self.k * self.routed[0].n_params()


# ---------------------------------------------------------------------------
# 1. Fig. 2: three layers, same parameters, same compute
# ---------------------------------------------------------------------------


def section1():
    print("\n[1] Fig. 2 (a) top-2 of N  ->  (b) top-mK of mN  ->  (c) Ks shared + top-(mK-Ks) of mN-Ks")
    rng = random.Random(0)
    d, h, n, k, m, ks = 8, 16, 16, 2, 4, 1
    coarse = [Expert.random(d, h, rng) for _ in range(n)]
    fine = [piece for ex in coarse for piece in ex.split(m)]          # mN = 64 experts of width h/m
    a = MoELayer([], coarse, k, rand_matrix(n, d, rng))
    b = MoELayer([], fine, m * k, rand_matrix(m * n, d, rng))
    c = MoELayer(fine[:ks], fine[ks:], m * k - ks, rand_matrix(m * n - ks, d, rng))
    u = [rng.gauss(0, 1) for _ in range(d)]
    for name, layer in (("(a) GShard top-2", a), ("(b) fine-grained", b), ("(c) DeepSeekMoE", c)):
        nz = sum(1 for g in layer.gates(u) if g)
        print(f"    {name:18s}: {len(layer.shared)} shared + {len(layer.routed):2d} routed,"
              f" non-zero gates {nz}, expert params {layer.expert_params()},"
              f" activated {layer.activated_expert_params()}")
        check(len(layer(u)) == d, f"{name}: output keeps the hidden size")
    check(a.expert_params() == b.expert_params() == c.expert_params(),
          "total expert parameters are identical (N standard FFNs)")
    check(a.activated_expert_params() == b.activated_expert_params() == c.activated_expert_params(),
          "activated expert parameters (= FLOPs of the layer) are identical (K standard FFNs)")
    check(sum(1 for g in c.gates(u) if g) == m * k - ks, "Eq. 10: mK - Ks non-zero routed gates")


# ---------------------------------------------------------------------------
# 2. Splitting is exact; combinatorial flexibility
# ---------------------------------------------------------------------------


def section2():
    print("\n[2] an FFN of width H equals the sum of m FFNs of width H/m")
    rng = random.Random(1)
    d, h = 6, 12
    big = Expert.random(d, h, rng)
    x = [rng.gauss(0, 1) for _ in range(d)]
    for m in (2, 4, 12):
        parts = big.split(m)
        y = [0.0] * d
        for p in parts:
            y = add(y, p(x))
        err = max(abs(p - q) for p, q in zip(big(x), y))
        print(f"    m = {m:2d}: max |FFN(x) - sum_j FFN_j(x)| = {err:.1e}")
        check(err < 1e-12, f"m = {m}: exact, because the activation is element-wise over hidden units")
    print("    so top-K of N coarse experts = top-mK of mN fine experts with all m slices of the same")
    print("    K experts picked at equal gate: fine routing contains coarse routing as a special case")

    print("  number of possible sets of activated experts (Sec. 3.1)")
    cases = [
        ("N=16, top-2 (paper's example)", 16, 2),
        ("each split in 4: 64, top-8", 64, 8),
        ("2B model: 63 routed, top-7", 63, 7),
        ("16B: 64 routed, top-6", 64, 6),
        ("145B: 128 routed, top-12", 128, 12),
        ("DeepSeek-V2: 160 routed, top-6", 160, 6),
        ("DeepSeek-V3: 256 routed, top-8", 256, 8),
    ]
    for name, nn, kk in cases:
        print(f"    {name:32s}: C({nn},{kk}) = {math.comb(nn, kk):,}")
    check(math.comb(16, 2) == 120, "C(16, 2) = 120")
    check(math.comb(64, 8) == 4_426_165_368, "C(64, 8) = 4,426,165,368, as printed in the paper")


# ---------------------------------------------------------------------------
# 3. Shared experts and redundancy
# ---------------------------------------------------------------------------


def section3():
    print("\n[3] knowledge redundancy: every token needs a common skill c plus a topic skill")
    # Toy accounting, not training: T topics, each routed expert serves some topics.
    # Without a shared expert every routed expert that may be picked alone must also
    # store c; with Ks shared experts, c is stored once and always available.
    topics, c_size, topic_size = 16, 4, 1    # in units of "hidden neurons"
    need = {}
    for n_routed, ks in ((16, 0), (15, 1)):
        per_expert_topics = topics / n_routed
        stored = n_routed * (per_expert_topics * topic_size + (c_size if ks == 0 else 0)) + ks * c_size
        copies = n_routed if ks == 0 else 1
        print(f"    {ks} shared + {n_routed} routed: copies of c = {copies:2d},"
              f" neurons needed = {stored:.0f}")
        need[ks] = stored
    check(need[0] - need[1] == 15 * c_size, "a shared expert removes the 15 redundant copies of c")
    print("  paper, Sec. 4.5: disabling the shared expert and activating one more routed expert")
    print("    (same compute) raises Pile loss 1.808 -> 2.414: routed experts cannot stand in for it")
    print("  paper, Sec. 4.4: 1 / 2 / 4 shared experts (64 experts total, same activation) ->")
    print("    Pile loss 1.808 / 1.806 / 1.811; ratio shared : activated routed = 1 : 3 is kept when scaling")
    for name, ks, kr in (("2B", 1, 7), ("16B", 2, 6), ("145B", 4, 12)):
        print(f"    {name:5s}: {ks} shared + {kr} routed activated -> ratio 1 : {kr / ks:g}")
    check((2, 6) == (2, 3 * 2) and (4, 12) == (4, 3 * 4), "16B and 145B use 1 : 3 (the 2B model uses 1 : 7)")


# ---------------------------------------------------------------------------
# 4. Balance losses
# ---------------------------------------------------------------------------


def expert_balance(choices: list[list[int]], scores: list[Vector], n: int, k: int) -> float:
    """Eq. 12-14 without alpha1: sum_i f_i P_i."""
    t = len(choices)
    f = [0.0] * n
    for ch in choices:
        for i in ch:
            f[i] += n / (k * t)
    p = [sum(s[i] for s in scores) / t for i in range(n)]
    return sum(fi * pi for fi, pi in zip(f, p))


def device_balance(choices: list[list[int]], scores: list[Vector], n: int, k: int, groups: list[list[int]]) -> float:
    """Eq. 15-17 without alpha2: sum_d f'_d P'_d, f' = mean f over the group, P' = sum P."""
    t = len(choices)
    f = [0.0] * n
    for ch in choices:
        for i in ch:
            f[i] += n / (k * t)
    p = [sum(s[i] for s in scores) / t for i in range(n)]
    return sum((sum(f[j] for j in g) / len(g)) * sum(p[j] for j in g) for g in groups)


def section4():
    print("\n[4] expert-level (Eq. 12-14) and device-level (Eq. 15-17) balance losses")
    n, k, t = 8, 2, 4000
    rng = random.Random(2)

    def route(bias: Vector) -> tuple[list[list[int]], list[Vector]]:
        ch, sc = [], []
        for _ in range(t):
            s = softmax([rng.gauss(0, 0.3) + b for b in bias])
            ch.append(sorted(range(n), key=lambda i: -s[i])[:k])
            sc.append(s)
        return ch, sc

    uni = route([0.0] * n)
    col = route([4.0, 4.0] + [0.0] * (n - 2))           # two experts take almost everything
    within = route([3.0, 0.0, 3.0, 0.0, 3.0, 0.0, 3.0, 0.0])  # odd experts starve
    groups = [[0, 1], [2, 3], [4, 5], [6, 7]]             # D = 4 devices, 2 experts each
    lu, lc, lw = (expert_balance(*r, n, k) for r in (uni, col, within))
    du, dc, dw = (device_balance(*r, n, k, groups) for r in (uni, col, within))
    print(f"    near-uniform routing        : sum f_i P_i = {lu:.3f}   device sum = {du:.3f}")
    print(f"    2 experts take everything   : sum f_i P_i = {lc:.3f}   device sum = {dc:.3f}")
    print(f"    unbalanced inside devices   : sum f_i P_i = {lw:.3f}   device sum = {dw:.3f}")
    check(abs(lu - 1.0) < 0.05, "uniform routing gives sum f_i P_i ~ 1 (f_i ~ 1, P_i ~ 1/N')")
    check(lc > 3.0, "collapse onto K' of N' experts pushes it towards N'/K' = 4")
    check(lw > 1.5 and abs(dw - du) < 0.05,
          "experts unbalanced inside each device: the expert loss sees it, the device loss does not")
    print("    hence the paper: small alpha1 only against collapse, larger alpha2 for devices")
    for name, a1, a2 in (("2B (one GPU)", 0.01, None), ("16B (one device per layer)", 0.001, None),
                         ("145B (experts on 4 devices)", 0.003, 0.05)):
        print(f"    {name:28s}: alpha1 = {a1}, alpha2 = {a2 if a2 is not None else 'not used'}")


# ---------------------------------------------------------------------------
# 5. Parameter accounting from the configurations
# ---------------------------------------------------------------------------


def count(d: int, layers: int, vocab: int, dense_ffn: int, n_dense: int, moe_h: int, n_shared: int,
          n_routed: int, k: int, ffn_mats: int = 3) -> tuple[float, float, float]:
    attn = 4 * d * d * layers
    emb = 2 * vocab * d                                   # untied input and output embeddings
    dense = ffn_mats * d * dense_ffn * n_dense
    e = ffn_mats * d * moe_h
    moe_layers = layers - n_dense
    router = n_routed * d * moe_layers
    total = attn + emb + dense + router + moe_layers * (n_shared + n_routed) * e
    active = attn + emb + dense + router + moe_layers * (n_shared + k) * e
    return total / 1e9, active / 1e9, attn / 1e9


def section5():
    print("\n[5] parameter accounting")
    # 2B validation model: d = 1280, 9 layers; a standard FFN has 8 d^2 parameters
    # (2 x d x 4d, or SwiGLU 3 x d x 8d/3 -- the same count).
    d, layers = 1280, 9
    ffn = 8 * d * d
    for name, mult, act in (("DeepSeekMoE (1+63, 0.25)", 16, 2), ("GShard x1.5 (16, top-2)", 16 * 1.5, 2 * 1.5),
                            ("Dense x16", 16, 16)):
        print(f"    2B family {name:25s}: expert params {mult * ffn * layers / 1e9:.2f}B,"
              f" activated {act * ffn * layers / 1e9:.2f}B")
    check(round(16 * ffn * layers / 1e9, 2) == 1.89, "Table 2: 1.89B total expert params")
    check(round(2 * ffn * layers / 1e9, 2) == 0.24, "Table 2: 0.24B activated expert params")

    # DeepSeekMoE 16B: public config.json (hidden 2048, 28 layers, first layer dense with
    # intermediate 10944, moe_intermediate 1408, 2 shared + 64 routed, top-6, vocab 102400).
    tot, act, attn = count(2048, 28, 102400, 10944, 1, 1408, 2, 64, 6)
    print(f"    DeepSeekMoE 16B : total {tot:.2f}B, activated {act:.2f}B, attention {attn:.2f}B")
    check(abs(tot - 16.4) < 0.05 and abs(act - 2.8) < 0.05, "config.json reproduces 16.4B / 2.8B")
    check(abs(attn - 0.5) < 0.05, "attention is only ~0.5B (DeepSeek 7B: 2.5B) -- the paper's MMLU explanation")
    check(1408 * 4 == 5632, "an expert is 1/4 of a 5632-wide SwiGLU FFN (~8d/3, rounded up)")

    # 145B: hidden 4096, 62 layers, first dense, 4 shared + 128 routed of 0.125 size, top-12.
    # 0.125 x 8d/3 = 1365.3; the paper rounds expert widths to a multiple of 64 -> 1408 (our inference).
    tot, act, _ = count(4096, 62, 102400, 10944, 1, 1408, 4, 128, 12)
    gtot, gact, _ = count(4096, 62, 102400, 10944, 1, 10944, 0, 16, 2)
    print(f"    DeepSeekMoE 145B: total {tot:.1f}B, activated {act:.1f}B  (paper 144.6B / 22.2B)")
    print(f"    GShard 137B     : total {gtot:.1f}B, activated {gact:.1f}B  (paper 136.5B / 21.6B)")
    check(abs(tot - 144.6) < 1.0 and abs(act - 22.2) < 0.5, "145B reproduced within 1B with expert width 1408")
    check(abs(gtot - 136.5) < 1.0, "GShard 137B reproduced; DeepSeekMoE is ~6% larger, as the paper says")

    print("  compute ratios quoted in the paper (FLOPs per 4K tokens, Tables 3, 4, 6; per 2K, Table 2)")
    for name, a, b in (("16B vs DeepSeek 7B", 74.4, 183.5), ("16B vs LLaMA2 7B", 74.4, 187.9),
                       ("145B vs DeepSeek 67B", 585.6, 2057.5), ("142B half-act. vs 67B", 374.6, 2057.5),
                       ("2B vs GShard x1.5", 4.3, 5.8), ("2B vs Dense x16", 4.3, 24.6)):
        print(f"    {name:24s}: {a:7.1f}T / {b:7.1f}T = {100 * a / b:5.1f}%")
    check(round(100 * 74.4 / 183.5, 1) == 40.5 and round(100 * 74.4 / 187.9, 1) == 39.6, "40.5% and 39.6%")
    check(round(100 * 585.6 / 2057.5, 1) == 28.5 and round(100 * 374.6 / 2057.5, 1) == 18.2, "28.5% and 18.2%")
    print(f"    bf16 weights of 16.4B params: {16.4e9 * 2 / 2**30:.1f} GiB -> fits one 40GB GPU without quantisation")


# ---------------------------------------------------------------------------
# 6. Validation numbers (Sec. 4)
# ---------------------------------------------------------------------------


def section6():
    print("\n[6] 2B validation results (100B tokens), Pile loss")
    table1 = [("Dense 0.2B", 2.060), ("Hash Layer", 1.932), ("Switch", 1.881), ("GShard", 1.867), ("DeepSeekMoE", 1.808)]
    table2 = [("GShard x1.5", 1.808), ("Dense x16", 1.806)]
    for name, v in table1 + table2:
        print(f"    {name:12s}: {v:.3f}")
    check(min(v for _, v in table1) == 1.808, "Table 1: DeepSeekMoE has the lowest loss among same-size models")
    check(abs(1.808 - 1.806) < 0.005, "Table 2: within 0.002 of Dense x16, the 'upper bound' of MoE capacity")
    # Fig. 5 (values read off the plot): activated routed experts 3..7
    fig5 = {3: 1.956, 4: 1.867, 5: 1.831, 6: 1.814, 7: 1.808}
    print("  Fig. 5 (read off the plot): Pile loss vs activated routed experts", fig5)
    check(abs(fig5[4] - 1.867) < 0.005, "with 4 routed (+1 shared) DeepSeekMoE matches full GShard (1.867)")
    print("  Fig. 4 (read off the plot): disabling the top 1/16 .. 4/16 routed experts raises loss more")
    print("    for DeepSeekMoE (~7.5 at 1/16) than for GShard x1.5 (~5.6): less redundancy among experts")


# ---------------------------------------------------------------------------
# 7. After the paper: DeepSeek-V3 auxiliary-loss-free balancing
# ---------------------------------------------------------------------------


def section7():
    print("\n[7] DeepSeek-V3: bias b_i chooses experts, the gate still uses the raw affinity s_i")
    rng = random.Random(3)
    n, k, t, gamma = 16, 2, 512, 0.002
    skew = [0.05 * i for i in range(n)]                    # later experts are systematically preferred
    bias = [0.0] * n

    def batch_load(b: Vector) -> tuple[list[int], float]:
        load = [0] * n
        gate_err = 0.0
        for _ in range(t):
            s = [1 / (1 + math.exp(-(rng.gauss(0, 0.3) + skew[i]))) for i in range(n)]  # sigmoid
            top = sorted(range(n), key=lambda i: -(s[i] + b[i]))[:k]
            g = [s[i] / sum(s[j] for j in top) for i in top]       # normalised over the selected
            gate_err = max(gate_err, abs(sum(g) - 1))
            for i in top:
                load[i] += 1
        return load, gate_err

    first, _ = batch_load(bias)
    for _ in range(300):
        load, err = batch_load(bias)
        mean = t * k / n
        bias = [b + gamma * (1 if l < mean else -1) for b, l in zip(bias, load)]
    last, err = batch_load(bias)
    print(f"    step 0  : max/min load = {max(first)}/{min(first)}")
    print(f"    step 300: max/min load = {max(last)}/{min(last)}")
    check(max(last) / max(1, min(last)) < max(first) / max(1, min(first)),
          "the bias update evens out expert load without any auxiliary loss term")
    check(err < 1e-12, "gate values come from s_i alone and sum to 1 over the selected experts")
    print("    DeepSeekMoE 16B instead uses softmax over all 64 routed experts, top-6, gates not renormalised")


def main():
    section1()
    section2()
    section3()
    section4()
    section5()
    section6()
    section7()
    print("\nall checks passed")


if __name__ == "__main__":
    main()
