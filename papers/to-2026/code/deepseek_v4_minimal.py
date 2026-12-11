"""Dependency-free reference for the core ideas of DeepSeek-V4 (arXiv:2606.19348).

Scalar Python for understanding and testing, not a production kernel.
It checks the following claims of the paper and the official inference code:

1. layer layout and a 1M-context cost ledger (KV cache bytes and attention
   FLOPs) for V4-Pro / V4-Flash vs. DeepSeek-V3.2 and a BF16 GQA8 baseline;
2. CSA overlapped compression (Eq. 9-12): 2m entries -> 1, length n/m,
   block 0 padded with -inf / 0; HCA non-overlapped compression (Eq. 20-23);
3. lightning indexer (Eq. 13-17) + top-k over *complete* preceding blocks,
   concatenated with a sliding window, plus the attention sink (Eq. 27);
4. partial RoPE with the output rotated by position -i: the core-attention
   output depends only on relative positions;
5. mHC (Eq. 1-8): Sinkhorn-Knopp gives doubly stochastic B with spectral norm 1,
   closed under products; unconstrained HC products blow up;
6. Muon's hybrid Newton-Schulz (Eq. 28): 8 + 2 steps push all singular values
   to 1; update RMS rescaled to 0.18 (Algorithm 1);
7. MoE details: Sqrt(Softplus) affinity, hash routing, SwiGLU clamping;
8. multi-teacher on-policy distillation with reverse KL (Eq. 29);
9. why FP4 (E2M1) -> FP8 (E4M3) dequantization can be lossless.

Run:
    python3 papers/to-2026/code/deepseek_v4_minimal.py
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random

Vector = list[float]
Matrix = list[Vector]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def dot(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b))


def softmax(xs: Vector) -> Vector:
    m = max(xs)
    es = [math.exp(x - m) if x != -math.inf else 0.0 for x in xs]
    z = sum(es)
    return [e / z for e in es]


def matmul(a: Matrix, b: Matrix) -> Matrix:
    bt = list(zip(*b))
    return [[dot(row, col) for col in bt] for row in a]


def transpose(a: Matrix) -> Matrix:
    return [list(r) for r in zip(*a)]


def rand_mat(rng: random.Random, n: int, m: int, s: float = 1.0) -> Matrix:
    return [[rng.gauss(0.0, s) for _ in range(m)] for _ in range(n)]


def spectral_norm(a: Matrix, iters: int = 200) -> float:
    """Largest singular value by power iteration on A^T A."""
    ata = matmul(transpose(a), a)
    v = [1.0 + 0.01 * i for i in range(len(ata))]
    for _ in range(iters):
        w = [dot(r, v) for r in ata]
        nrm = math.sqrt(dot(w, w))
        v = [x / nrm for x in w]
    return math.sqrt(dot(v, [dot(r, v) for r in ata]))


def sym_eigvals(a: Matrix, sweeps: int = 60) -> Vector:
    """Eigenvalues of a small symmetric matrix by cyclic Jacobi rotations."""
    n = len(a)
    a = [row[:] for row in a]
    for _ in range(sweeps):
        off = sum(a[i][j] ** 2 for i in range(n) for j in range(n) if i != j)
        if off < 1e-22:
            break
        for p in range(n):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-30:
                    continue
                theta = (a[q][q] - a[p][p]) / (2 * a[p][q])
                t = math.copysign(1.0, theta) / (abs(theta) + math.sqrt(theta * theta + 1))
                c = 1 / math.sqrt(t * t + 1)
                s = t * c
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p], a[k][q] = c * akp - s * akq, s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k], a[q][k] = c * apk - s * aqk, s * apk + c * aqk
    return sorted(a[i][i] for i in range(n))


# ---------------------------------------------------------------------------
# 1. Configurations and the 1M-context cost ledger
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V4Config:
    """Numbers from the paper (Sec. 4.2.1) and the public config.json."""

    name: str
    n_layers: int
    n_heads: int
    index_topk: int
    activated_params: float
    compress_ratios: tuple[int, ...]   # 0 = SWA only, 4 = CSA, 128 = HCA
    head_dim: int = 512                # c: one shared KV head
    rope_dim: int = 64
    index_heads: int = 64
    index_dim: int = 128
    window: int = 128


# config.json lists one extra trailing 0 for the MTP layer; we drop it.
PRO = V4Config("V4-Pro", 61, 128, 1024, 49e9,
               (128, 128) + tuple(4 if i % 2 == 0 else 128 for i in range(59)))
FLASH = V4Config("V4-Flash", 43, 64, 512, 13e9,
                 (0, 0) + tuple(4 if i % 2 == 0 else 128 for i in range(41)))

V32_LAYERS, V32_ACTIVATED = 61, 37e9           # DeepSeek-V3.2 (MLA + DSA)


def layer_counts(cfg: V4Config) -> dict[str, int]:
    return {"CSA": cfg.compress_ratios.count(4), "HCA": cfg.compress_ratios.count(128),
            "SWA": cfg.compress_ratios.count(0)}


def v4_kv_bytes(cfg: V4Config, n: int) -> float:
    """Simplified KV cache size for n tokens (scale factors ignored).

    Main entry: 448 dims FP8 + 64 RoPE dims BF16 = 576 bytes (Sec. 2.3.4).
    CSA indexer key: 128 dims in FP4 = 64 bytes (Sec. 5.2.1).
    Every compressed layer also keeps n_win uncompressed SWA entries.
    """
    main = (cfg.head_dim - cfg.rope_dim) * 1 + cfg.rope_dim * 2
    idx = cfg.index_dim // 2
    total = 0.0
    for r in cfg.compress_ratios:
        total += cfg.window * main
        if r == 4:
            total += (n // 4) * (main + idx)
        elif r == 128:
            total += (n // 128) * main
    return total


def v32_kv_bytes(n: int) -> float:
    """V3.2 assumption: MLA latent 512 FP8 + RoPE 64 BF16, indexer key 128 FP8."""
    return V32_LAYERS * n * (512 + 64 * 2 + 128)


def gqa8_kv_bytes(n_layers: int, n: int) -> float:
    """BF16 GQA with 8 KV heads of dim 128: K and V per layer per token."""
    return n_layers * n * 2 * 8 * 128 * 2


def v4_flops(cfg: V4Config, t: int) -> float:
    """Single-token FLOPs at position t: 2 * activated params + attention.

    Core attention per visible entry: QK over c dims + AV over c dims, all heads.
    Indexer per compressed entry: 64 heads x 128 dims (FP4, counted like FP8).
    """
    per_entry = 4 * cfg.n_heads * cfg.head_dim
    idx_entry = 2 * cfg.index_heads * cfg.index_dim
    attn = 0.0
    for r in cfg.compress_ratios:
        win = min(cfg.window, t)
        if r == 0:
            attn += win * per_entry
        elif r == 4:
            blocks = t // 4
            attn += blocks * idx_entry + (min(cfg.index_topk, blocks) + win) * per_entry
        else:
            attn += (t // 128 + win) * per_entry
    return 2 * cfg.activated_params + attn


def v32_flops(t: int) -> float:
    main_entry = 2 * 128 * (576 + 512)      # MLA in MQA mode
    idx_entry = 2 * 64 * 128
    per_layer = t * idx_entry + min(2048, t) * main_entry
    return 2 * V32_ACTIVATED + V32_LAYERS * per_layer


def grouped_oproj_params(n_heads: int, c: int, d: int, g: int, d_g: int) -> tuple[int, int]:
    direct = n_heads * c * d
    grouped = g * (n_heads * c // g) * d_g + g * d_g * d
    return direct, grouped


# ---------------------------------------------------------------------------
# 2. CSA / HCA token-level compressors (Eq. 9-12 and 20-23)
# ---------------------------------------------------------------------------


def compress_csa(ca: Matrix, cb: Matrix, za: Matrix, zb: Matrix,
                 ba: Matrix, bb: Matrix, m: int) -> tuple[Matrix, list[tuple[Vector, Vector]]]:
    """Overlapped compression: entry i mixes a-part of block i and b-part of block i-1.

    For every channel the softmax runs over 2m logits (Eq. 11). Block 0 has no
    previous block: its b-logits are -inf and its b-values are zeros.
    Trailing tokens (< m) stay uncompressed, like the decode-time state buffer.
    """
    n, c = len(ca), len(ca[0])
    out, weights = [], []
    for i in range(n // m):
        entry, w_a_sum, w_b_sum = [0.0] * c, [0.0] * c, [0.0] * c
        for ch in range(c):
            logits, vals = [], []
            for j in range(m * i, m * (i + 1)):
                logits.append(za[j][ch] + ba[j - m * i][ch])
                vals.append(ca[j][ch])
            for j in range(m * (i - 1), m * i):
                if i == 0:
                    logits.append(-math.inf)
                    vals.append(0.0)
                else:
                    logits.append(zb[j][ch] + bb[j - m * (i - 1)][ch])
                    vals.append(cb[j][ch])
            s = softmax(logits)
            entry[ch] = dot(s, vals)
            w_a_sum[ch], w_b_sum[ch] = sum(s[:m]), sum(s[m:])
        out.append(entry)
        weights.append((w_a_sum, w_b_sum))
    return out, weights


def compress_hca(cv: Matrix, z: Matrix, b: Matrix, m: int) -> Matrix:
    """Non-overlapped compression: softmax over the m' entries of each block."""
    n, c = len(cv), len(cv[0])
    out = []
    for i in range(n // m):
        entry = []
        for ch in range(c):
            s = softmax([z[j][ch] + b[j - m * i][ch] for j in range(m * i, m * (i + 1))])
            entry.append(dot(s, [cv[j][ch] for j in range(m * i, m * (i + 1))]))
        out.append(entry)
    return out


# ---------------------------------------------------------------------------
# 3. Lightning indexer, top-k selector, sliding window and attention sink
# ---------------------------------------------------------------------------


def index_scores(q_heads: Matrix, w_heads: Vector, keys: Matrix) -> Vector:
    """Eq. 16: I_{t,s} = sum_h w_{t,h} * ReLU(q_{t,h} . K_s)."""
    return [sum(w * max(0.0, dot(q, k)) for q, w in zip(q_heads, w_heads)) for k in keys]


def visible_blocks(t: int, m: int) -> int:
    """Blocks fully finished at 0-indexed position t (same rule as the official
    get_compress_topk_idxs: block s is visible iff s < (t + 1) // m)."""
    return (t + 1) // m


def attend_with_sink(q: Vector, entries: Matrix, sink_logit: float) -> tuple[Vector, float]:
    """Eq. 27: exp(z'_h) joins the denominator, so weights sum to < 1."""
    scale = 1.0 / math.sqrt(len(q))
    logits = [dot(q, e) * scale for e in entries]
    mx = max(logits + [sink_logit])
    ex = [math.exp(x - mx) for x in logits]
    denom = sum(ex) + math.exp(sink_logit - mx)
    probs = [e / denom for e in ex]
    out = [sum(p * e[i] for p, e in zip(probs, entries)) for i in range(len(entries[0]))]
    return out, sum(probs)


# ---------------------------------------------------------------------------
# 4. Partial RoPE on the last dims, and the -i rotation of the output
# ---------------------------------------------------------------------------


def rope(x: Vector, pos: float, rope_dim: int, base: float = 10000.0) -> Vector:
    """Rotate the last `rope_dim` dims of x (pairs) by angle pos * freq."""
    y = x[:]
    off = len(x) - rope_dim
    for k in range(rope_dim // 2):
        f = base ** (-2 * k / rope_dim)
        a, b = x[off + 2 * k], x[off + 2 * k + 1]
        cs, sn = math.cos(pos * f), math.sin(pos * f)
        y[off + 2 * k], y[off + 2 * k + 1] = a * cs - b * sn, a * sn + b * cs
    return y


def shared_kv_attention(q: Vector, q_pos: int, kv: Matrix, kv_pos: list[int],
                        rope_dim: int, derotate: bool) -> Vector:
    """Shared-KV MQA: each entry is both key and value. RoPE on q and kv; then
    (optionally) rotate the output by -q_pos, as the paper does."""
    qr = rope(q, q_pos, rope_dim)
    kr = [rope(e, p, rope_dim) for e, p in zip(kv, kv_pos)]
    probs = softmax([dot(qr, k) / math.sqrt(len(q)) for k in kr])
    o = [sum(p * k[i] for p, k in zip(probs, kr)) for i in range(len(q))]
    return rope(o, -q_pos, rope_dim) if derotate else o


# ---------------------------------------------------------------------------
# 5. mHC: Sinkhorn-Knopp projection onto doubly stochastic matrices
# ---------------------------------------------------------------------------


def sinkhorn(b_raw: Matrix, iters: int = 20) -> Matrix:
    """Eq. 8: M0 = exp(B~); M(t) = T_r(T_c(M(t-1)))."""
    mat = [[math.exp(x) for x in row] for row in b_raw]
    n = len(mat)
    for _ in range(iters):
        cols = [sum(mat[i][j] for i in range(n)) for j in range(n)]
        mat = [[mat[i][j] / cols[j] for j in range(n)] for i in range(n)]
        mat = [[x / sum(row) for x in row] for row in mat]
    return mat


def stochastic_error(mat: Matrix) -> float:
    n = len(mat)
    rows = [abs(sum(r) - 1) for r in mat]
    cols = [abs(sum(mat[i][j] for i in range(n)) - 1) for j in range(n)]
    return max(rows + cols)


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


# ---------------------------------------------------------------------------
# 6. Muon: hybrid Newton-Schulz orthogonalisation (Eq. 28, Algorithm 1)
# ---------------------------------------------------------------------------


def ns_step(mat: Matrix, a: float, b: float, c: float) -> Matrix:
    mmt = matmul(mat, transpose(mat))
    p1 = matmul(mmt, mat)
    p2 = matmul(mmt, p1)
    return [[a * x + b * y + c * z for x, y, z in zip(r0, r1, r2)]
            for r0, r1, r2 in zip(mat, p1, p2)]


def singular_values(mat: Matrix) -> Vector:
    return [math.sqrt(max(0.0, e)) for e in sym_eigvals(matmul(mat, transpose(mat)))]


def hybrid_newton_schulz(g: Matrix, fast: int = 8, slow: int = 2) -> list[Matrix]:
    fro = math.sqrt(sum(x * x for r in g for x in r))
    mat = [[x / fro for x in r] for r in g]
    history = [mat]
    for k in range(fast + slow):
        coef = (3.4445, -4.7750, 2.0315) if k < fast else (2.0, -1.5, 0.5)
        mat = ns_step(mat, *coef)
        history.append(mat)
    return history


# ---------------------------------------------------------------------------
# 7. MoE details
# ---------------------------------------------------------------------------


def sqrt_softplus(x: float) -> float:
    return math.sqrt(math.log1p(math.exp(-abs(x))) + max(x, 0.0))


def clamped_swiglu(gate: float, up: float, limit: float = 10.0) -> float:
    """Official Expert.forward: up clamped to [-limit, limit], gate capped at limit."""
    up = max(-limit, min(limit, up))
    gate = min(gate, limit)
    return gate * sigmoid(gate) * up


# ---------------------------------------------------------------------------
# 8. On-policy distillation with reverse KL (Eq. 29)
# ---------------------------------------------------------------------------


def kl(p: Vector, q: Vector) -> float:
    return sum(pi * math.log(pi / qi) for pi, qi in zip(p, q) if pi > 0.0)


def discrete_gauss(mu: float, sigma: float, n: int) -> Vector:
    w = [math.exp(-0.5 * ((i - mu) / sigma) ** 2) + 1e-12 for i in range(n)]
    z = sum(w)
    return [x / z for x in w]


# ---------------------------------------------------------------------------
# 9. FP4 (E2M1) -> FP8 (E4M3) dequantization
# ---------------------------------------------------------------------------


def e4m3_values() -> set[float]:
    vals = set()
    for e in range(16):
        for mnt in range(8):
            if e == 15 and mnt == 7:
                continue                      # NaN encoding
            v = (mnt / 8) * 2.0 ** -6 if e == 0 else (1 + mnt / 8) * 2.0 ** (e - 7)
            vals.add(v)
    return vals


E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def max_absorbable_scale_gap() -> int:
    """Largest k such that every E2M1 value times 2^(6-d), d = 0..k, is an exact
    E4M3 number. The largest sub-block is put at 2^6 so that 6 * 2^6 <= 448."""
    fp8 = e4m3_values()
    k = -1
    while all(v * 2.0 ** (6 - (k + 1)) in fp8 for v in E2M1):
        k += 1
    return k


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> None:
    rng = random.Random(0)
    n_1m = 1 << 20

    # 1 ---------------------------------------------------------------------
    print("1. Layer layout and 1M-context cost ledger (simplified, own estimate)")
    for cfg in (PRO, FLASH):
        cnt = layer_counts(cfg)
        assert sum(cnt.values()) == cfg.n_layers
        print(f"  {cfg.name:<8} layers {cfg.n_layers}: CSA {cnt['CSA']}, HCA {cnt['HCA']}, "
              f"pure SWA {cnt['SWA']}")
    assert layer_counts(PRO) == {"CSA": 30, "HCA": 31, "SWA": 0}
    assert layer_counts(FLASH) == {"CSA": 21, "HCA": 20, "SWA": 2}

    kv32 = v32_kv_bytes(n_1m)
    f32 = v32_flops(n_1m)
    print(f"  V3.2     KV cache @1M: {kv32 / 2**30:6.2f} GiB, FLOPs/token: {f32 / 1e9:7.1f} G")
    for cfg, paper_kv, paper_flops in ((PRO, 0.10, 0.27), (FLASH, 0.07, 0.10)):
        kv = v4_kv_bytes(cfg, n_1m)
        fl = v4_flops(cfg, n_1m)
        gqa = gqa8_kv_bytes(cfg.n_layers, n_1m)
        print(f"  {cfg.name:<8} KV cache @1M: {kv / 2**30:6.2f} GiB "
              f"({kv / kv32:5.1%} of V3.2, paper {paper_kv:.0%}; "
              f"{kv / gqa:4.1%} of BF16 GQA8, paper ~2%)")
        print(f"  {cfg.name:<8} FLOPs/token: {fl / 1e9:7.1f} G ({fl / f32:5.1%} of V3.2, "
              f"paper {paper_flops:.0%})")
        assert abs(kv / gqa - 0.02) < 0.005
        assert abs(kv / kv32 - paper_kv) < 0.02
    entries_swa = PRO.n_layers
    entries_comp = layer_counts(PRO)["CSA"] / 4 + layer_counts(PRO)["HCA"] / 128
    print(f"  per token, SWA entries / compressed entries (Pro): "
          f"{entries_swa / entries_comp:.1f}x  (paper: ~8x)")
    assert 7.5 < entries_swa / entries_comp < 8.5
    lcm = 4 * 128 // math.gcd(4, 128)
    print(f"  KV block = lcm(4,128) = {lcm} tokens -> k1 = {lcm // 4} CSA, k2 = {lcm // 128} HCA entries")
    direct, grouped = grouped_oproj_params(128, 512, 7168, 16, 1024)
    print(f"  grouped output projection (Pro): {direct / 1e6:.0f}M -> {grouped / 1e6:.0f}M "
          f"params per layer ({grouped / direct:.0%})")
    for name, d_ff in (("Pro", 3072), ("Flash", 2048)):
        # per token-expert pair: 6*h*d FLOPs vs 3*h bytes (FP8 dispatch + BF16 combine)
        print(f"  EP overlap bound C/B <= 6hd / 3h = 2d = {2 * d_ff} FLOPs/Byte ({name})")

    # 2 ---------------------------------------------------------------------
    print("\n2. CSA overlapped compression (m = 4) and HCA (m' = 16 in this toy)")
    n, c, m = 18, 3, 4
    ca, cb, za, zb = (rand_mat(rng, n, c) for _ in range(4))
    ba, bb = rand_mat(rng, m, c, 0.1), rand_mat(rng, m, c, 0.1)
    comp, weights = compress_csa(ca, cb, za, zb, ba, bb, m)
    print(f"  n = {n} tokens -> {len(comp)} CSA entries (n // m), {n % m} tail tokens wait in state")
    assert len(comp) == n // m
    w_a0, w_b0 = weights[0]
    print(f"  block 0: weight on previous block = {max(w_b0):.1f} (padded with -inf)")
    assert max(w_b0) == 0.0 and all(abs(x - 1) < 1e-12 for x in w_a0)
    for w_a, w_b in weights:
        assert all(abs(x + y - 1) < 1e-12 for x, y in zip(w_a, w_b))
    w_a2, w_b2 = weights[2]
    print(f"  block 2 mixes tokens 4..11: weight on tokens 4..7 (b-part) per channel = "
          f"{[round(x, 2) for x in w_b2]}")
    assert min(w_b2) > 0.0
    # each entry is a per-channel convex combination -> bounded by inputs
    for i, e in enumerate(comp):
        for ch in range(c):
            pool = [ca[j][ch] for j in range(4 * i, 4 * i + 4)]
            pool += [cb[j][ch] for j in range(4 * i - 4, 4 * i)] if i else [0.0]
            assert min(pool) - 1e-12 <= e[ch] <= max(pool) + 1e-12
    hm = 16
    cv, z = rand_mat(rng, 40, c), [[0.0] * c for _ in range(40)]
    hca = compress_hca(cv, z, [[0.0] * c for _ in range(hm)], hm)
    mean0 = [sum(cv[j][ch] for j in range(hm)) / hm for ch in range(c)]
    print(f"  HCA: 40 tokens -> {len(hca)} entries; equal logits give mean pooling: "
          f"{all(abs(a - b) < 1e-12 for a, b in zip(hca[0], mean0))}")
    assert len(hca) == 40 // hm

    # 3 ---------------------------------------------------------------------
    print("\n3. Lightning indexer + top-k + sliding window + attention sink")
    n, m, d_i, heads, top_k, n_win, t = 64, 4, 8, 4, 4, 8, 50
    idx_keys = rand_mat(rng, n // m, d_i)
    q_heads = rand_mat(rng, heads, d_i)
    w_heads = [abs(rng.gauss(1.0, 0.3)) for _ in range(heads)]
    scores = index_scores(q_heads, w_heads, idx_keys)
    vis = visible_blocks(t, m)
    cand = sorted(range(vis), key=lambda s: scores[s], reverse=True)[:top_k]
    print(f"  query t = {t}: visible compressed blocks 0..{vis - 1} (tokens 0..{vis * m - 1}); "
          f"top-{top_k} = {sorted(cand)}")
    assert all(s < vis for s in cand)
    assert vis * m - 1 < t                   # tokens 48..50 are NOT in any visible block
    window = list(range(t - n_win + 1, t + 1))
    print(f"  sliding window covers tokens {window[0]}..{window[-1]} -> includes the "
          f"unfinished block {vis * m}..{t}")
    assert set(range(vis * m, t + 1)) <= set(window)
    dim = 6
    kv_win = rand_mat(rng, n_win, dim)
    kv_sel = rand_mat(rng, top_k, dim)
    q = [rng.gauss(0, 1) for _ in range(dim)]
    _, mass0 = attend_with_sink(q, kv_win + kv_sel, -1e9)
    _, mass1 = attend_with_sink(q, kv_win + kv_sel, 2.0)
    _, mass2 = attend_with_sink(q, kv_win + kv_sel, 12.0)
    print(f"  attention mass on {n_win}+{top_k} entries: sink -inf {mass0:.3f}, "
          f"sink 2.0 {mass1:.3f}, sink 12.0 {mass2:.4f}")
    assert abs(mass0 - 1) < 1e-9 and mass1 < 1 and mass2 < 0.01

    # 4 ---------------------------------------------------------------------
    print("\n4. Partial RoPE + output rotated by -i -> relative positions only")
    dim, rd = 8, 4
    kv = rand_mat(rng, 5, dim)
    q = [rng.gauss(0, 1) for _ in range(dim)]
    pos = [3, 9, 15, 20, 26]
    base_out = shared_kv_attention(q, 30, kv, pos, rd, True)
    shift_out = shared_kv_attention(q, 30 + 777, kv, [p + 777 for p in pos], rd, True)
    raw_a = shared_kv_attention(q, 30, kv, pos, rd, False)
    raw_b = shared_kv_attention(q, 30 + 777, kv, [p + 777 for p in pos], rd, False)
    d_with = max(abs(a - b) for a, b in zip(base_out, shift_out))
    d_without = max(abs(a - b) for a, b in zip(raw_a, raw_b))
    print(f"  shift all positions by 777: output change with -i rotation {d_with:.1e}, "
          f"without {d_without:.2f}")
    assert d_with < 1e-9 and d_without > 1e-2

    # 5 ---------------------------------------------------------------------
    print("\n5. mHC: Sinkhorn-Knopp -> doubly stochastic residual mapping (n_hc = 4)")
    n_hc = 4
    print(f"  dynamic mixing outputs per layer: (2 + n_hc) * n_hc = {(2 + n_hc) * n_hc}")
    layers = []
    for _ in range(60):
        b_raw = rand_mat(rng, n_hc, n_hc, 1.0)
        layers.append(sinkhorn(b_raw, 20))
    err = max(stochastic_error(b) for b in layers)
    norms = [spectral_norm(b) for b in layers]
    print(f"  after 20 iterations: max |row/col sum - 1| = {err:.1e}, "
          f"spectral norm in [{min(norms):.6f}, {max(norms):.6f}]")
    assert err < 1e-6 and max(norms) < 1 + 1e-6
    prod = layers[0]
    for b in layers[1:]:
        prod = matmul(b, prod)
    print(f"  product of 60 layers: |sum - 1| = {stochastic_error(prod):.1e}, "
          f"spectral norm = {spectral_norm(prod):.6f}, min entry = {min(min(r) for r in prod):.3f}")
    assert stochastic_error(prod) < 1e-5 and spectral_norm(prod) < 1 + 1e-5
    hc_prod = [[1.0 if i == j else 0.0 for j in range(n_hc)] for i in range(n_hc)]
    for _ in range(60):
        raw = [[(1.0 if i == j else 0.0) + rng.gauss(0, 0.35) for j in range(n_hc)]
               for i in range(n_hc)]
        hc_prod = matmul(raw, hc_prod)
    hc_norm = spectral_norm(hc_prod)
    print(f"  unconstrained HC (I + 0.35*noise, illustrative): 60-layer norm = {hc_norm:.2e}")
    assert hc_norm > 100
    a_vals = [sigmoid(rng.gauss(0, 3)) for _ in range(1000)]
    c_vals = [2 * sigmoid(rng.gauss(0, 3)) for _ in range(1000)]
    print(f"  A = sigmoid(.) in ({min(a_vals):.3f}, {max(a_vals):.3f}); "
          f"C = 2*sigmoid(.) in ({min(c_vals):.3f}, {max(c_vals):.3f})")
    assert 0 < min(a_vals) and max(a_vals) < 1 and max(c_vals) < 2

    # 6 ---------------------------------------------------------------------
    print("\n6. Muon: hybrid Newton-Schulz (8 fast steps + 2 stabilising steps)")
    g = rand_mat(rng, 8, 16)
    hist = hybrid_newton_schulz(g)
    for step in (0, 8, 10):
        sv = singular_values(hist[step])
        print(f"  step {step:>2}: singular values in [{sv[0]:.4f}, {sv[-1]:.4f}]")
    sv8, sv10 = singular_values(hist[8]), singular_values(hist[10])
    assert max(abs(s - 1) for s in sv8) > 0.05
    assert max(abs(s - 1) for s in sv10) < 0.01
    only_fast = hybrid_newton_schulz(g, fast=10, slow=0)[-1]
    svf = singular_values(only_fast)
    print(f"  10 fast steps only:  [{svf[0]:.4f}, {svf[-1]:.4f}] (does not settle at 1)")
    o = hist[-1]
    rows, cols = len(o), len(o[0])
    upd = [[x * math.sqrt(max(rows, cols)) * 0.18 for x in r] for r in o]
    rms = math.sqrt(sum(x * x for r in upd for x in r) / (rows * cols))
    print(f"  update * sqrt(max(n, m)) * 0.18 -> RMS = {rms:.4f}")
    assert abs(rms - 0.18) < 0.002

    # 7 ---------------------------------------------------------------------
    print("\n7. MoE: Sqrt(Softplus) affinity, hash routing, SwiGLU clamping")
    for x in (-4.0, 0.0, 4.0, 16.0):
        print(f"  x = {x:5.1f}: sigmoid {sigmoid(x):.3f}   sqrt(softplus) {sqrt_softplus(x):.3f}")
    assert abs(sqrt_softplus(0.0) - math.sqrt(math.log(2))) < 1e-12
    n_exp, k_act, vocab = 16, 6, 50
    table = [rng.sample(range(n_exp), k_act) for _ in range(vocab)]   # tid2eid
    tokens_a, tokens_b = [7, 3, 7, 42], [42, 7, 9, 7]
    route_a = {tok: table[tok] for tok in tokens_a}
    route_b = {tok: table[tok] for tok in tokens_b}
    print(f"  hash layer: token 7 -> experts {sorted(table[7])} in both sequences")
    assert route_a[7] == route_b[7]
    big = clamped_swiglu(1e4, -1e4)
    print(f"  SwiGLU with gate = 1e4, up = -1e4 -> {big:.3f} (bounded by silu(10)*10)")
    assert abs(big) <= 10 * 10 * sigmoid(10) + 1e-9

    # 8 ---------------------------------------------------------------------
    print("\n8. On-policy distillation: reverse KL, multi-teacher, full vocabulary")
    vocab = 21
    teacher = [0.5 * a + 0.5 * b for a, b in zip(discrete_gauss(6, 1.0, vocab),
                                                discrete_gauss(14, 1.0, vocab))]
    grid = [(mu / 4, s / 4) for mu in range(0, 81) for s in range(2, 41)]
    rev = min(grid, key=lambda p: kl(discrete_gauss(p[0], p[1], vocab), teacher))
    fwd = min(grid, key=lambda p: kl(teacher, discrete_gauss(p[0], p[1], vocab)))
    print("  bimodal teacher over 21 tokens (peaks at 6 and 14), single-peak student:")
    print(f"    argmin KL(student||teacher) (reverse): mean {rev[0]:5.2f}, std {rev[1]:.2f} -> mode seeking")
    print(f"    argmin KL(teacher||student) (forward): mean {fwd[0]:5.2f}, std {fwd[1]:.2f} -> mass covering")
    assert min(abs(rev[0] - 6), abs(rev[0] - 14)) < 0.5 and abs(fwd[0] - 10) < 0.5
    assert fwd[1] > 2 * rev[1]
    t1 = softmax([rng.gauss(0, 1.5) for _ in range(6)])
    t2 = softmax([rng.gauss(0, 1.5) for _ in range(6)])
    w1, w2 = 0.7, 0.3
    geo = [a ** w1 * b ** w2 for a, b in zip(t1, t2)]
    geo = [x / sum(geo) for x in geo]
    logits = [0.0] * 6
    for _ in range(3000):                    # gradient descent on the student logits
        p = softmax(logits)
        lg = [w1 * math.log(pi / a) + w2 * math.log(pi / b) for pi, a, b in zip(p, t1, t2)]
        mean_lg = dot(p, lg)
        logits = [x - 0.5 * pi * (l - mean_lg) for x, pi, l in zip(logits, p, lg)]
    student = softmax(logits)
    gap = max(abs(a - b) for a, b in zip(student, geo))
    print(f"  weighted reverse KL (w = 0.7/0.3): student -> normalised geometric mean, "
          f"max diff {gap:.1e}")
    assert gap < 1e-4
    p_s = softmax([rng.gauss(0, 1) for _ in range(8)])
    p_t = softmax([rng.gauss(0, 1) for _ in range(8)])
    exact = kl(p_s, p_t)
    second = sum(p * math.log(p / q) ** 2 for p, q in zip(p_s, p_t))
    print(f"  full-vocab KL = {exact:.4f} (exact); one-sample token estimate "
          f"log(pi_s/pi_t): same mean, variance {second - exact ** 2:.4f}")
    assert second - exact ** 2 > 0

    # 9 ---------------------------------------------------------------------
    print("\n9. FP4 (E2M1) -> FP8 (E4M3) dequantization")
    gap_k = max_absorbable_scale_gap()
    print(f"  FP4 values {E2M1}")
    print(f"  E4M3 absorbs sub-block scale gaps up to 2^{gap_k} exactly "
          f"(own derivation; the paper only says 'a certain threshold')")
    assert gap_k == 14
    assert 0.5 * 2.0 ** (6 - 15) not in e4m3_values()

    print("\nAll checks passed (全部自检通过)")


if __name__ == "__main__":
    main()
