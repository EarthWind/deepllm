"""Dependency-free reference for the core ideas of DeepSeek-V4.1-Flash (arXiv:2609.19969).

Scalar Python for understanding and testing, not a production kernel.
It checks the following claims of the paper and the official inference code
(huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash, inference/model.py + config.json):

1. layer layout: 2 SWA + 18 encoder CSA2 (m = 2, 3 x [Full + 5 Reuse]) +
   20 decoder CSA2 (m = 1, [Full + 3 Reuse] + 4 x [Reindex + 3 Reuse]),
   derived from kv_source_layers / index_source_layers in config.json;
2. global KV ledger: FP4 main KV (E2M1 + E4M3 scale per 16) + FP4 indexer K
   (E2M1 + E8M0 scale per 32) in the 4 Full layers = 890 bytes / token,
   ~1/4 of V4-Flash (3,514); persistent cache ~1/8 once SWA KV is dropped;
3. FP4 formats: the 448 x 6 = 2688 range vs the sqrt(512) ~ 22.6 bound, and
   the error of per-16 E4M3 scales vs per-32 E8M0 scales;
4. CSA2 compressor: non-overlapping softmax-gated pooling (ratio 2), plain
   projection at ratio 1; incremental decode equals prefill;
5. cross-layer modes Full / Reindex / Reuse + the hierarchical sparse indexer:
   block-max candidate pool (2048 x 8 = 16,384), scored positions per query;
6. CED prefill cost and the tokens SWA replay must recompute (exact vs bounded);
7. a toy stacked-SWA network: bounded replay is approximate; the error at the
   newest position enters from layer 2 on and shrinks when attention decays with distance;
8. Single-Pass mHC: activation traffic (4n+4)d -> (3n+2)d -> (2n+2)d;
9. Sinkhorn-balanced momentum update (Algorithm 1): row RMS = 1, column RMS ~ 1;
10. reasoning-effort penalty k(b) = k0 exp(-(b - b_min) / tau) and the affine
    length law of Appendix C (Eq. 16-17);
11. modality-specific auxiliary-loss-free routing bias.

Run:
    python3 papers/to-2026/code/deepseek_v4_1_flash_minimal.py
"""

from __future__ import annotations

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
    es = [math.exp(x - m) for x in xs]
    z = sum(es)
    return [e / z for e in es]


def rms(xs: Vector) -> float:
    return math.sqrt(sum(x * x for x in xs) / len(xs))


def topk_indices(scores: Vector, k: int) -> list[int]:
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return sorted(i for i in order[:k] if scores[i] != -math.inf)


def section(title: str) -> None:
    print()
    print(title)


# ---------------------------------------------------------------------------
# 1. Layer layout from the public config
# ---------------------------------------------------------------------------

# Values copied from inference/config.json of DeepSeek-V4.1-Flash.
N_LAYERS = 40
COMPRESS_RATIOS = [0, 0] + [2] * 18 + [1] * 20  # trailing three 0s belong to the DSpark drafter
KV_SOURCE_LAYERS = (2, 8, 14, 20)
INDEX_SOURCE_LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)
CANDIDATE_SOURCE_LAYER = 20
CANDIDATE_TOPK_BLOCKS, CANDIDATE_BLOCK_SIZE = 2048, 8
INDEX_TOPK, WINDOW = 512, 128
HEAD_DIM, ROPE_DIM, INDEX_HEAD_DIM = 512, 64, 128


def layer_modes() -> list[str]:
    """SWA / Full / Reindex / Reuse, exactly as Attention.__init__ decides it."""
    modes = []
    for layer in range(N_LAYERS):
        if COMPRESS_RATIOS[layer] == 0:
            modes.append("SWA")
        elif layer in KV_SOURCE_LAYERS:
            modes.append("Full")  # owns main KV + indexer K, runs its own indexer
        elif layer in INDEX_SOURCE_LAYERS:
            modes.append("Reindex")  # reuses KV + indexer K, runs its own indexer Q
        else:
            modes.append("Reuse")  # reuses KV and the latest Top-K indices
    return modes


def demo_layout() -> list[str]:
    section("1. Layer layout from config.json (kv_source_layers / index_source_layers)")
    modes = layer_modes()
    enc, dec = modes[:20], modes[20:]
    short = {"SWA": "S", "Full": "F", "Reindex": "R", "Reuse": "."}
    print("  encoder  0-19 :", "".join(short[m] for m in enc), " (S = SWA only, F = Full, R = Reindex, . = Reuse)")
    print("  decoder 20-39 :", "".join(short[m] for m in dec))
    count = {m: modes.count(m) for m in ("SWA", "Full", "Reindex", "Reuse")}
    print(f"  counts: {count}; layers that own a KV cache: {count['Full']}; layers that run an indexer: "
          f"{count['Full'] + count['Reindex']}")
    # paper, Section 4.2.1
    assert enc[:2] == ["SWA", "SWA"]
    assert enc[2:] == (["Full"] + ["Reuse"] * 5) * 3
    assert dec == ["Full"] + ["Reuse"] * 3 + (["Reindex"] + ["Reuse"] * 3) * 4
    assert count == {"SWA": 2, "Full": 4, "Reindex": 4, "Reuse": 30}
    # CED: the only decoder KV source is layer 20, whose input is the last encoder hidden state H_{L/2}
    assert [l for l in KV_SOURCE_LAYERS if l >= N_LAYERS // 2] == [N_LAYERS // 2]
    print("  decoder KV comes only from layer 20, i.e. from H_{L/2} (CED, Eq. 1)")
    return modes


# ---------------------------------------------------------------------------
# 2. Global KV ledger
# ---------------------------------------------------------------------------


def fp4_bytes(n_values: int, group: int, scale_bytes: int = 1) -> float:
    """FP4 values (half a byte each) plus one 1-byte scale per group."""
    return n_values / 2 + n_values / group * scale_bytes


MAIN_KV_FP4 = fp4_bytes(HEAD_DIM, 16)  # E2M1 + one E4M3 scale per 16 channels
INDEX_K_FP4 = fp4_bytes(INDEX_HEAD_DIM, 32)  # MXFP4: E2M1 + one E8M0 scale per 32
MAIN_KV_V4_FP8 = (HEAD_DIM - ROPE_DIM) * 1 + ROPE_DIM * 2  # V4: FP8 non-RoPE + BF16 RoPE (scales ignored)


def global_kv_bytes_per_token(main_kv: float, share: bool = True) -> float:
    total = 0.0
    for layer, mode in enumerate(layer_modes()):
        if mode == "SWA":
            continue
        if share and mode != "Full":
            continue  # Reindex / Reuse layers read the Full layer's cache
        total += (main_kv + INDEX_K_FP4) / COMPRESS_RATIOS[layer]
    return total


def demo_kv_ledger() -> None:
    section("2. Global KV ledger (bytes per token; own reconstruction of the 890 in the abstract)")
    v41 = global_kv_bytes_per_token(MAIN_KV_FP4)
    print(f"  main KV entry  : 512 x FP4 + 32 x E4M3 scale = {MAIN_KV_FP4:.0f} B")
    print(f"  indexer K entry: 128 x FP4 +  4 x E8M0 scale = {INDEX_K_FP4:.0f} B")
    print(f"  encoder: 3 Full layers x {MAIN_KV_FP4 + INDEX_K_FP4:.0f} B / 2 = {3 * (MAIN_KV_FP4 + INDEX_K_FP4) / 2:.0f} B")
    print(f"  decoder: 1 Full layer  x {MAIN_KV_FP4 + INDEX_K_FP4:.0f} B / 1 = {MAIN_KV_FP4 + INDEX_K_FP4:.0f} B")
    print(f"  total          : {v41:.0f} B / token   (paper: 890)")
    assert v41 == 890

    no_share = global_kv_bytes_per_token(MAIN_KV_FP4, share=False)
    fp8_main = global_kv_bytes_per_token(MAIN_KV_V4_FP8)
    print(f"  without cross-layer sharing (every CSA2 layer keeps its own cache): {no_share:.0f} B "
          f"-> sharing saves {no_share / v41:.1f}x")
    print(f"  with sharing but V4-style FP8/BF16 main KV ({MAIN_KV_V4_FP8} B/entry): {fp8_main:.0f} B "
          f"-> FP4 saves {fp8_main / v41:.2f}x")
    assert 11 < no_share / v41 < 12 and 1.7 < fp8_main / v41 < 1.9

    v4_flash = 3514  # Figure 1(b)
    v1, v32 = 389120, 48068
    print(f"  Figure 1(b): V1 {v1:,} / V3.2 {v32:,} / V4-Flash {v4_flash:,} / V4.1-Flash 890 "
          f"-> {v4_flash / v41:.2f}x vs V4-Flash, {v1 / v41:.0f}x vs V1")
    assert round(v4_flash / v41, 1) == 3.9 and round(v1 / v41) == 437

    gib = 2**30
    n = 2**20
    print(f"  global KV of one 1M-token request: V4.1-Flash {v41 * n / gib:.2f} GiB, V4-Flash {v4_flash * n / gib:.2f} GiB")
    # persistent cache: V4 stores global + SWA (SWA ~ half the capacity); V4.1 stores global only
    v4_persistent = 2 * v4_flash
    print(f"  persistent cache: V4 ~ global + SWA ~ 2 x {v4_flash} ; V4.1 = global only = {v41:.0f} "
          f"-> 1/{v4_persistent / v41:.1f}")
    assert 7.5 < v4_persistent / v41 < 8.5


# ---------------------------------------------------------------------------
# 3. FP4 formats
# ---------------------------------------------------------------------------

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def e4m3_values() -> list[float]:
    """All non-negative finite E4M3 (fn) values: bias 7, 3 mantissa bits, max 448."""
    vals = {0.0}
    for m in range(1, 8):
        vals.add(m / 8 * 2.0**-6)  # subnormals
    for e in range(1, 16):
        for m in range(8):
            if e == 15 and m == 7:
                continue  # NaN
            vals.add((1 + m / 8) * 2.0 ** (e - 7))
    return sorted(vals)


E4M3 = e4m3_values()


def round_to(grid: list[float], x: float) -> float:
    s = -1.0 if x < 0 else 1.0
    a = abs(x)
    return s * min(grid, key=lambda g: abs(g - a))


def quant_fp4_group(xs: Vector, scale_fmt: str) -> Vector:
    amax = max(abs(x) for x in xs) or 1e-30
    if scale_fmt == "e4m3":
        scale = round_to(E4M3, amax / 6.0) or E4M3[1]
    else:  # e8m0: power of two, rounded up so nothing clips
        scale = 2.0 ** math.ceil(math.log2(amax / 6.0))
    return [round_to(E2M1, max(-6.0, min(6.0, x / scale))) * scale for x in xs]


def quant_fp4(xs: Vector, group: int, scale_fmt: str) -> Vector:
    out = []
    for i in range(0, len(xs), group):
        out += quant_fp4_group(xs[i : i + group], scale_fmt)
    return out


def rope_rotate(x: Vector, pos: int, theta: float = 10000.0) -> Vector:
    """Rotate the last ROPE_DIM channels; a rotation keeps the L2 norm."""
    y = list(x)
    start = len(x) - ROPE_DIM
    for i in range(ROPE_DIM // 2):
        a, b = start + 2 * i, start + 2 * i + 1
        ang = pos * theta ** (-2 * i / ROPE_DIM)
        c, s = math.cos(ang), math.sin(ang)
        y[a], y[b] = x[a] * c - x[b] * s, x[a] * s + x[b] * c
    return y


def demo_fp4() -> None:
    section("3. FP4 main KV cache: range and accuracy (Section 2.4.4)")
    print(f"  E4M3 max {E4M3[-1]:.0f} x E2M1 max {E2M1[-1]:.0f} = {E4M3[-1] * E2M1[-1]:.0f} "
          f"(paper: 448 x 6 = 2688); RMS-normed 512-d latent: |x|_inf <= sqrt(512) = {math.sqrt(512):.1f}")
    assert E4M3[-1] * E2M1[-1] == 2688

    rng = random.Random(0)
    err16, err32, worst = [], [], 0.0
    for t in range(40):
        # RMSNorm output (unit RMS) with a few outlier channels, then RoPE on the tail
        x = [rng.gauss(0, 1) for _ in range(HEAD_DIM)]
        for _ in range(4):
            x[rng.randrange(HEAD_DIM)] *= 6
        r = rms(x)
        x = rope_rotate([v / r for v in x], pos=1000 + 37 * t)
        worst = max(worst, max(abs(v) for v in x))
        q16 = quant_fp4(x, 16, "e4m3")
        q32 = quant_fp4(x, 32, "e8m0")
        n2 = sum(v * v for v in x)
        err16.append(sum((a - b) ** 2 for a, b in zip(x, q16)) / n2)
        err32.append(sum((a - b) ** 2 for a, b in zip(x, q32)) / n2)
    e16, e32 = sum(err16) / len(err16), sum(err32) / len(err32)
    print(f"  largest |x| after RMSNorm + RoPE in this toy: {worst:.1f} (bound {math.sqrt(512):.1f}; paper saw ~10)")
    print(f"  relative MSE  E2M1 + E4M3/16: {e16:.4f}   E2M1 + E8M0/32 (MXFP4): {e32:.4f}")
    assert worst <= math.sqrt(512) + 1e-9
    assert e16 < e32  # finer, non-power-of-two scales are more accurate
    print("  -> a per-16 E4M3 scale needs no second-level global scale at this magnitude")


# ---------------------------------------------------------------------------
# 4. CSA2 compressor
# ---------------------------------------------------------------------------


def compress_prefill(kv: Matrix, gate: Matrix, ratio: int) -> tuple[Matrix, int]:
    """Non-overlapping softmax pooling per channel (Compressor.forward, prefill branch)."""
    if ratio == 1:
        return [list(r) for r in kv], 0
    n_full = len(kv) // ratio
    out = []
    for g in range(n_full):
        rows = range(g * ratio, (g + 1) * ratio)
        entry = []
        for c in range(len(kv[0])):
            w = softmax([gate[r][c] for r in rows])
            entry.append(sum(wi * kv[r][c] for wi, r in zip(w, rows)))
        out.append(entry)
    return out, len(kv) - n_full * ratio  # tail tokens wait in kv_state


def compress_decode(kv: Matrix, gate: Matrix, ratio: int) -> Matrix:
    """One token per step: fill a slot, pool only when the group completes."""
    out, state_kv, state_g = [], [], []
    for row_kv, row_g in zip(kv, gate):
        state_kv.append(row_kv)
        state_g.append(row_g)
        if len(state_kv) == ratio:
            pooled, _ = compress_prefill(state_kv, state_g, ratio)
            out += pooled
            state_kv, state_g = [], []
    return out


def demo_compressor() -> None:
    section("4. CSA2 compressor: non-overlapping, no positional bias (Section 2.3)")
    rng = random.Random(1)
    n, d = 9, 6
    kv = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(n)]
    gate = [[rng.gauss(0, 2) for _ in range(d)] for _ in range(n)]
    pre, tail = compress_prefill(kv, gate, 2)
    dec = compress_decode(kv, gate, 2)
    diff = max(abs(a - b) for ra, rb in zip(pre, dec) for a, b in zip(ra, rb))
    print(f"  ratio 2: n = {n} tokens -> {len(pre)} entries, {tail} tail token waits; prefill vs decode max diff {diff:.1e}")
    assert len(pre) == n // 2 and tail == 1 and diff < 1e-12
    for g, entry in enumerate(pre):
        for c in range(d):
            lo = min(kv[2 * g][c], kv[2 * g + 1][c])
            hi = max(kv[2 * g][c], kv[2 * g + 1][c])
            assert lo - 1e-12 <= entry[c] <= hi + 1e-12
    same, _ = compress_prefill(kv, gate, 1)
    assert same == kv
    print("  each pooled channel lies between its two sources; ratio 1 is the plain projection")
    print("  V4 CSA used 2m overlapping sources + absolute position bias; CSA2 drops both")


# ---------------------------------------------------------------------------
# 5. Cross-layer modes + hierarchical sparse indexer
# ---------------------------------------------------------------------------


def select_candidate_blocks(scores: Vector, n_blocks: int, block: int) -> list[bool]:
    """Block score = max over its positions; keep top blocks; pin the newest (partial) block."""
    n = len(scores)
    nb = (n + block - 1) // block
    bscore = [max(scores[b * block : (b + 1) * block]) for b in range(nb)]
    bscore[nb - 1] = math.inf
    keep = set(topk_indices(bscore, n_blocks))
    return [(i // block) in keep for i in range(n)]


def demo_hierarchical_indexer() -> None:
    section("5. Full / Reindex / Reuse + hierarchical sparse indexer (Sections 2.3.1-2.3.2)")
    rng = random.Random(2)
    n, block, n_blocks, k = 8192, 8, 128, 32  # toy: pool = 128 x 8 = 1024 = 32 x top-k, as 16,384 = 32 x 512
    base = [rng.gauss(0, 1) for _ in range(n)]
    picks = rng.sample(range(n), 16 + 4 * 16)
    strong, medium = picks[:16], [picks[16 + 16 * l : 32 + 16 * l] for l in range(4)]
    # the Full layer (layer 20) sees the shared strong entries clearly and every layer's
    # medium entries only weakly; each Reindex layer needs the strong ones plus its own medium ones
    full_scores = list(base)
    for i in strong:
        full_scores[i] += 4.0
    for group in medium:
        for i in group:
            full_scores[i] += 2.0
    full_topk = topk_indices(full_scores, k)
    pool = select_candidate_blocks(full_scores, n_blocks, block)
    pool_size = sum(pool)

    scored_flat = scored_hier = n  # the Full layer always scans everything
    overlaps, recalls = [], []
    for layer in range(4):  # four Reindex layers, each with its own indexer Q
        own = [b + rng.gauss(0, 0.3) for b in base]
        for i in strong:
            own[i] += 4.0
        for i in medium[layer]:
            own[i] += 3.5
        unrestricted = set(topk_indices(own, k))
        restricted = topk_indices([s if pool[i] else -math.inf for i, s in enumerate(own)], k)
        recalls.append(len(unrestricted & set(restricted)) / k)
        overlaps.append(len(set(restricted) & set(full_topk)) / k)
        scored_flat += n
        scored_hier += pool_size
    print(f"  toy context n = {n}, pool = {n_blocks} blocks x {block} = {pool_size} positions, top-k = {k}")
    print(f"  Reindex top-k found inside the pool vs a full scan: {[f'{r:.2f}' for r in recalls]}")
    print(f"  Reindex top-k overlap with the Full layer's top-k : {[f'{o:.2f}' for o in overlaps]}"
          "  (selections still differ)")
    print(f"  positions scored per query by the 5 decoder indexers: flat {scored_flat:,} -> hierarchical {scored_hier:,}")
    assert pool_size == n_blocks * block
    assert min(recalls) > 0.8 and max(overlaps) < 1.0

    # real sizes: 1M context, decoder ratio 1
    n = 2**20
    pool_real = CANDIDATE_TOPK_BLOCKS * CANDIDATE_BLOCK_SIZE
    print(f"  at 1M tokens: pool = {CANDIDATE_TOPK_BLOCKS} x {CANDIDATE_BLOCK_SIZE} = {pool_real:,}; "
          f"each Reindex layer scores {pool_real:,} instead of {n:,} ({n / pool_real:.0f}x fewer)")
    assert pool_real == 16384

    # indexer work per decode token at 1M, own estimate: entries scored x heads (head dim 128 in both)
    v41 = 3 * (n // 2) * 32 + 1 * n * 32 + 4 * pool_real * 32
    v4_flash = 21 * (n // 4) * 64  # 21 CSA layers, m = 4, 64 indexer heads
    print(f"  indexer (entry x head) per decode token @1M: V4-Flash {v4_flash / 1e6:.0f} M, "
          f"V4.1-Flash {v41 / 1e6:.0f} M (own estimate, {v4_flash / v41:.1f}x fewer)")
    assert v41 < v4_flash / 3

    # Reuse layers run no indexer at all
    modes = layer_modes()
    print(f"  indexer runs per token: {sum(m in ('Full', 'Reindex') for m in modes)} of "
          f"{sum(m != 'SWA' for m in modes)} CSA2 layers")


# ---------------------------------------------------------------------------
# 6. CED prefill + SWA replay counts
# ---------------------------------------------------------------------------


def demo_ced_cost() -> None:
    section("6. CED prefill and SWA replay (Sections 2.2, 3.2.2)")
    L = N_LAYERS
    for n in (8_192, 131_072, 1_048_576):
        plain = n * L
        ced = n * L // 2 + WINDOW * L // 2
        print(f"  prompt {n:>9,} tokens: token-layer passes plain {plain:>11,}  CED {ced:>11,}  ({ced / plain:.3f})")
        assert ced / plain < 0.51
    # a short new turn after a long cached prefix whose SWA KV was evicted
    exact_encoder = L // 2 * WINDOW  # tokens to replay to rebuild encoder SWA KV exactly
    exact_decoder = L // 2 * WINDOW
    print(f"  rebuild encoder SWA KV exactly: replay {exact_encoder:,} tokens; bounded replay: {WINDOW}")
    print(f"  rebuild decoder SWA KV exactly: replay {exact_decoder:,} tokens through the decoder; bounded: {WINDOW}")
    print(f"  (the paper writes L x n_win = {L * WINDOW:,} for the whole stack)")
    assert exact_encoder // WINDOW == 20


def swa_stack(x: Vector, layers: int, window: int, decay: float, start: int = 0) -> list[Vector]:
    """Toy stacked sliding-window mixer. Returns the hidden states after every layer.
    Positions < start are invisible (the truncation used by bounded replay)."""
    hs = [list(x)]
    for _ in range(layers):
        prev, cur = hs[-1], []
        for i in range(len(prev)):
            if i < start:  # not replayed: no state is produced here
                cur.append(0.0)
                continue
            lo = max(start, i - window + 1)
            w = [decay ** (i - j) for j in range(lo, i + 1)]
            z = sum(w)
            cur.append(math.tanh(sum(wj * prev[j] for wj, j in zip(w, range(lo, i + 1))) / z + 0.3 * prev[i]))
        hs.append(cur)
    return hs


def demo_bounded_replay() -> None:
    section("7. Toy: bounded replay is approximate (illustration, not the paper's evidence)")
    rng = random.Random(3)
    W, layers, n = 8, 6, 120
    x = [rng.gauss(0, 1) for _ in range(n)]
    last = {}
    for decay in (1.0, 0.5, 0.25):
        exact = swa_stack(x, layers, W, decay)
        s = n - W  # replay only the last W tokens, SWA truncated at s
        approx = swa_stack(x, layers, W, decay, start=s)
        errs = [abs(exact[l][n - 1] - approx[l][n - 1]) for l in range(1, layers + 1)]
        last[decay] = max(errs)
        print(f"  decay {decay:<4}: |error| at the newest position, layers 1..{layers}: "
              + " ".join(f"{e:.4f}" for e in errs))
        assert errs[0] < 1e-12  # layer 1 at the newest position sees exactly the replayed window
    assert last[0.25] < last[0.5] < last[1.0]
    print("  layer 1 is exact; error enters from layer 2 on and is smaller when attention decays with distance")
    exact_needed = layers * (W - 1) + 1
    print(f"  exact reconstruction of layer {layers} at the last position needs {exact_needed} tokens; bounded uses {W}")


# ---------------------------------------------------------------------------
# 8. Single-Pass mHC traffic
# ---------------------------------------------------------------------------


def demo_single_pass_mhc() -> None:
    section("8. Single-Pass mHC: activation memory traffic per block, in units of d (Section 2.4.1)")
    n = 4
    lower = 2 * n + 2  # read (X, Y) once, write (X, X_hat) once
    multi = 4 * n + 4  # three kernels + pre-norm, DeepSeek-V4
    two_pass = 3 * n + 2  # residual update + coefficients fused, input mixing re-reads X
    single = 2 * n + 2  # A_{l-1} instead of A_l removes the dependency
    print(f"  n = {n}: lower bound {lower}d | V4 multi-pass {multi}d | fused two-pass {two_pass}d | Single-Pass {single}d")
    assert multi == 2 * lower and single == lower and two_pass == lower + n
    print(f"  Single-Pass halves V4's traffic ({multi}d -> {single}d)")
    print("  official Block.forward: attention uses the pre_mix produced by the previous FFN,")
    print("  the FFN uses attn_pre produced by this block's attention sub-layer (A_{l-1}, Eq. 6)")


# ---------------------------------------------------------------------------
# 9. Sinkhorn-balanced update (Algorithm 1)
# ---------------------------------------------------------------------------


def sinkhorn_update(g: Matrix, K: int = 11, tau: float = 1e-3, eps: float = 1e-20) -> Matrix:
    m, n = len(g), len(g[0])
    rho = [math.sqrt(sum(v * v for v in row)) for row in g]
    rho_bar = sum(rho) / m
    u = [list(row) if rho[i] > tau * rho_bar else [0.0] * n for i, row in enumerate(g)]
    for k in range(1, K + 1):
        if k % 2 == 1:  # rows
            for i in range(m):
                norm = math.sqrt(sum(v * v for v in u[i])) + eps
                u[i] = [v / norm for v in u[i]]
        else:  # columns
            for j in range(n):
                norm = math.sqrt(sum(u[i][j] ** 2 for i in range(m))) + eps
                for i in range(m):
                    u[i][j] /= norm
    return [[math.sqrt(n) * v for v in row] for row in u]


def demo_sinkhorn_update() -> None:
    section("9. Sinkhorn-balanced momentum update for Engram / embedding / head (Algorithm 1)")
    rng = random.Random(4)
    m, n = 64, 16  # rows = token / n-gram ids, columns = hidden features
    # heavy-tailed gradient: some tokens are frequent, some features are loud
    row_scale = [math.exp(rng.gauss(0, 1.5)) for _ in range(m)]
    col_scale = [math.exp(rng.gauss(0, 1.0)) for _ in range(n)]
    g = [[row_scale[i] * col_scale[j] * rng.gauss(0, 1) for j in range(n)] for i in range(m)]
    g[5] = [0.0] * n  # a token absent from the batch
    delta = sinkhorn_update(g)
    live = [i for i in range(m) if i != 5]
    row_rms = [rms(delta[i]) for i in live]
    col_rms = [math.sqrt(sum(delta[i][j] ** 2 for i in live) / len(live)) for j in range(n)]
    print(f"  K = 11 (odd, ends on rows): row RMS in [{min(row_rms):.4f}, {max(row_rms):.4f}]; "
          f"column RMS in [{min(col_rms):.3f}, {max(col_rms):.3f}]")
    print(f"  raw gradient row RMS spans {min(rms(g[i]) for i in live):.3g} .. {max(rms(g[i]) for i in live):.3g}")
    assert all(abs(r - 1) < 1e-9 for r in row_rms)
    assert all(abs(c - 1) < 0.1 for c in col_rms)
    assert delta[5] == [0.0] * n
    print("  masked (all-zero) row stays zero; learning rate is then scaled by gamma = 0.18")


# ---------------------------------------------------------------------------
# 10. Reasoning effort
# ---------------------------------------------------------------------------


def k_of_b(b: float, k0: float, b_min: float, tau: float) -> float:
    return k0 * math.exp(-(b - b_min) / tau)


def demo_reasoning_effort() -> None:
    section("10. Reasoning effort: exponential token penalty (Eq. 9-10, Appendix C)")
    k0, b_min, tau = 1.0, 25.0, 25.0
    for b in (25, 50, 75, 100):
        print(f"  b = {b:>3}: k(b) = {k_of_b(b, k0, b_min, tau):.4f}")
    assert abs(k_of_b(b_min + tau, k0, b_min, tau) / k0 - math.exp(-1)) < 1e-12

    # Appendix C: p'(l) = a exp(-l / s)  =>  l*(b) = C - s log k0 + (s / tau)(b - b_min)
    a, s, L_norm = 0.02, 4000.0, 10000.0

    def best_length(b: float) -> float:
        k = k_of_b(b, k0, b_min, tau)
        # maximise p(l) - k l / L_norm with p(l) = a s (1 - exp(-l / s)) on a grid
        return max(range(0, 60001, 10), key=lambda l: a * s * (1 - math.exp(-l / s)) - k * l / L_norm)

    lengths = {b: best_length(b) for b in (50, 75, 100)}
    slope = s / tau
    print(f"  toy optimum l*(b): {lengths}  (predicted slope s / tau = {slope:.0f} tokens per effort point)")
    for b1, b2 in ((50, 75), (75, 100)):
        assert abs((lengths[b2] - lengths[b1]) - slope * (b2 - b1)) <= 20
    print("  API tiers: low = 50, high = 75, max = 100 (Table 2)")


# ---------------------------------------------------------------------------
# 11. Modality-specific routing bias
# ---------------------------------------------------------------------------


def demo_modality_bias() -> None:
    section("11. Auxiliary-loss-free balancing with separate text / image biases (Section 2.1.1)")
    rng = random.Random(5)
    E, k, speed = 8, 2, 0.01
    # text prefers experts 0-3, images prefer 4-7 (different routing preferences)
    pref = {"text": [1.0 if e < 4 else 0.0 for e in range(E)], "image": [1.0 if e >= 4 else 0.0 for e in range(E)]}
    bias = {"text": [0.0] * E, "image": [0.0] * E}

    def route(mod: str, use_bias: bool) -> list[int]:
        scores = [pref[mod][e] + rng.gauss(0, 0.5) for e in range(E)]
        b = bias[mod] if use_bias else [0.0] * E
        return topk_indices([s + bb for s, bb in zip(scores, b)], k)

    def loads(mod: str, use_bias: bool, tokens: int = 2000) -> list[float]:
        cnt = [0] * E
        for _ in range(tokens):
            for e in route(mod, use_bias):
                cnt[e] += 1
        return [c / (tokens * k / E) for c in cnt]

    before = loads("image", False)
    for _ in range(300):  # training steps: each modality updates its own bias from its own load
        for mod in ("text", "image"):
            ld = loads(mod, True, tokens=64)
            bias[mod] = [bb + speed * (1 if l < 1 else -1) for bb, l in zip(bias[mod], ld)]
    after_img, after_txt = loads("image", True), loads("text", True)
    print(f"  image-token expert load before: max/mean {max(before):.2f}; after: image {max(after_img):.2f}, "
          f"text {max(after_txt):.2f}")
    assert max(after_img) < max(before) and max(after_txt) < 1.5
    print("  the bias only picks experts; gate weights still come from the raw scores")


# ---------------------------------------------------------------------------


def main() -> None:
    demo_layout()
    demo_kv_ledger()
    demo_fp4()
    demo_compressor()
    demo_hierarchical_indexer()
    demo_ced_cost()
    demo_bounded_replay()
    demo_single_pass_mhc()
    demo_sinkhorn_update()
    demo_reasoning_effort()
    demo_modality_bias()
    print()
    print("All checks passed (全部自检通过)")


if __name__ == "__main__":
    main()
