"""Dependency-free reference for the core ideas of DeepSeek-V3.2 (arXiv:2512.02556).

This is scalar Python for understanding and testing, not a production kernel.
It demonstrates seven things the paper describes:

1. a cost ledger: why a 64-head FP8 lightning indexer plus Top-2048 sparse MLA
   is far cheaper than dense MLA at 128K, although the indexer is still O(L^2);
2. the lightning indexer score I_{t,s} = sum_j w_{t,j} * ReLU(q_{t,j} . k_s)
   and the Top-k selection that feeds the core attention (Eq. 1-2);
3. sparse attention equals dense attention once k >= the number of visible tokens;
4. the dense warm-up objective KL(p_t || softmax(I_t)) (Eq. 3): gradient descent
   on the indexer alone raises its Top-k recall of the main attention;
5. the unbiased KL estimate (Eq. 7): weighting K3 by pi_theta / pi_old makes
   its expectation under the *old* policy equal the true KL(pi_theta || pi_ref);
6. Off-Policy Sequence Masking (Eq. 8-9) and Keep Sampling Mask;
7. the thinking-retention rule for tool calling and the Discard-all /
   Discard-75% context strategies for search agents.

Run:
    python3 papers/to-2026/code/deepseek_v3_2_minimal.py
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random


Vector = list[float]
Matrix = list[Vector]


# ---------------------------------------------------------------------------
# 1. Configuration and cost ledger
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeepSeekV32Config:
    """Dimensions from the public DeepSeek-V3.2 config.json / inference config."""

    hidden_size: int = 7168
    n_layers: int = 61
    n_heads: int = 128
    kv_lora_rank: int = 512
    qk_rope_head_dim: int = 64
    q_lora_rank: int = 1536
    index_n_heads: int = 64
    index_head_dim: int = 128
    index_topk: int = 2048
    max_context: int = 128 * 1024

    @property
    def mla_key_dim(self) -> int:
        # In MQA mode a cached entry is [c^KV ; k^R] = 512 + 64.
        return self.kv_lora_rank + self.qk_rope_head_dim

    def main_flops_per_key(self) -> int:
        """Multiply-adds x2 for one query token attending one cached entry.

        MQA mode of MLA: every head scores against the 576-dim entry and then
        accumulates the 512-dim latent as its value.
        """
        return 2 * self.n_heads * (self.mla_key_dim + self.kv_lora_rank)

    def indexer_flops_per_key(self) -> int:
        """64 indexer heads, each a 128-dim dot product (run in FP8)."""
        return 2 * self.index_n_heads * self.index_head_dim

    def attention_flops(self, position: int, sparse: bool) -> int:
        """Core-attention FLOPs for the query token at `position` (one layer)."""
        visible = position
        if not sparse:
            return visible * self.main_flops_per_key()
        selected = min(self.index_topk, visible)
        return visible * self.indexer_flops_per_key() + selected * self.main_flops_per_key()


# ---------------------------------------------------------------------------
# Small linear-algebra helpers
# ---------------------------------------------------------------------------


def dot(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b))


def relu(x: float) -> float:
    return x if x > 0.0 else 0.0


def softmax(xs: Vector) -> Vector:
    m = max(xs)
    es = [math.exp(x - m) for x in xs]
    z = sum(es)
    return [e / z for e in es]


def rand_vec(rng: random.Random, n: int, scale: float = 1.0) -> Vector:
    return [rng.gauss(0.0, scale) for _ in range(n)]


def topk_indices(scores: Vector, k: int) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]


def kl(p: Vector, q: Vector) -> float:
    return sum(pi * math.log(pi / qi) for pi, qi in zip(p, q) if pi > 0.0)


# ---------------------------------------------------------------------------
# 2. Lightning indexer + fine-grained token selection
# ---------------------------------------------------------------------------


@dataclass
class LightningIndexer:
    """Per-query parameters of the indexer, kept explicit for readability.

    q[j]  : indexer query of head j (derived from h_t in the real model)
    w[j]  : scalar head weight w_{t,j} (derived from h_t in the real model)
    The key k_s is a single vector shared by all indexer heads.
    """

    q: Matrix
    w: Vector

    def scores(self, keys: Matrix) -> Vector:
        return [sum(wj * relu(dot(qj, k)) for qj, wj in zip(self.q, self.w)) for k in keys]


def attention(query: Vector, keys: Matrix, values: Matrix, allowed: list[int]) -> Vector:
    """Single-head softmax attention restricted to the `allowed` positions."""
    scale = 1.0 / math.sqrt(len(query))
    logits = [dot(query, keys[s]) * scale for s in allowed]
    probs = softmax(logits)
    out = [0.0] * len(values[0])
    for p, s in zip(probs, allowed):
        for i, v in enumerate(values[s]):
            out[i] += p * v
    return out


def dsa_attention(query: Vector, keys: Matrix, values: Matrix,
                  indexer: LightningIndexer, index_keys: Matrix, k: int) -> tuple[Vector, list[int]]:
    selected = topk_indices(indexer.scores(index_keys), k)
    return attention(query, keys, values, sorted(selected)), selected


# ---------------------------------------------------------------------------
# 4. Dense warm-up: align the indexer to the main attention with KL
# ---------------------------------------------------------------------------


def warmup_indexer(indexer: LightningIndexer, index_keys: Matrix, target: Vector,
                   steps: int, lr: float) -> list[float]:
    """Minimise KL(target || softmax(I)) w.r.t. indexer q and w only.

    dKL/dI_s = softmax(I)_s - target_s. Back-propagate through
    I_s = sum_j w_j ReLU(q_j . k_s):
        dI_s/dw_j = ReLU(q_j . k_s)
        dI_s/dq_j = w_j * 1[q_j . k_s > 0] * k_s
    Only the indexer is updated; in the paper the main model is frozen here.
    """
    history = []
    for _ in range(steps):
        scores = indexer.scores(index_keys)
        probs = softmax(scores)
        history.append(kl(target, probs))
        g_scores = [p - t for p, t in zip(probs, target)]
        for j, (qj, wj) in enumerate(zip(indexer.q, indexer.w)):
            g_w = 0.0
            g_q = [0.0] * len(qj)
            for gs, key in zip(g_scores, index_keys):
                a = dot(qj, key)
                if a > 0.0:
                    g_w += gs * a
                    for i, kv in enumerate(key):
                        g_q[i] += gs * wj * kv
            indexer.w[j] = wj - lr * g_w
            indexer.q[j] = [x - lr * g for x, g in zip(qj, g_q)]
    history.append(kl(target, softmax(indexer.scores(index_keys))))
    return history


def topk_recall(indexer: LightningIndexer, index_keys: Matrix, target: Vector, k: int) -> float:
    """Fraction of the main attention's probability mass inside the indexer's Top-k."""
    chosen = topk_indices(indexer.scores(index_keys), k)
    return sum(target[i] for i in chosen)


# ---------------------------------------------------------------------------
# 5. Unbiased KL estimate (Eq. 7)
# ---------------------------------------------------------------------------


def k3(pi_theta: float, pi_ref: float) -> float:
    """Schulman's K3 estimator term: r - log r - 1 with r = pi_ref / pi_theta."""
    r = pi_ref / pi_theta
    return r - math.log(r) - 1.0


def kl_estimates(pi_old: Vector, pi_theta: Vector, pi_ref: Vector) -> dict[str, float]:
    """Exact expectations over a categorical action space (no sampling noise)."""
    true_kl = kl(pi_theta, pi_ref)
    naive = sum(po * k3(pt, pr) for po, pt, pr in zip(pi_old, pi_theta, pi_ref))
    corrected = sum(po * (pt / po) * k3(pt, pr) for po, pt, pr in zip(pi_old, pi_theta, pi_ref))
    return {"true": true_kl, "naive_k3_under_old": naive, "ratio_weighted_k3": corrected}


# ---------------------------------------------------------------------------
# 6. Off-Policy Sequence Masking and Keep Sampling Mask
# ---------------------------------------------------------------------------


def off_policy_mask(advantage: float, logp_old: Vector, logp_theta: Vector, delta: float) -> int:
    """Eq. 9: mask (0) only negative-advantage sequences that drifted too far.

    The drift is the per-token mean of log(pi_old / pi_theta) on the sampled
    tokens, i.e. a sample estimate of KL(pi_old || pi_theta). pi_old is the
    probability returned by the *inference engine*, so the estimate also
    covers train/inference mismatch, not only mini-batch staleness.
    """
    drift = sum(lo - lt for lo, lt in zip(logp_old, logp_theta)) / len(logp_old)
    return 0 if (advantage < 0.0 and drift > delta) else 1


def top_p_mask(probs: Vector, top_p: float) -> list[bool]:
    order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
    keep = [False] * len(probs)
    total = 0.0
    for i in order:
        keep[i] = True
        total += probs[i]
        if total >= top_p:
            break
    return keep


def renormalise(probs: Vector, keep: list[bool]) -> Vector:
    z = sum(p for p, k in zip(probs, keep) if k)
    return [p / z if k else 0.0 for p, k in zip(probs, keep)]


# ---------------------------------------------------------------------------
# 7. Context management
# ---------------------------------------------------------------------------


def manage_thinking(messages: list[dict]) -> list[dict]:
    """Keep reasoning across tool turns; drop it only before the latest user message.

    Tool calls and tool results are always preserved (Section 3.2.1).
    """
    last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
    out = []
    for i, m in enumerate(messages):
        if m["role"] == "assistant" and i < last_user and "reasoning" in m:
            m = {k: v for k, v in m.items() if k != "reasoning"}
        out.append(m)
    return out


def discard_tool_history(trajectory: list[str], fraction: float) -> list[str]:
    """Discard-75% (fraction=0.75) / Discard-all (fraction=1.0) for search agents.

    `trajectory` holds tool-call records; the original question lives outside it.
    """
    drop = math.floor(len(trajectory) * fraction)
    return trajectory[drop:]


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------


def main() -> None:
    cfg = DeepSeekV32Config()
    print("DeepSeek-V3.2 attention cost ledger (one layer, one query token)")
    print(f"  main MLA (MQA mode) FLOPs per cached entry: {cfg.main_flops_per_key():,}")
    print(f"  lightning indexer FLOPs per cached entry:   {cfg.indexer_flops_per_key():,}")
    ratio = cfg.indexer_flops_per_key() / cfg.main_flops_per_key()
    print(f"  indexer / main per entry: {ratio:.2%} (and the indexer runs in FP8)")
    for pos in (4 * 1024, 32 * 1024, 128 * 1024):
        dense = cfg.attention_flops(pos, sparse=False)
        sparse = cfg.attention_flops(pos, sparse=True)
        print(f"  position {pos // 1024:>3}K: dense {dense / 1e9:6.2f} GFLOP, "
              f"DSA {sparse / 1e9:5.2f} GFLOP, ratio {sparse / dense:6.2%}")

    rng = random.Random(0)
    seq_len, d_model, d_idx, n_idx_heads, k = 64, 8, 6, 4, 8

    keys = [rand_vec(rng, d_model) for _ in range(seq_len)]
    values = [rand_vec(rng, d_model) for _ in range(seq_len)]
    query = rand_vec(rng, d_model, 2.0)
    index_keys = [rand_vec(rng, d_idx) for _ in range(seq_len)]
    indexer = LightningIndexer(q=[rand_vec(rng, d_idx, 0.3) for _ in range(n_idx_heads)],
                               w=[1.0] * n_idx_heads)

    print("\nSparse attention sanity checks")
    dense_out = attention(query, keys, values, list(range(seq_len)))
    full_out, _ = dsa_attention(query, keys, values, indexer, index_keys, seq_len)
    diff = max(abs(a - b) for a, b in zip(dense_out, full_out))
    print(f"  Top-k with k = L equals dense attention: {'yes' if diff < 1e-12 else 'no'} (max diff {diff:.1e})")
    _, selected = dsa_attention(query, keys, values, indexer, index_keys, k)
    print(f"  Top-{k} of {seq_len} selected positions: {sorted(selected)}")

    # Target distribution: a sharply peaked "main attention" over the sequence.
    teacher = rand_vec(rng, d_idx, 1.5)
    target = softmax([1.0 * dot(teacher, key) for key in index_keys])
    print("\nDense warm-up of the lightning indexer (KL to main attention)")
    before = topk_recall(indexer, index_keys, target, k)
    history = warmup_indexer(indexer, index_keys, target, steps=300, lr=0.05)
    after = topk_recall(indexer, index_keys, target, k)
    print(f"  KL: step 0 = {history[0]:.3f} -> step 300 = {history[-1]:.3f}")
    print(f"  main-attention mass inside indexer Top-{k}: {before:.1%} -> {after:.1%}")

    print("\nKL estimate under samples from pi_old (Eq. 7)")
    pi_ref = [0.50, 0.30, 0.15, 0.05]
    pi_old = [0.40, 0.30, 0.20, 0.10]
    pi_theta = [0.20, 0.30, 0.30, 0.20]
    est = kl_estimates(pi_old, pi_theta, pi_ref)
    print(f"  true KL(pi_theta || pi_ref):     {est['true']:.4f}")
    print(f"  plain K3, expectation under old: {est['naive_k3_under_old']:.4f}  (biased)")
    print(f"  ratio-weighted K3 under old:     {est['ratio_weighted_k3']:.4f}  (unbiased)")

    print("\nOff-Policy Sequence Masking (delta = 0.05)")
    cases = [("positive advantage, large drift", +0.6, [-1.0, -0.8], [-1.6, -1.3]),
             ("negative advantage, small drift", -0.4, [-1.0, -0.8], [-1.02, -0.82]),
             ("negative advantage, large drift", -0.4, [-1.0, -0.8], [-1.6, -1.3])]
    for name, adv, lo, lt in cases:
        print(f"  {name:<33} -> mask {off_policy_mask(adv, lo, lt, 0.05)}")

    print("\nKeep Sampling Mask (top-p = 0.9)")
    old_probs = [0.55, 0.25, 0.12, 0.05, 0.03]
    new_probs = [0.45, 0.25, 0.15, 0.08, 0.07]
    keep = top_p_mask(old_probs, 0.9)
    print(f"  tokens kept when sampling: {[i for i, kk in enumerate(keep) if kk]}")
    print(f"  pi_theta mass outside the sampled action space without the mask: "
          f"{sum(p for p, kk in zip(new_probs, keep) if not kk):.2f}")
    masked = renormalise(new_probs, keep)
    print(f"  pi_theta after applying the same mask sums to {sum(masked):.2f} over the same tokens")

    print("\nThinking retention in tool calling")
    conversation = [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "reasoning": "think-1", "tool_call": "search(a)"},
        {"role": "tool", "content": "result a"},
        {"role": "assistant", "reasoning": "think-2", "content": "answer 1"},
        {"role": "user", "content": "Q2"},
        {"role": "assistant", "reasoning": "think-3", "tool_call": "search(b)"},
        {"role": "tool", "content": "result b"},
    ]
    kept = manage_thinking(conversation)
    print("  reasoning kept at turns:", [i for i, m in enumerate(kept) if "reasoning" in m])
    print("  tool calls kept at turns:", [i for i, m in enumerate(kept) if "tool_call" in m])

    print("\nSearch-agent context strategies over 8 tool calls")
    calls = [f"call{i}" for i in range(8)]
    print("  Discard-75%:", discard_tool_history(calls, 0.75))
    print("  Discard-all:", discard_tool_history(calls, 1.0))


if __name__ == "__main__":
    main()
