"""word2vec's core mechanics, implemented with no dependencies.

Companion code for the two Mikolov et al. (2013) papers:

* Efficient Estimation of Word Representations in Vector Space (arXiv:1301.3781)
  -- CBOW / Skip-gram, the training-cost formula Q, the analogy test;
* Distributed Representations of Words and Phrases and their Compositionality
  (arXiv:1310.4546) -- hierarchical softmax, negative sampling, subsampling of
  frequent words, data-driven phrase detection.

It does not reproduce the Google News vectors.  It isolates the pieces that
define word2vec and checks their invariants:

* per-example cost Q of NNLM / RNNLM / CBOW / Skip-gram (Eq. 2-5 of 1301.3781);
* a Huffman tree and the hierarchical-softmax probability (Eq. 3 of 1310.4546),
  which sums to 1 over the vocabulary;
* the unigram^(3/4) noise distribution and the negative-sampling loss/gradient;
* the subsampling discard probability 1 - sqrt(t / f(w));
* the bigram phrase score (count(ab) - delta) / (count(a) * count(b));
* a tiny Skip-gram-with-negative-sampling trainer and a cosine analogy solver.

Run:
    python3 word2vec_minimal.py
"""

from __future__ import annotations

import heapq
import random
from collections import Counter
from math import exp, isclose, log, log2, sqrt
from typing import Sequence

Vector = list[float]


# ---------------------------------------------------------------------------
# 1. Training cost per example (1301.3781, Eq. 2-5)
# ---------------------------------------------------------------------------

def cost_nnlm(n: int, d: int, h: int, v: int, hierarchical: bool = True) -> float:
    """Q = N*D + N*D*H + H*V  (H*V -> H*log2 V with hierarchical softmax)."""
    out = h * log2(v) if hierarchical else h * v
    return n * d + n * d * h + out


def cost_rnnlm(h: int, v: int, hierarchical: bool = True) -> float:
    """Q = H*H + H*V  (H*V -> H*log2 V with hierarchical softmax)."""
    out = h * log2(v) if hierarchical else h * v
    return h * h + out


def cost_cbow(n: int, d: int, v: int) -> float:
    """Q = N*D + D*log2 V."""
    return n * d + d * log2(v)


def cost_skipgram(c: int, d: int, v: int) -> float:
    """Q = C*(D + D*log2 V)."""
    return c * (d + d * log2(v))


# ---------------------------------------------------------------------------
# 2. Huffman tree + hierarchical softmax (1310.4546, Eq. 3)
# ---------------------------------------------------------------------------

def huffman_codes(counts: dict[str, int]) -> dict[str, tuple[list[int], list[int]]]:
    """Return word -> (inner-node ids on the root-to-leaf path, binary code).

    Frequent words get short codes.  Inner nodes are numbered 0..V-2; the root
    is the last one created.
    """
    if len(counts) < 2:
        raise ValueError("need at least two words")
    heap: list[tuple[int, int, object]] = []
    for order, (word, count) in enumerate(sorted(counts.items())):
        heap.append((count, order, word))
    heapq.heapify(heap)
    parent: dict[object, tuple[int, int]] = {}
    next_id = 0
    tie = len(heap)
    while len(heap) > 1:
        c1, _, left = heapq.heappop(heap)
        c2, _, right = heapq.heappop(heap)
        node = ("inner", next_id)
        parent[left] = (next_id, 0)
        parent[right] = (next_id, 1)
        heapq.heappush(heap, (c1 + c2, tie, node))
        next_id += 1
        tie += 1
    result = {}
    for word in counts:
        path, code = [], []
        cur: object = word
        while cur in parent:
            node_id, bit = parent[cur]
            path.append(node_id)
            code.append(bit)
            cur = ("inner", node_id)
        result[word] = (path[::-1], code[::-1])
    return result


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + exp(-x))
    z = exp(x)
    return z / (1.0 + z)


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def hs_probability(code_path: tuple[list[int], list[int]],
                   inner: list[Vector], v_in: Vector) -> float:
    """p(w | w_I) = prod_j sigma([[go left]] * v'_{n(w,j)} . v_{w_I}).

    Bit 0 means "the fixed child ch(n)", which contributes sign +1; bit 1
    contributes sign -1.  Hence the two children of every node share the mass.
    """
    path, code = code_path
    p = 1.0
    for node_id, bit in zip(path, code):
        sign = 1.0 if bit == 0 else -1.0
        p *= sigmoid(sign * dot(inner[node_id], v_in))
    return p


# ---------------------------------------------------------------------------
# 3. Negative sampling (1310.4546, Eq. 4) and the 3/4 noise distribution
# ---------------------------------------------------------------------------

def noise_distribution(counts: dict[str, int], power: float = 0.75) -> dict[str, float]:
    weights = {w: c ** power for w, c in counts.items()}
    z = sum(weights.values())
    return {w: x / z for w, x in weights.items()}


def neg_sampling_loss(v_in: Vector, u_pos: Vector, u_negs: Sequence[Vector]) -> float:
    """-[log sigma(u_pos . v_in) + sum_i log sigma(-u_neg_i . v_in)]."""
    loss = -log(sigmoid(dot(u_pos, v_in)))
    for u in u_negs:
        loss -= log(sigmoid(-dot(u, v_in)))
    return loss


def neg_sampling_grad_vin(v_in: Vector, u_pos: Vector, u_negs: Sequence[Vector]) -> Vector:
    """d loss / d v_in = (sigma(u+ . v) - 1) u+ + sum sigma(u- . v) u-."""
    g = [(sigmoid(dot(u_pos, v_in)) - 1.0) * x for x in u_pos]
    for u in u_negs:
        s = sigmoid(dot(u, v_in))
        g = [gi + s * x for gi, x in zip(g, u)]
    return g


# ---------------------------------------------------------------------------
# 4. Subsampling of frequent words (1310.4546, Eq. 5) and phrases (Eq. 6)
# ---------------------------------------------------------------------------

def discard_probability(freq: float, t: float = 1e-5) -> float:
    """P(discard w) = 1 - sqrt(t / f(w)), clipped at 0 for rare words."""
    return max(0.0, 1.0 - sqrt(t / freq))


def phrase_score(count_ab: int, count_a: int, count_b: int, delta: float) -> float:
    return (count_ab - delta) / (count_a * count_b)


def merge_phrases(sentences: list[list[str]], delta: float, threshold: float) -> list[list[str]]:
    """One pass of bigram merging: 'new york' -> 'new_york' if score > threshold."""
    uni = Counter(w for s in sentences for w in s)
    bi = Counter((a, b) for s in sentences for a, b in zip(s, s[1:]))
    good = {ab for ab, c in bi.items() if phrase_score(c, uni[ab[0]], uni[ab[1]], delta) > threshold}
    out = []
    for s in sentences:
        merged, i = [], 0
        while i < len(s):
            if i + 1 < len(s) and (s[i], s[i + 1]) in good:
                merged.append(s[i] + "_" + s[i + 1])
                i += 2
            else:
                merged.append(s[i])
                i += 1
        out.append(merged)
    return out


# ---------------------------------------------------------------------------
# 5. A tiny Skip-gram with negative sampling (SGNS) + analogy solver
# ---------------------------------------------------------------------------

def train_sgns(sentences: list[list[str]], dim: int = 16, window: int = 2, k: int = 5,
               epochs: int = 200, lr0: float = 0.05, seed: int = 0) -> dict[str, Vector]:
    rng = random.Random(seed)
    counts = Counter(w for s in sentences for w in s)
    vocab = sorted(counts)
    noise = noise_distribution(dict(counts))
    noise_words = list(noise)
    noise_weights = [noise[w] for w in noise_words]
    v_in = {w: [(rng.random() - 0.5) / dim for _ in range(dim)] for w in vocab}
    u_out = {w: [0.0] * dim for w in vocab}
    total = epochs * sum(len(s) for s in sentences)
    seen = 0
    for _ in range(epochs):
        for s in sentences:
            for i, center in enumerate(s):
                lr = lr0 * max(1e-4, 1.0 - seen / total)   # linear decay, as in the paper
                seen += 1
                r = rng.randint(1, window)                  # dynamic window: near words sampled more
                for j in range(max(0, i - r), min(len(s), i + r + 1)):
                    if j == i:
                        continue
                    v = v_in[center]
                    grad_v = [0.0] * dim
                    targets = [(s[j], 1.0)] + [(w, 0.0) for w in
                                               rng.choices(noise_words, noise_weights, k=k)]
                    for w, label in targets:
                        u = u_out[w]
                        g = lr * (label - sigmoid(dot(u, v)))
                        grad_v = [gv + g * x for gv, x in zip(grad_v, u)]
                        u_out[w] = [x + g * y for x, y in zip(u, v)]
                    v_in[center] = [x + y for x, y in zip(v, grad_v)]
    return v_in


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return dot(a, b) / (sqrt(dot(a, a)) * sqrt(dot(b, b)) + 1e-12)


def nearest(vectors: dict[str, Vector], query: Vector, exclude: set[str], topn: int = 3):
    scored = [(cosine(vec, query), w) for w, vec in vectors.items() if w not in exclude]
    return [(w, round(s, 3)) for s, w in sorted(scored, reverse=True)[:topn]]


def analogy(vectors: dict[str, Vector], a: str, b: str, c: str):
    """a : b :: c : ?   ->  nearest(vec(b) - vec(a) + vec(c)), excluding a, b, c."""
    q = [y - x + z for x, y, z in zip(vectors[a], vectors[b], vectors[c])]
    return nearest(vectors, q, {a, b, c}, topn=1)[0]


TOY_CORPUS = [
    "paris is the capital of france",
    "berlin is the capital of germany",
    "rome is the capital of italy",
    "madrid is the capital of spain",
    "france borders germany and italy and spain",
    "people in paris speak french",
    "people in berlin speak german",
    "people in rome speak italian",
    "people in madrid speak spanish",
    "the king and the queen live in the palace",
    "the man and the woman live in the house",
]


# ---------------------------------------------------------------------------

def _self_check() -> None:
    counts = {"the": 50, "of": 30, "paris": 5, "france": 5, "volga": 1, "river": 3}
    codes = huffman_codes(counts)
    assert len(codes["the"][1]) <= len(codes["volga"][1])  # frequent -> shorter code
    rng = random.Random(1)
    inner = [[rng.uniform(-1, 1) for _ in range(4)] for _ in range(len(counts) - 1)]
    v = [rng.uniform(-1, 1) for _ in range(4)]
    assert isclose(sum(hs_probability(codes[w], inner, v) for w in counts), 1.0, rel_tol=1e-12)

    noise = noise_distribution({"a": 81, "b": 1})
    assert isclose(sum(noise.values()), 1.0)
    assert isclose(noise["a"] / noise["b"], 27.0)          # 81^(3/4) = 27: rare words boosted

    u_pos, u_neg, v_in = [0.3, -0.2], [[0.1, 0.4]], [0.5, 0.5]
    g = neg_sampling_grad_vin(v_in, u_pos, u_neg)
    eps = 1e-6
    for i in range(2):
        hi = v_in.copy(); hi[i] += eps
        lo = v_in.copy(); lo[i] -= eps
        num = (neg_sampling_loss(hi, u_pos, u_neg) - neg_sampling_loss(lo, u_pos, u_neg)) / (2 * eps)
        assert isclose(num, g[i], rel_tol=1e-5)

    assert discard_probability(1e-6) == 0.0
    assert isclose(discard_probability(1e-3), 1 - sqrt(1e-2))

    s = [["new", "york", "times"], ["new", "york", "city"], ["the", "city"], ["the", "times"]]
    assert merge_phrases(s, delta=1, threshold=0.2)[0] == ["new_york", "times"]


def main() -> None:
    _self_check()

    print("Per-example training cost Q (1301.3781, Eq. 2-5), V = 1,000,000")
    v = 1_000_000
    rows = [
        ("NNLM  N=10 D=500 H=500", cost_nnlm(10, 500, 500, v)),
        ("RNNLM H=500", cost_rnnlm(500, v)),
        ("CBOW  N=8 D=500", cost_cbow(8, 500, v)),
        ("Skip-gram C=10 D=500", cost_skipgram(10, 500, v)),
    ]
    for name, q in rows:
        print(f"  {name:<24} Q ~ {q:>12,.0f}")
    print(f"  NNLM without hierarchical softmax: Q ~ {cost_nnlm(10, 500, 500, v, False):,.0f}")

    print("\nHuffman codes: frequent words get short paths")
    counts = {"the": 50, "of": 30, "paris": 5, "france": 5, "volga": 1, "river": 3}
    for w, (path, code) in sorted(huffman_codes(counts).items(), key=lambda kv: -counts[kv[0]]):
        print(f"  {w:<7} count={counts[w]:>2}  code={''.join(map(str, code))}")

    print("\nNoise distribution: unigram vs unigram^(3/4)")
    toy = {"the": 900, "france": 90, "volga": 10}
    uni = {w: c / sum(toy.values()) for w, c in toy.items()}
    for w, p in noise_distribution(toy).items():
        print(f"  {w:<7} unigram={uni[w]:.3f}  ^3/4={p:.3f}")

    print("\nSubsampling, t = 1e-5: P(discard) = 1 - sqrt(t / f)")
    for name, f in [("'the' (~5%)", 0.05), ("f = 1e-3", 1e-3), ("f = 1e-4", 1e-4), ("f <= 1e-5", 1e-5)]:
        print(f"  {name:<12} discard {discard_probability(f):.3f}")

    print("\nPhrase detection, one pass")
    s = [["new", "york", "times"], ["new", "york", "city"], ["the", "city"], ["the", "times"]]
    print("  ", merge_phrases(s, delta=1, threshold=0.2))

    print("\nTiny SGNS on an 11-sentence toy corpus (dim=16, window=2, k=5)")
    vectors = train_sgns([line.split() for line in TOY_CORPUS])
    print("  nearest to 'paris':", nearest(vectors, vectors["paris"], {"paris"}))
    print("  analogy paris : france :: berlin : ?", analogy(vectors, "paris", "france", "berlin"))
    print("  analogy paris : french :: rome : ?", analogy(vectors, "paris", "french", "rome"))

    print("\nAll self-checks passed.")


if __name__ == "__main__":
    main()
