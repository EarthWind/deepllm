"""Sequence to Sequence Learning with Neural Networks, with no dependencies.

Companion code for Sutskever, Vinyals & Le, "Sequence to Sequence Learning
with Neural Networks" (arXiv:1409.3215, NIPS 2014).

It does not reproduce the WMT'14 English-to-French system.  It isolates the
pieces that define the paper and checks them:

1. the LSTM cell of Graves (2013), which the paper says it uses (with
   peephole connections), and a stacked encoder whose final (h, c) of every
   layer is the sentence vector v;
2. the size ledger of Sec. 3.4-3.5: 384M parameters, 64M of them recurrent,
   8,000 numbers per sentence, 1000 x 20000 softmax shards;
3. Eq. (1) with the <EOS> symbol: the chain rule plus <EOS> gives a proper
   distribution over output sequences of every length;
4. why reversing the source helps (Sec. 3.3): the average distance between
   aligned words is unchanged, but the minimal time lag drops from T+1 to 2;
5. the left-to-right beam search of Sec. 3.2 (finished hypotheses leave the
   beam), checked against exhaustive search, and 1000-best rescoring as an
   even average of two scores;
6. the training recipe of Sec. 3.4: U(-0.08, 0.08) init, SGD lr 0.7 halved
   every half epoch after epoch 5, gradient norm clipped at 5, and batches of
   similar length;
7. a tiny trainable LSTM encoder-decoder with hand-written reverse-mode
   gradients, trained on a copy task with the source in normal and reversed
   order, to show the reversal effect on a model with a fixed-size vector.

Run:
    python3 seq2seq_minimal.py
"""

from __future__ import annotations

import itertools
import math
import random
import time
from typing import Callable

Vector = list[float]
Matrix = list[list[float]]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def sigmoid(a: float) -> float:
    return 1.0 / (1.0 + math.exp(-a))


def softmax(e: Vector) -> Vector:
    m = max(e)
    ex = [math.exp(a - m) for a in e]
    s = sum(ex)
    return [a / s for a in ex]


def log_softmax(e: Vector) -> Vector:
    m = max(e)
    lse = m + math.log(sum(math.exp(a - m) for a in e))
    return [a - lse for a in e]


def matvec(w: Matrix, x: Vector) -> Vector:
    return [sum(a * b for a, b in zip(row, x)) for row in w]


def uniform_matrix(rng: random.Random, rows: int, cols: int, r: float = 0.08) -> Matrix:
    """Sec. 3.4: 'We initialized all of the LSTM's parameters with the uniform distribution between -0.08 and 0.08'."""
    return [[rng.uniform(-r, r) for _ in range(cols)] for _ in range(rows)]


# ---------------------------------------------------------------------------
# 1. The LSTM of Graves (2013) and a stacked encoder
# ---------------------------------------------------------------------------
# Graves (2013), Eq. 7-11 (peepholes w_ci, w_cf, w_co are diagonal):
#   i_t = sigm(W_xi x_t + W_hi h_{t-1} + w_ci * c_{t-1} + b_i)
#   f_t = sigm(W_xf x_t + W_hf h_{t-1} + w_cf * c_{t-1} + b_f)
#   c_t = f_t * c_{t-1} + i_t * tanh(W_xc x_t + W_hc h_{t-1} + b_c)
#   o_t = sigm(W_xo x_t + W_ho h_{t-1} + w_co * c_t + b_o)
#   h_t = o_t * tanh(c_t)

class LSTMCell:
    def __init__(self, rng: random.Random, n_in: int, n_hid: int, peephole: bool = True):
        self.n_in, self.n = n_in, n_hid
        # one matrix for the four gates: rows [i; f; g; o], columns [x; h; 1]
        self.w = uniform_matrix(rng, 4 * n_hid, n_in + n_hid + 1)
        z = [0.0] * n_hid
        self.p_i, self.p_f, self.p_o = ([rng.uniform(-0.08, 0.08) for _ in z] if peephole else list(z)
                                        for _ in range(3))

    def n_weights(self) -> int:
        """Matrix entries only (the paper's 'recurrent connections' count)."""
        return 4 * self.n * (self.n_in + self.n)

    def step(self, x: Vector, h: Vector, c: Vector) -> tuple[Vector, Vector]:
        n = self.n
        a = matvec(self.w, x + h + [1.0])
        i = [sigmoid(a[k] + self.p_i[k] * c[k]) for k in range(n)]
        f = [sigmoid(a[n + k] + self.p_f[k] * c[k]) for k in range(n)]
        g = [math.tanh(a[2 * n + k]) for k in range(n)]
        c_new = [f[k] * c[k] + i[k] * g[k] for k in range(n)]
        o = [sigmoid(a[3 * n + k] + self.p_o[k] * c_new[k]) for k in range(n)]   # peephole on c_t
        h_new = [o[k] * math.tanh(c_new[k]) for k in range(n)]
        return h_new, c_new


def encode(layers: list[LSTMCell], xs: list[Vector]) -> list[tuple[Vector, Vector]]:
    """Run a stacked LSTM over xs and return the final (h, c) of every layer = sentence vector v."""
    state = [([0.0] * L.n, [0.0] * L.n) for L in layers]
    for x in xs:
        inp = x
        for k, L in enumerate(layers):
            h, c = L.step(inp, *state[k])
            state[k] = (h, c)
            inp = h
    return state


# ---------------------------------------------------------------------------
# 3. Eq. (1): p(y_1..y_T' | x) = prod_t p(y_t | v, y_<t), with <EOS>
# ---------------------------------------------------------------------------

EOS = 0


class TinyDecoder:
    """A 1-layer LSTM language model whose initial state is v (any fixed vector)."""

    def __init__(self, rng: random.Random, vocab: int, n: int):
        self.vocab = vocab
        self.emb = uniform_matrix(rng, vocab + 1, n, 1.0)       # +1 row for the start input
        self.cell = LSTMCell(rng, n, n)
        self.cell.w = uniform_matrix(rng, 4 * n, 2 * n + 1, 0.8)
        self.out = uniform_matrix(rng, vocab, n + 1, 2.0)

    def logprobs(self, state, prev: int):
        h, c = self.cell.step(self.emb[prev], *state)
        return log_softmax(matvec(self.out, h + [1.0])), (h, c)

    def seq_logprob(self, v, ys: list[int]) -> float:
        state, prev, total = v, self.vocab, 0.0
        for y in ys:
            lp, state = self.logprobs(state, prev)
            total += lp[y]
            prev = y
        return total


def enumerate_sequences(vocab: int, max_len: int):
    """All sequences w_1..w_k <EOS> with 0 <= k < max_len and w_i != <EOS>."""
    for k in range(max_len):
        for body in itertools.product(range(1, vocab), repeat=k):
            yield list(body) + [EOS]


# ---------------------------------------------------------------------------
# 5. Beam search (Sec. 3.2) and n-best rescoring
# ---------------------------------------------------------------------------

def beam_search(dec: TinyDecoder, v, beam: int, max_len: int):
    """Left-to-right beam search exactly as described in Sec. 3.2.

    Every partial hypothesis is extended with every word; all but the B most
    likely are discarded; a hypothesis that receives <EOS> leaves the beam and
    joins the complete set.  Search stops when the beam is empty.  To compare
    with exhaustive search, outputs are capped at max_len symbols incl. <EOS>."""
    live = [(0.0, [], v, dec.vocab)]                  # (log p, words, state, previous word)
    done = []
    for step in range(max_len):
        last = step == max_len - 1                    # length cap: only <EOS> may follow
        cand = []
        for lp, words, state, prev in live:
            lps, new_state = dec.logprobs(state, prev)
            for w in ([EOS] if last else range(dec.vocab)):
                cand.append((lp + lps[w], words + [w], new_state, w))
        cand.sort(key=lambda t: -t[0])
        live = []
        for item in cand[:beam]:
            if item[1][-1] == EOS:
                done.append((item[0], item[1]))
            else:
                live.append(item)
        if not live:
            break
    return max(done, key=lambda t: t[0]) if done else None


def rescore(smt_scores: list[float], lstm_logprobs: list[float]) -> int:
    """Sec. 3.2: 'took an even average with their score and the LSTM's score'."""
    combined = [(a + b) / 2 for a, b in zip(smt_scores, lstm_logprobs)]
    return max(range(len(combined)), key=combined.__getitem__)


# ---------------------------------------------------------------------------
# 6. Training recipe of Sec. 3.4
# ---------------------------------------------------------------------------

def learning_rate(epoch: float, base: float = 0.7) -> float:
    """Fixed 0.7; 'After 5 epochs, we begun halving the learning rate every half epoch.'

    Read here as: halvings at epochs 5.0, 5.5, 6.0, 6.5, 7.0 (training stops at 7.5)."""
    if epoch < 5.0:
        return base
    return base / 2 ** (int((epoch - 5.0) / 0.5) + 1)


def clip_gradient(g: Vector, threshold: float = 5.0) -> Vector:
    """s = ||g||_2 (g already divided by the batch size 128); if s > 5, g = 5 g / s."""
    s = math.sqrt(sum(x * x for x in g))
    return [threshold * x / s for x in g] if s > threshold else list(g)


def padded_cost(lengths: list[int], batch: int) -> int:
    """Compute spent on a list of minibatches when every sentence is padded to the longest in its batch."""
    return sum(max(lengths[i:i + batch]) * len(lengths[i:i + batch]) for i in range(0, len(lengths), batch))


# ---------------------------------------------------------------------------
# 7. A tiny trainable LSTM encoder-decoder (reverse-mode gradients by hand)
# ---------------------------------------------------------------------------

class Param:
    def __init__(self, w: Matrix):
        self.w = w
        self.g = [[0.0] * len(w[0]) for _ in w]


class Node:
    __slots__ = ("v", "g")

    def __init__(self, v: Vector):
        self.v = v
        self.g = [0.0] * len(v)


TAPE: list[Callable[[], None]] = []


def n_matvec(p: Param, x: Node) -> Node:
    w, xv = p.w, x.v
    out = Node([sum(a * b for a, b in zip(row, xv)) for row in w])

    def backward():
        for i, gi in enumerate(out.g):
            if gi == 0.0:
                continue
            row, grow = w[i], p.g[i]
            for j, xj in enumerate(xv):
                grow[j] += gi * xj
                x.g[j] += gi * row[j]
    TAPE.append(backward)
    return out


def n_concat(*xs: Node) -> Node:
    out = Node([a for x in xs for a in x.v])

    def backward():
        k = 0
        for x in xs:
            for i in range(len(x.v)):
                x.g[i] += out.g[k]
                k += 1
    TAPE.append(backward)
    return out


def n_embed(p: Param, k: int) -> Node:
    out = Node(list(p.w[k]))

    def backward():
        row = p.g[k]
        for i, g in enumerate(out.g):
            row[i] += g
    TAPE.append(backward)
    return out


ONE = Node([1.0])


def n_lstm(p: Param, x: Node, h: Node, c: Node) -> tuple[Node, Node]:
    """A standard LSTM step (no peepholes, to keep the hand-written backward short)."""
    a_node = n_matvec(p, n_concat(x, h, ONE))
    a, n = a_node.v, len(h.v)
    i = [sigmoid(a[k]) for k in range(n)]
    f = [sigmoid(a[n + k]) for k in range(n)]
    g = [math.tanh(a[2 * n + k]) for k in range(n)]
    o = [sigmoid(a[3 * n + k]) for k in range(n)]
    cv = [f[k] * c.v[k] + i[k] * g[k] for k in range(n)]
    tc = [math.tanh(v) for v in cv]
    c_out, h_out = Node(cv), Node([o[k] * tc[k] for k in range(n)])

    def backward():
        for k in range(n):
            gc = c_out.g[k] + h_out.g[k] * o[k] * (1 - tc[k] * tc[k])
            a_node.g[k] += gc * g[k] * i[k] * (1 - i[k])
            a_node.g[n + k] += gc * c.v[k] * f[k] * (1 - f[k])
            a_node.g[2 * n + k] += gc * i[k] * (1 - g[k] * g[k])
            a_node.g[3 * n + k] += h_out.g[k] * tc[k] * o[k] * (1 - o[k])
            c.g[k] += gc * f[k]
    TAPE.append(backward)
    return h_out, c_out


def n_xent(logits: Node, target: int):
    p = softmax(logits.v)

    def backward():
        for i in range(len(p)):
            logits.g[i] += p[i] - (1.0 if i == target else 0.0)
    TAPE.append(backward)
    return -math.log(p[target]), max(range(len(p)), key=p.__getitem__)


TOY_V = 8                  # words 1..7, 0 = <EOS>
GO = TOY_V                 # decoder input at t = 1
EMB, HID = 8, 24


def make_seq2seq(seed: int) -> dict:
    rng = random.Random(seed)
    return {
        "Ex": Param(uniform_matrix(rng, TOY_V, EMB)),
        "Ey": Param(uniform_matrix(rng, TOY_V + 1, EMB)),
        "enc": Param(uniform_matrix(rng, 4 * HID, EMB + HID + 1)),     # two different LSTMs (Sec. 2)
        "dec": Param(uniform_matrix(rng, 4 * HID, EMB + HID + 1)),
        "out": Param(uniform_matrix(rng, TOY_V, HID + 1)),
    }


def s2s_forward(m: dict, src: list[int], tgt: list[int], reverse: bool):
    """Teacher-forced loss of tgt + <EOS> given src.  The decoder starts from the encoder's final (h, c)."""
    xs = src[::-1] if reverse else src
    h, c = Node([0.0] * HID), Node([0.0] * HID)
    for w in xs:
        h, c = n_lstm(m["enc"], n_embed(m["Ex"], w), h, c)
    loss, correct, prev = 0.0, [], GO
    for y in tgt + [EOS]:
        h, c = n_lstm(m["dec"], n_embed(m["Ey"], prev), h, c)
        l, pred = n_xent(n_matvec(m["out"], n_concat(h, ONE)), y)
        loss += l
        correct.append(pred == y)
        prev = y
    return loss, correct


def sgd_step(m: dict, lr: float, threshold: float = 5.0) -> float:
    params = list(m.values())
    s = math.sqrt(sum(g * g for p in params for row in p.g for g in row))
    scale = threshold / s if s > threshold else 1.0
    for p in params:
        for w, g in zip(p.w, p.g):
            for j in range(len(w)):
                w[j] -= lr * scale * g[j]
                g[j] = 0.0
    return s


def toy_pair(rng: random.Random, length: int) -> tuple[list[int], list[int]]:
    src = [rng.randint(1, TOY_V - 1) for _ in range(length)]
    return src, list(src)                 # copy: monotonic alignment, like most of En->Fr


def train_s2s(reverse: bool, steps: int, seed: int = 0, lr: float = 0.5, lengths=(4, 8)):
    rng = random.Random(seed)
    m = make_seq2seq(seed)
    for _ in range(steps):
        src, tgt = toy_pair(rng, rng.randint(*lengths))
        TAPE.clear()
        s2s_forward(m, src, tgt, reverse)
        for fn in reversed(TAPE):
            fn()
        sgd_step(m, lr)
    return m


def eval_s2s(m: dict, reverse: bool, length: int, n: int = 150, seed: int = 99):
    rng = random.Random(seed + length)
    per_pos = [0] * (length + 1)
    nll = 0.0
    for _ in range(n):
        src, tgt = toy_pair(rng, length)
        TAPE.clear()
        loss, correct = s2s_forward(m, src, tgt, reverse)
        nll += loss
        for k, ok in enumerate(correct):
            per_pos[k] += ok
    acc = [a / n for a in per_pos[:length]]          # ignore the <EOS> position
    ppl = math.exp(nll / (n * (length + 1)))
    return acc, ppl


# ---------------------------------------------------------------------------
# Self-checks and demo
# ---------------------------------------------------------------------------

def section(title: str) -> None:
    print("\n" + title)
    print("-" * len(title))


def main() -> None:
    t_start = time.time()
    rng = random.Random(2014)

    # 1 -------------------------------------------------------------------
    section("1. Graves (2013) LSTM cell and a 4-layer encoder: v = final (h, c) of every layer")
    layers = [LSTMCell(rng, 5, 6)] + [LSTMCell(rng, 6, 6) for _ in range(3)]
    xs = [[rng.uniform(-1, 1) for _ in range(5)] for _ in range(7)]
    v = encode(layers, xs)
    flat = [a for h, c in v for a in h + c]
    print(f"  4 layers x (h, c) x 6 cells = {len(flat)} numbers represent the sentence")
    assert len(flat) == 4 * 2 * 6
    assert all(-1.0 < a < 1.0 for h, _ in v for a in h), "h = o * tanh(c) lies in (-1, 1)"
    # word order matters: the same bag of words in another order gives a different v
    v_perm = encode(layers, xs[::-1])
    diff = max(abs(a - b) for (h1, c1), (h2, c2) in zip(v, v_perm) for a, b in zip(h1 + c1, h2 + c2))
    print(f"  same vectors, reversed order -> max |v - v'| = {diff:.3f} (an LSTM is not a bag of words)")
    assert diff > 1e-3
    # with zero peepholes the cell is the common peephole-free LSTM
    cell = LSTMCell(random.Random(3), 4, 4, peephole=False)
    x, h0, c0 = [0.3, -0.2, 0.5, 0.1], [0.1] * 4, [0.2] * 4
    h1, c1 = cell.step(x, h0, c0)
    a = matvec(cell.w, x + h0 + [1.0])
    i_ = [sigmoid(t) for t in a[:4]]
    f_ = [sigmoid(t) for t in a[4:8]]
    g_ = [math.tanh(t) for t in a[8:12]]
    o_ = [sigmoid(t) for t in a[12:]]
    c_ref = [f_[k] * c0[k] + i_[k] * g_[k] for k in range(4)]
    assert max(abs(p - q) for p, q in zip(c1, c_ref)) < 1e-12
    assert max(abs(p - o_[k] * math.tanh(c_ref[k])) for k, p in enumerate(h1)) < 1e-12
    print("  peephole weights = 0 reduces the Graves cell to the usual LSTM: OK")

    # 2 -------------------------------------------------------------------
    section("2. The size ledger of Sec. 3.4-3.5")
    d, n_layers, v_src, v_tgt = 1000, 4, 160_000, 80_000
    per_layer = 4 * d * (d + d)                    # 4 gates x 1000 x (1000 input + 1000 recurrent)
    lstm = n_layers * per_layer
    emb_src, emb_tgt, softmax_w = v_src * d, v_tgt * d, v_tgt * d
    total = 2 * lstm + emb_src + emb_tgt + softmax_w
    print(f"  one LSTM layer: 4 x {d} x ({d}+{d}) = {per_layer / 1e6:.0f}M; 4 layers = {lstm / 1e6:.0f}M "
          f"per LSTM, encoder + decoder = {2 * lstm / 1e6:.0f}M   (paper: 64M = 32M + 32M)")
    print(f"  embeddings {emb_src / 1e6:.0f}M (src) + {emb_tgt / 1e6:.0f}M (tgt) + softmax {softmax_w / 1e6:.0f}M "
          f"-> total {total / 1e6:.0f}M   (paper: 384M)")
    assert lstm == 32_000_000 and 2 * lstm == 64_000_000
    assert total == 384_000_000                    # biases / peepholes (~0.1M) are below the rounding
    biases = 2 * n_layers * (4 * d + 3 * d) + v_tgt
    print(f"  biases + peepholes + softmax bias = {biases / 1e6:.3f}M, invisible at the paper's precision")
    assert biases < 0.5e6
    print(f"  sentence vector: {n_layers} layers x (h, c) x {d} = {n_layers * 2 * d} numbers   (paper: 8000)")
    assert n_layers * 2 * d == 8000
    shard = v_tgt // 4
    print(f"  softmax on 4 GPUs: each multiplies by a {d} x {shard} matrix   (paper: 1000 x 20000)")
    assert shard == 20_000
    print(f"  8-GPU speed 6,300 vs 1,700 words/s on 1 GPU = {6300 / 1700:.1f}x")
    tokens = 348e6 + 304e6
    days = 7.5 * tokens / 6300 / 86400
    print(f"  7.5 epochs x (348M + 304M) words / 6,300 words/s = {days:.1f} days   (paper: 'about a ten days')")
    assert 8.5 < days < 9.5

    # 3 -------------------------------------------------------------------
    section("3. Eq. (1) + <EOS>: one distribution over outputs of every length")
    dec = TinyDecoder(random.Random(7), vocab=3, n=4)
    v_toy = ([0.2, -0.1, 0.4, 0.0], [0.5, 0.3, -0.2, 0.1])
    prev_mass = 0.0
    for max_len in (1, 2, 4, 6, 8, 10):
        mass = sum(math.exp(dec.seq_logprob(v_toy, s)) for s in enumerate_sequences(3, max_len))
        # mass not yet ended = p(no <EOS> in the first max_len steps)
        state, prev, alive = v_toy, dec.vocab, [(1.0, v_toy, dec.vocab)]
        for _ in range(max_len):
            nxt = []
            for p, st, pv in alive:
                lps, ns = dec.logprobs(st, pv)
                nxt += [(p * math.exp(lps[w]), ns, w) for w in range(1, 3)]
            alive = nxt
        tail = sum(p for p, _, _ in alive)
        print(f"  outputs with <= {max_len - 1:>2} words: total prob {mass:.6f}; still running {tail:.6f}; "
              f"sum {mass + tail:.6f}")
        assert abs(mass + tail - 1.0) < 1e-9 and mass >= prev_mass
        prev_mass = mass
    assert prev_mass > 0.95

    # 4 -------------------------------------------------------------------
    section("4. Reversing the source (Sec. 3.3): same average lag, minimal lag T+1 -> 2")
    print("  sequence fed to the LSTM: source words, <EOS>, then target words (fig. 1)")
    print("  word a_i aligns with alpha_i; lag = steps between reading a_i and emitting alpha_i")
    for T in (3, 10, 30):
        # source occupies positions 1..T, target word i is emitted at position T + 1 + i
        fwd = [(T + 1 + i) - i for i in range(1, T + 1)]
        rev = [(T + 1 + i) - (T + 1 - i) for i in range(1, T + 1)]
        print(f"  T={T:>2}: normal  min {min(fwd):>2} mean {sum(fwd) / T:5.1f} | "
              f"reversed min {min(rev):>2} mean {sum(rev) / T:5.1f} max {max(rev):>2}")
        assert sum(fwd) == sum(rev)                     # 'the average distance ... is unchanged'
        assert min(fwd) == T + 1 and min(rev) == 2      # 'the problem's minimal time lag is greatly reduced'
        assert max(rev) == 2 * T                        # ... at the price of a longer maximal lag
    print("  paper (single LSTM): perplexity 5.8 -> 4.7, BLEU 25.9 -> 30.6 with reversal")

    # 5 -------------------------------------------------------------------
    section("5. Beam search (Sec. 3.2) vs exhaustive search, and n-best rescoring")
    dec = TinyDecoder(random.Random(11), vocab=4, n=4)
    max_len, trials = 6, 40
    hits, gap = {1: 0, 2: 0, 12: 0}, {1: 0.0, 2: 0.0, 12: 0.0}
    for t in range(trials):
        r = random.Random(100 + t)
        v_toy = ([r.uniform(-1, 1) for _ in range(4)], [r.uniform(-1, 1) for _ in range(4)])
        best = max((dec.seq_logprob(v_toy, s), s) for s in enumerate_sequences(4, max_len))
        for B in hits:
            got = beam_search(dec, v_toy, B, max_len)
            assert got[0] <= best[0] + 1e-12            # beam search is approximate: never beats exact
            hits[B] += abs(got[0] - best[0]) < 1e-12
            gap[B] += (best[0] - got[0]) / trials
    print("  untrained toy decoder (flat distributions, so harder for a small beam than a trained model):")
    for B in hits:
        print(f"  beam size {B:>2}: exact argmax T^ found in {hits[B]:>2}/{trials}; "
              f"mean log p gap to exact {gap[B]:.3f}")
    assert gap[12] <= gap[2] <= gap[1] and hits[12] == trials
    # rescoring: the LSTM can overturn the SMT ranking
    smt = [-10.0, -10.5, -11.0]
    lstm_lp = [-9.0, -6.0, -8.0]
    pick = rescore(smt, lstm_lp)
    print(f"  1000-best rescoring toy: SMT prefers #0, even average (SMT + LSTM) / 2 picks #{pick}")
    assert pick == 1

    # 6 -------------------------------------------------------------------
    section("6. Training recipe of Sec. 3.4")
    w = uniform_matrix(random.Random(0), 200, 200)
    flatw = [a for row in w for a in row]
    print(f"  init U(-0.08, 0.08): min {min(flatw):.4f}, max {max(flatw):.4f}, "
          f"std {math.sqrt(sum(a * a for a in flatw) / len(flatw)):.4f} (theory 0.08/sqrt(3) = {0.08 / 3 ** .5:.4f})")
    assert -0.08 <= min(flatw) and max(flatw) <= 0.08
    sched = [(e / 2, learning_rate(e / 2)) for e in range(0, 15)]
    print("  lr by epoch: " + ", ".join(f"{e:g}:{lr:.4g}" for e, lr in sched if e >= 4.5))
    assert learning_rate(4.9) == 0.7 and abs(learning_rate(7.4) - 0.7 / 32) < 1e-12
    g = clip_gradient([6.0, 8.0])
    print(f"  clip: g = (6, 8), s = 10 > 5 -> g = {g}; g = (3, 4) stays {clip_gradient([3.0, 4.0])}")
    assert g == [3.0, 4.0] and clip_gradient([3.0, 4.0]) == [3.0, 4.0]
    # bucketing: 'Most sentences are short (e.g., length 20-30) but some ... > 100'
    lr_ = random.Random(5)
    lengths = [max(1, min(150, int(lr_.lognormvariate(math.log(24), 0.45)))) for _ in range(128 * 400)]
    real = sum(lengths)
    random_cost = padded_cost(lengths, 128)
    bucket_cost = padded_cost(sorted(lengths), 128)
    print(f"  {len(lengths)} toy sentences (median ~24, {sum(L > 100 for L in lengths)} longer than 100): "
          f"padded compute random {random_cost / real:.2f}x real tokens, sorted {bucket_cost / real:.2f}x "
          f"-> {random_cost / bucket_cost:.1f}x less padded work (paper: 2x end-to-end; depends on the length mix)")
    assert random_cost / bucket_cost > 1.8

    # 7 -------------------------------------------------------------------
    section("7. A tiny LSTM encoder-decoder on a copy task: normal vs reversed source")
    # gradient check of the hand-written LSTM backward pass
    gm = make_seq2seq(1)
    src, tgt = toy_pair(random.Random(2), 4)
    TAPE.clear()
    s2s_forward(gm, src, tgt, False)
    for fn in reversed(TAPE):
        fn()
    worst = 0.0
    for name, (r_, c_) in (("Ex", (2, 3)), ("Ey", (1, 1)), ("enc", (5, 7)), ("enc", (30, 20)),
                           ("dec", (60, 2)), ("dec", (80, EMB + HID)), ("out", (3, 4))):
        p, eps = gm[name], 1e-5
        analytic, keep = p.g[r_][c_], p.w[r_][c_]
        p.w[r_][c_] = keep + eps
        TAPE.clear()
        lp = s2s_forward(gm, src, tgt, False)[0]
        p.w[r_][c_] = keep - eps
        TAPE.clear()
        lm = s2s_forward(gm, src, tgt, False)[0]
        p.w[r_][c_] = keep
        worst = max(worst, abs(analytic - (lp - lm) / (2 * eps)))
    print(f"  gradient check (7 weights in embeddings, both LSTMs, softmax): max error {worst:.1e}")
    assert worst < 1e-6
    for p in gm.values():
        for row in p.g:
            row[:] = [0.0] * len(row)

    steps = 3000
    t0 = time.time()
    m_fwd = train_s2s(False, steps)
    m_rev = train_s2s(True, steps)
    print(f"  trained both models in {time.time() - t0:.1f}s "
          f"({steps} sentences of length 4-8 each, SGD lr 0.5, gradient norm clipped at 5, U(-0.08, 0.08) init)")
    L = 8
    acc_f, ppl_f = eval_s2s(m_fwd, False, L)
    acc_r, ppl_r = eval_s2s(m_rev, True, L)
    print(f"  test on length {L}: per-position accuracy of target word i (chance = {1 / (TOY_V - 1):.2f})")
    print("       i: " + " ".join(f"{i + 1:>5}" for i in range(L)) + " |  mean | perplexity")
    print("  normal: " + " ".join(f"{a:5.2f}" for a in acc_f) + f" | {sum(acc_f) / L:5.2f} | {ppl_f:6.2f}")
    print("  revers: " + " ".join(f"{a:5.2f}" for a in acc_r) + f" | {sum(acc_r) / L:5.2f} | {ppl_r:6.2f}")
    assert ppl_r < ppl_f, "reversal should lower test perplexity"
    assert sum(acc_r[:3]) > sum(acc_f[:3]) + 0.3, "the first target words gain most"
    assert sum(acc_r) > sum(acc_f), "reversal should raise overall accuracy"

    print(f"\nTotal time {time.time() - t_start:.1f}s")
    print("全部自检通过 (all self-checks passed).")


if __name__ == "__main__":
    main()
