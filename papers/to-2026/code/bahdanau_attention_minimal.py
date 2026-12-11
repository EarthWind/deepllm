"""Bahdanau (additive) attention, implemented with no dependencies.

Companion code for Bahdanau, Cho & Bengio, "Neural Machine Translation by
Jointly Learning to Align and Translate" (arXiv:1409.0473, ICLR 2015).

It does not reproduce the WMT'14 English-to-French system.  It isolates the
pieces that define RNNsearch and checks their invariants:

1. the alignment model e_ij = v_a^T tanh(W_a s_{i-1} + U_a h_j), the softmax
   weights alpha_ij and the context c_i = sum_j alpha_ij h_j (Eq. 5-6 and
   Appendix A.1.2), including the "pre-compute U_a h_j" trick;
2. the gated hidden unit of Appendix A.1.1 and a bidirectional encoder whose
   annotations are h_j = [fwd_h_j ; bwd_h_j] (Sec. 3.2, Eq. 7);
3. one full decoder step of Appendix A.2.2 (s_0 = tanh(W_s bwd_h_1), gated
   update, deep output with a maxout layer);
4. the degenerate case: fixing c_i to fwd_h_{T_x} gives an RNN Encoder-Decoder;
5. the T_x x T_y cost of the alignment model;
6. a tiny trainable RNNsearch vs. a fixed-vector RNNencdec on a toy
   reordering task (sort the input tokens), trained with hand-written
   reverse-mode gradients and Adam, to show that the attention model's
   alignment is learned from the translation loss alone.

Run:
    python3 bahdanau_attention_minimal.py
"""

from __future__ import annotations

import math
import random
import time
from typing import Callable

Vector = list[float]
Matrix = list[list[float]]


# ---------------------------------------------------------------------------
# Small linear-algebra helpers
# ---------------------------------------------------------------------------

def matvec(w: Matrix, x: Vector) -> Vector:
    return [sum(a * b for a, b in zip(row, x)) for row in w]


def vadd(*vs: Vector) -> Vector:
    return [sum(t) for t in zip(*vs)]


def vtanh(x: Vector) -> Vector:
    return [math.tanh(a) for a in x]


def sigmoid(x: Vector) -> Vector:
    return [1.0 / (1.0 + math.exp(-a)) for a in x]


def hadamard(a: Vector, b: Vector) -> Vector:
    return [p * q for p, q in zip(a, b)]


def dot(a: Vector, b: Vector) -> float:
    return sum(p * q for p, q in zip(a, b))


def softmax(e: Vector) -> Vector:
    m = max(e)
    ex = [math.exp(a - m) for a in e]
    z = sum(ex)
    return [a / z for a in ex]


def rand_matrix(rng: random.Random, rows: int, cols: int, std: float) -> Matrix:
    return [[rng.gauss(0.0, std) for _ in range(cols)] for _ in range(rows)]


# ---------------------------------------------------------------------------
# 1. Alignment model, soft alignment and context vector (Eq. 5-6, A.1.2)
# ---------------------------------------------------------------------------

def additive_score(v_a: Vector, w_a: Matrix, u_a: Matrix, s_prev: Vector, h_j: Vector) -> float:
    """e_ij = a(s_{i-1}, h_j) = v_a^T tanh(W_a s_{i-1} + U_a h_j)."""
    return dot(v_a, vtanh(vadd(matvec(w_a, s_prev), matvec(u_a, h_j))))


def attention_naive(v_a, w_a, u_a, s_prev, annotations):
    """Recompute U_a h_j for every (i, j) pair."""
    e = [additive_score(v_a, w_a, u_a, s_prev, h) for h in annotations]
    alpha = softmax(e)
    c = [sum(alpha[j] * annotations[j][k] for j in range(len(annotations)))
         for k in range(len(annotations[0]))]
    return e, alpha, c


def attention_precomputed(v_a, w_a, keys, s_prev, annotations):
    """Same as above, but keys[j] = U_a h_j was computed once per sentence."""
    q = matvec(w_a, s_prev)                       # once per target position i
    e = [dot(v_a, vtanh(vadd(q, k))) for k in keys]
    alpha = softmax(e)
    c = [sum(alpha[j] * annotations[j][k] for j in range(len(annotations)))
         for k in range(len(annotations[0]))]
    return e, alpha, c


# ---------------------------------------------------------------------------
# 2. Gated hidden unit (Appendix A.1.1) and the BiRNN encoder (Sec. 3.2)
# ---------------------------------------------------------------------------

class GatedUnit:
    """s_i = (1 - z_i) * s_{i-1} + z_i * s~_i  (Appendix A.1.1).

    s~_i = tanh(W e + U [r_i * s_{i-1}] + C c_i)
    z_i  = sigmoid(W_z e + U_z s_{i-1} + C_z c_i)
    r_i  = sigmoid(W_r e + U_r s_{i-1} + C_r c_i)

    With ctx_dim = 0 the C terms vanish, which is the encoder version
    (footnote 8: "simply ignoring the context vector c_i").
    """

    def __init__(self, rng: random.Random, in_dim: int, hid: int, ctx_dim: int = 0, std: float = 0.3):
        self.hid, self.ctx_dim = hid, ctx_dim
        self.W, self.Wz, self.Wr = (rand_matrix(rng, hid, in_dim, std) for _ in range(3))
        self.U, self.Uz, self.Ur = (rand_matrix(rng, hid, hid, std) for _ in range(3))
        self.C, self.Cz, self.Cr = (rand_matrix(rng, hid, ctx_dim, std) for _ in range(3))
        self.z_bias = [0.0] * hid   # bias terms are omitted in the paper; kept here only for tests

    def step(self, s_prev: Vector, e: Vector, c: Vector | None = None) -> Vector:
        c = c if self.ctx_dim else []          # encoder: no context, C c = 0
        z = sigmoid(vadd(matvec(self.Wz, e), matvec(self.Uz, s_prev), self._ctx(self.Cz, c), self.z_bias))
        r = sigmoid(vadd(matvec(self.Wr, e), matvec(self.Ur, s_prev), self._ctx(self.Cr, c)))
        s_tilde = vtanh(vadd(matvec(self.W, e), matvec(self.U, hadamard(r, s_prev)), self._ctx(self.C, c)))
        return [(1.0 - zk) * sk + zk * tk for zk, sk, tk in zip(z, s_prev, s_tilde)]

    def _ctx(self, m: Matrix, c: Vector) -> Vector:
        return matvec(m, c) if self.ctx_dim else [0.0] * self.hid


def run_rnn(cell: GatedUnit, inputs: list[Vector]) -> list[Vector]:
    h = [0.0] * cell.hid           # fwd_h_0 = 0
    out = []
    for x in inputs:
        h = cell.step(h, x)
        out.append(h)
    return out


def birnn_annotations(fwd: GatedUnit, bwd: GatedUnit, embedded: list[Vector]):
    """h_j = [fwd_h_j ; bwd_h_j] (Eq. 7).  Returns (annotations, fwd states, bwd states)."""
    f = run_rnn(fwd, embedded)
    b = run_rnn(bwd, embedded[::-1])[::-1]     # read x_{T_x} ... x_1, then re-align to j
    return [fj + bj for fj, bj in zip(f, b)], f, b


# ---------------------------------------------------------------------------
# 3. One decoder step of Appendix A.2.2 (gated update + deep output / maxout)
# ---------------------------------------------------------------------------

def maxout(t_tilde: Vector) -> Vector:
    """t_i = [max(t~_{2j-1}, t~_{2j})]_{j=1..l}."""
    return [max(t_tilde[2 * j], t_tilde[2 * j + 1]) for j in range(len(t_tilde) // 2)]


def decoder_step(p: dict, s_prev: Vector, y_prev_emb: Vector, annotations: list[Vector], keys: list[Vector]):
    """Given s_{i-1}, e(y_{i-1}) and the annotations, return (p(y_i), s_i, alpha_i, c_i)."""
    _, alpha, c = attention_precomputed(p["v_a"], p["W_a"], keys, s_prev, annotations)   # uses s_{i-1}
    s = p["dec"].step(s_prev, y_prev_emb, c)                                              # s_i = f(s_{i-1}, y_{i-1}, c_i)
    t_tilde = vadd(matvec(p["U_o"], s_prev), matvec(p["V_o"], y_prev_emb), matvec(p["C_o"], c))
    probs = softmax(matvec(p["W_o"], maxout(t_tilde)))                                  # p(y_i) ∝ exp(y_i^T W_o t_i)
    return probs, s, alpha, c


# ---------------------------------------------------------------------------
# 6. A tiny trainable RNNsearch / RNNencdec with reverse-mode gradients
# ---------------------------------------------------------------------------
#
# For speed, the trainable toy uses plain tanh recurrences (Eq. 1 with
# f = tanh) instead of gated units, and a linear output layer instead of
# maxout.  The alignment model, the BiRNN annotations, s_0 = tanh(W_s bwd_h_1)
# and the fact that e_ij is scored with s_{i-1} follow the paper.

class Param:
    def __init__(self, rng: random.Random, rows: int, cols: int, std: float):
        self.w = rand_matrix(rng, rows, cols, std)
        self.g = [[0.0] * cols for _ in range(rows)]
        self.m = [[0.0] * cols for _ in range(rows)]
        self.v = [[0.0] * cols for _ in range(rows)]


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


def n_add(*xs: Node) -> Node:
    out = Node([sum(t) for t in zip(*(x.v for x in xs))])

    def backward():
        for x in xs:
            for i, g in enumerate(out.g):
                x.g[i] += g
    TAPE.append(backward)
    return out


def n_tanh(x: Node) -> Node:
    out = Node([math.tanh(a) for a in x.v])

    def backward():
        for i, (y, g) in enumerate(zip(out.v, out.g)):
            x.g[i] += g * (1.0 - y * y)
    TAPE.append(backward)
    return out


def n_concat(a: Node, b: Node) -> Node:
    out, k = Node(a.v + b.v), len(a.v)

    def backward():
        for i, g in enumerate(out.g):
            if i < k:
                a.g[i] += g
            else:
                b.g[i - k] += g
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


def n_attend(v_a: Param, q: Node, keys: list[Node], values: list[Node]):
    """alpha = softmax_j(v_a^T tanh(q + keys_j)),  c = sum_j alpha_j values_j."""
    v = v_a.w[0]
    th = [[math.tanh(a + b) for a, b in zip(q.v, k.v)] for k in keys]
    alpha = softmax([dot(v, t) for t in th])
    dim = len(values[0].v)
    out = Node([sum(alpha[j] * values[j].v[i] for j in range(len(values))) for i in range(dim)])

    def backward():
        g_alpha = [dot(out.g, vj.v) for vj in values]
        for j, vj in enumerate(values):
            for i, g in enumerate(out.g):
                vj.g[i] += alpha[j] * g
        mean = dot(alpha, g_alpha)
        for j, t in enumerate(th):
            ge = alpha[j] * (g_alpha[j] - mean)          # softmax Jacobian
            for i, ti in enumerate(t):
                v_a.g[0][i] += ge * ti
                gp = ge * v[i] * (1.0 - ti * ti)
                q.g[i] += gp
                keys[j].g[i] += gp
    TAPE.append(backward)
    return out, alpha


def n_xent(logits: Node, target: int):
    p = softmax(logits.v)

    def backward():
        for i in range(len(p)):
            logits.g[i] += p[i] - (1.0 if i == target else 0.0)
    TAPE.append(backward)
    return -math.log(p[target]), max(range(len(p)), key=p.__getitem__)


VOCAB = 12          # toy "source/target words" 0..11
BOS = VOCAB         # y_0
EMB, HID, DEC, ALN = 6, 8, 12, 12        # m, n (per direction), decoder n, alignment n'


def make_model(rng: random.Random, attention: bool, std: float = 0.2) -> dict:
    shapes = dict(Ex=(VOCAB, EMB), Ey=(VOCAB + 1, EMB),
                  Wf=(HID, EMB), Uf=(HID, HID), Wb=(HID, EMB), Ub=(HID, HID),
                  Ws=(DEC, HID),
                  Wd=(DEC, EMB), Ud=(DEC, DEC), Cd=(DEC, 2 * HID),
                  Wa=(ALN, DEC), Ua=(ALN, 2 * HID), va=(1, ALN),
                  Wo=(VOCAB, DEC + 2 * HID + EMB))
    model = {k: Param(rng, r, c, std) for k, (r, c) in shapes.items()}
    model["attention"] = attention
    return model


def forward(model: dict, x: list[int], y: list[int]):
    """Teacher-forced pass.  Returns (loss, #correct, alignment rows)."""
    T = len(x)
    xe = [n_embed(model["Ex"], t) for t in x]
    fwd, h = [], Node([0.0] * HID)
    for e in xe:
        h = n_tanh(n_add(n_matvec(model["Wf"], e), n_matvec(model["Uf"], h)))
        fwd.append(h)
    bwd, h = [None] * T, Node([0.0] * HID)
    for j in range(T - 1, -1, -1):
        h = n_tanh(n_add(n_matvec(model["Wb"], xe[j]), n_matvec(model["Ub"], h)))
        bwd[j] = h
    ann = [n_concat(fwd[j], bwd[j]) for j in range(T)]           # h_j = [fwd_h_j ; bwd_h_j]
    s = n_tanh(n_matvec(model["Ws"], bwd[0]))                     # s_0 = tanh(W_s bwd_h_1)
    if model["attention"]:
        keys = [n_matvec(model["Ua"], a) for a in ann]           # U_a h_j, once per sentence
    else:
        fixed = n_concat(fwd[-1], Node([0.0] * HID))              # c_i := fwd_h_{T_x} (zero-padded)
    loss, correct, rows, prev = 0.0, 0, [], BOS
    for target in y:
        if model["attention"]:
            c, alpha = n_attend(model["va"], n_matvec(model["Wa"], s), keys, ann)   # scored with s_{i-1}
            rows.append(alpha)
        else:
            c = fixed
        ey = n_embed(model["Ey"], prev)
        s = n_tanh(n_add(n_matvec(model["Wd"], ey), n_matvec(model["Ud"], s), n_matvec(model["Cd"], c)))
        logits = n_matvec(model["Wo"], n_concat(n_concat(s, c), ey))                 # g(y_{i-1}, s_i, c_i)
        l, pred = n_xent(logits, target)
        loss += l
        correct += pred == target
        prev = target
    return loss, correct, rows


def backward_pass() -> None:
    for fn in reversed(TAPE):
        fn()


def adam_update(model: dict, lr: float, t: int, b1: float = 0.9, b2: float = 0.999, clip: float = 1.0) -> None:
    params = [p for p in model.values() if isinstance(p, Param)]
    norm = math.sqrt(sum(g * g for p in params for row in p.g for g in row))
    scale = clip / norm if norm > clip else 1.0          # rescale the whole gradient to L2 norm <= 1 (App. B.2)
    for p in params:
        for w, g, m, v in zip(p.w, p.g, p.m, p.v):
            for j in range(len(w)):
                gj = g[j] * scale
                m[j] = b1 * m[j] + (1 - b1) * gj
                v[j] = b2 * v[j] + (1 - b2) * gj * gj
                w[j] -= lr * (m[j] / (1 - b1 ** t)) / (math.sqrt(v[j] / (1 - b2 ** t)) + 1e-8)
                g[j] = 0.0


def toy_pair(rng: random.Random, length: int) -> tuple[list[int], list[int]]:
    """Source: `length` distinct tokens; target: the same tokens sorted."""
    x = rng.sample(range(VOCAB), length)
    return x, sorted(x)


def train(attention: bool, steps: int, max_len: int, seed: int = 0, lr: float = 0.01) -> dict:
    rng = random.Random(seed)
    model = make_model(rng, attention)
    for t in range(1, steps + 1):
        x, y = toy_pair(rng, rng.randint(2, max_len))
        TAPE.clear()
        forward(model, x, y)
        backward_pass()
        adam_update(model, lr, t)
    return model


def evaluate(model: dict, length: int, n: int = 60, seed: int = 7):
    """Token accuracy (teacher forcing) and, for RNNsearch, how often argmax_j alpha_ij hits the right source position."""
    rng = random.Random(seed * 1000 + length)
    tok = hit = 0
    for _ in range(n):
        x, y = toy_pair(rng, length)
        TAPE.clear()
        _, c, rows = forward(model, x, y)
        tok += c
        for i, alpha in enumerate(rows):
            hit += x[max(range(length), key=alpha.__getitem__)] == y[i]
    return tok / (n * length), hit / (n * length)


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
    section("1. Additive alignment: e_ij = v_a^T tanh(W_a s_{i-1} + U_a h_j)")
    n, n_ali, Tx = 4, 5, 6                      # decoder size n, alignment size n', source length
    annotations = [[rng.gauss(0, 1) for _ in range(2 * n)] for _ in range(Tx)]   # h_j in R^{2n}
    s_prev = [rng.gauss(0, 1) for _ in range(n)]
    W_a = rand_matrix(rng, n_ali, n, 0.5)       # W_a in R^{n' x n}
    U_a = rand_matrix(rng, n_ali, 2 * n, 0.5)   # U_a in R^{n' x 2n}
    v_a = [rng.gauss(0, 1) for _ in range(n_ali)]
    e1, alpha1, c1 = attention_naive(v_a, W_a, U_a, s_prev, annotations)
    keys = [matvec(U_a, h) for h in annotations]
    e2, alpha2, c2 = attention_precomputed(v_a, W_a, keys, s_prev, annotations)
    print("  energies e_ij :", " ".join(f"{e:+.3f}" for e in e1))
    print("  weights alpha :", " ".join(f"{a:.3f}" for a in alpha1))
    print(f"  sum(alpha) = {sum(alpha1):.12f}, |c_i| = {len(c1)} = 2n")
    assert abs(sum(alpha1) - 1.0) < 1e-12 and all(a > 0 for a in alpha1)
    assert len(c1) == 2 * n
    assert e1 == e2 and alpha1 == alpha2 and c1 == c2, "pre-computing U_a h_j must not change anything"
    print("  pre-computing U_a h_j once per sentence gives bit-identical e, alpha, c")
    # c_i is an expectation over alignments: one-hot alpha picks h_j, equal energies give the mean
    j_star = 2
    c_onehot = [sum((1.0 if j == j_star else 0.0) * annotations[j][k] for j in range(Tx)) for k in range(2 * n)]
    assert c_onehot == annotations[j_star]
    uniform = softmax([0.7] * Tx)
    c_mean = [sum(uniform[j] * annotations[j][k] for j in range(Tx)) for k in range(2 * n)]
    assert all(abs(a - sum(h[k] for h in annotations) / Tx) < 1e-12 for k, a in enumerate(c_mean))
    print("  one-hot alpha -> c_i = h_j (hard alignment); equal energies -> c_i = mean of annotations")
    # adding the same constant to every e_ij does not change alpha (softmax is shift-invariant)
    assert all(abs(a - b) < 1e-12 for a, b in zip(softmax([e + 3.0 for e in e1]), alpha1))

    # 2 -------------------------------------------------------------------
    section("2. Gated hidden unit (App. A.1.1) and BiRNN annotations (Sec. 3.2)")
    m, n = 3, 4
    E = rand_matrix(rng, 10, m, 0.5)            # shared embedding for both directions (App. A.2.1)
    fwd, bwd = GatedUnit(rng, m, n), GatedUnit(rng, m, n)
    sentence = [3, 1, 4, 1, 5]
    emb = [E[w] for w in sentence]
    ann, f_states, b_states = birnn_annotations(fwd, bwd, emb)
    print(f"  T_x = {len(sentence)}, each annotation h_j has 2n = {len(ann[0])} dims")
    assert all(len(h) == 2 * n for h in ann)
    assert ann[0][:n] == f_states[0] and ann[0][n:] == b_states[0]
    # bwd_h_1 has read the whole sentence; fwd_h_1 has read only x_1
    print("  fwd_h_1 reads x_1 only; bwd_h_1 has read x_{T_x} ... x_1 (used for s_0)")
    # changing the last word changes bwd_h_1 but not fwd_h_1
    _, f2, b2 = birnn_annotations(fwd, bwd, emb[:-1] + [E[9]])
    assert f2[0] == f_states[0] and b2[0] != b_states[0]
    print("  editing x_{T_x} leaves fwd_h_1 unchanged but changes bwd_h_1: h_j sees both sides")
    # update gate z -> 0 keeps the old state; z -> 1 replaces it with s~
    cell = GatedUnit(rng, m, n)
    s0 = [0.3, -0.2, 0.5, 0.1]
    cell.z_bias = [-60.0] * n
    assert all(abs(a - b) < 1e-12 for a, b in zip(cell.step(s0, E[2]), s0))
    cell.z_bias = [0.0] * n
    print("  update gate z_i ~ 0 copies s_{i-1} unchanged (the 'carry' path of the gated unit)")

    # 3 -------------------------------------------------------------------
    section("3. One RNNsearch decoder step (App. A.2.2) with deep output + maxout")
    Ky, m, n, n_ali, l = 7, 3, 4, 5, 3
    p = {"dec": GatedUnit(rng, m, n, ctx_dim=2 * n),
         "W_a": rand_matrix(rng, n_ali, n, 2.0), "U_a": rand_matrix(rng, n_ali, 2 * n, 1.0),
         "v_a": [rng.gauss(0, 1) for _ in range(n_ali)],
         "U_o": rand_matrix(rng, 2 * l, n, 0.5), "V_o": rand_matrix(rng, 2 * l, m, 0.5),
         "C_o": rand_matrix(rng, 2 * l, 2 * n, 0.5), "W_o": rand_matrix(rng, Ky, l, 0.5)}
    W_s = rand_matrix(rng, n, n, 0.5)
    s = vtanh(matvec(W_s, b_states[0]))                     # s_0 = tanh(W_s bwd_h_1)
    keys = [matvec(p["U_a"], h) for h in ann]
    Ey = rand_matrix(rng, Ky, m, 0.5)
    y_prev, rows3 = 0, []
    for i in range(1, 4):
        probs, s, alpha, c = decoder_step(p, s, Ey[y_prev], ann, keys)
        y_prev = max(range(Ky), key=probs.__getitem__)
        print(f"  i={i}: |s_i| = {math.sqrt(dot(s, s)):.3f}  alpha = [{', '.join(f'{a:.2f}' for a in alpha)}]  y_i = {y_prev}  sum p = {sum(probs):.6f}")
        assert abs(sum(probs) - 1.0) < 1e-12 and len(c) == 2 * n
        rows3.append(alpha)
    assert rows3[0] != rows3[1], "alpha must change with i because s_{i-1} changes"
    assert maxout([1.0, -2.0, 0.5, 3.0, -1.0, -4.0]) == [1.0, 3.0, -1.0]
    print("  maxout halves 2l -> l: [1,-2 | .5,3 | -1,-4] -> [1, 3, -1]")

    # 4 -------------------------------------------------------------------
    section("4. Degenerate case: fix c_i = fwd_h_{T_x} -> RNN Encoder-Decoder")

    def decode_with_context(ctx_fn, steps=4):
        st, yp, out = vtanh(matvec(W_s, b_states[0])), 0, []
        for i in range(steps):
            c_i = ctx_fn(st)
            st = p["dec"].step(st, Ey[yp], c_i)
            yp = max(range(Ky), key=lambda k: dot(p["W_o"][k], maxout(vadd(
                matvec(p["U_o"], st), matvec(p["V_o"], Ey[yp]), matvec(p["C_o"], c_i)))))
            out.append((tuple(st), yp))
        return out

    last = f_states[-1] + [0.0] * n                       # fwd_h_{T_x}, padded to 2n
    encdec = decode_with_context(lambda st: last)
    # RNNsearch whose only annotation is fwd_h_{T_x}: softmax over one score is 1, so c_i = fwd_h_{T_x}
    one_key = [matvec(p["U_a"], last)]
    forced = decode_with_context(lambda st: attention_precomputed(p["v_a"], p["W_a"], one_key, st, [last])[2])
    search = decode_with_context(lambda st: attention_precomputed(p["v_a"], p["W_a"], keys, st, ann)[2])
    assert encdec == forced
    assert encdec != search
    print("  RNNsearch with a single annotation fwd_h_{T_x} == decoder with fixed c = fwd_h_{T_x}")
    print("  with c_i from the alignment model the states differ: c_i now changes with i")

    # 5 -------------------------------------------------------------------
    section("5. Cost of the alignment model: T_x x T_y scores per sentence pair")
    n = n_ali = 1000                               # App. A.2.3: n = n' = 1000, annotations are 2n
    for tx, ty in [(30, 30), (50, 50), (30, 50)]:
        pairs = tx * ty
        pre = tx * n_ali * 2 * n                  # U_a h_j: once per source word
        query = ty * n_ali * n                    # W_a s_{i-1}: once per target word
        score = pairs * n_ali                     # v_a^T tanh(.) per (i, j)
        naive = pairs * (n_ali * 2 * n + n_ali * n + n_ali)
        print(f"  T_x={tx:>2}, T_y={ty:>2}: {pairs:>5} scores; "
              f"mult-adds with pre-compute {(pre + query + score) / 1e6:6.1f} M, without {naive / 1e9:5.2f} G")
    assert 30 * 30 == 900 and 50 * 50 == 2500 and 30 * 50 == 1500

    # 6 -------------------------------------------------------------------
    section("6. Toy task: sort the input tokens (train len 2-6, test up to 9)")
    # the hand-written backward pass must agree with finite differences
    gc_model = make_model(random.Random(1), attention=True)
    x, y = toy_pair(random.Random(2), 4)
    TAPE.clear()
    forward(gc_model, x, y)
    backward_pass()
    worst = 0.0
    for name in ("Ex", "Wf", "Ub", "Ws", "Cd", "Wa", "Ua", "va", "Wo"):
        prm, eps = gc_model[name], 1e-5
        analytic, keep = prm.g[0][1], prm.w[0][1]
        prm.w[0][1] = keep + eps
        TAPE.clear()
        lp = forward(gc_model, x, y)[0]
        prm.w[0][1] = keep - eps
        TAPE.clear()
        lm = forward(gc_model, x, y)[0]
        prm.w[0][1] = keep
        worst = max(worst, abs(analytic - (lp - lm) / (2 * eps)))
    print(f"  gradient check (9 weights incl. W_a, U_a, v_a): max |analytic - numeric| = {worst:.1e}")
    assert worst < 1e-6
    steps, max_len = 5000, 6
    t0 = time.time()
    search_model = train(attention=True, steps=steps, max_len=max_len)
    t1 = time.time()
    encdec_model = train(attention=False, steps=steps, max_len=max_len)
    t2 = time.time()
    print(f"  trained RNNsearch in {t1 - t0:.1f}s and RNNencdec in {t2 - t1:.1f}s "
          f"({steps} sentences each, Adam, gradient norm clipped to 1)")
    print("  length | RNNencdec acc | RNNsearch acc | argmax_j alpha_ij on the right source word | chance")
    results = {}
    for length in (3, 6, 9):
        a_enc, _ = evaluate(encdec_model, length)
        a_srch, hit = evaluate(search_model, length)
        results[length] = (a_enc, a_srch, hit)
        mark = "  <- longer than any training sentence" if length > max_len else ""
        print(f"  {length:>6} | {a_enc:13.2f} | {a_srch:13.2f} | {hit:41.2f} | {1 / length:.2f}{mark}")
    # (a) the fixed-vector model is worse at every length; inside the training range it already
    #     loses accuracy from length 3 to 6 while RNNsearch barely moves
    assert all(results[L][1] > results[L][0] + 0.15 for L in results), "RNNsearch should beat the fixed vector"
    assert results[3][0] - results[6][0] > 0.05 > results[3][1] - results[6][1], "RNNencdec should degrade first"
    # (b) nobody told the model where to look: alignment emerges from the translation loss alone
    assert all(results[L][2] > 2.0 / L for L in results), "argmax alpha should hit the right word far above chance"
    assert results[6][2] > 0.6

    # show one learned alignment matrix
    rng_demo = random.Random(5)
    x, y = toy_pair(rng_demo, 6)
    TAPE.clear()
    _, _, rows = forward(search_model, x, y)
    shades = " .:-=+*#%@"
    print(f"\n  source x = {x}\n  target y = {y}  (rows: y_i, columns: x_j, darker = larger alpha_ij)")
    print("        " + " ".join(f"{w:>2}" for w in x))
    for yi, alpha in zip(y, rows):
        print(f"   {yi:>3} " + " ".join(" " + shades[min(9, int(a * 10))] for a in alpha))
    order = sorted(range(len(x)), key=x.__getitem__)
    print("  reordering the columns by value turns the permutation into a diagonal:")
    print("        " + " ".join(f"{x[j]:>2}" for j in order))
    for yi, alpha in zip(y, rows):
        print(f"   {yi:>3} " + " ".join(" " + shades[min(9, int(alpha[j] * 10))] for j in order))

    print(f"\nTotal time {time.time() - t_start:.1f}s")
    print("全部自检通过 (all self-checks passed).")


if __name__ == "__main__":
    main()
