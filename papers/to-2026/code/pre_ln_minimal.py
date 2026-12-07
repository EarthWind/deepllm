#!/usr/bin/env python3
"""Executable teaching examples for "On Layer Normalization in the Transformer
Architecture" (Xiong et al., ICML 2020, arXiv:2002.04745).

Standard library only. The model follows the paper's *theoretical* setting
(Section 3.3), not a full Transformer:

* single head, W^Q = W^K = 0, so attention is uniform; with one position the
  attention sub-layer reduces to x W^V;
* every weight matrix is d x d, Xavier init N(0, 2 / (d + d)) = N(0, 1/d);
  biases are zero; LayerNorm has gamma = 1, beta = 0;
* inputs are Gaussian vectors; loss is softmax cross-entropy through an
  embedding matrix W_emb, as in the paper.

What the script checks:

1. Lemma 2: E||x^{post,5}||^2 = 1.5 d for Post-LN; for Pre-LN the hidden-state
   norm grows linearly, (1 + l/2) d <= E||x_l||^2 <= (1 + 3l/2) d.
2. Lemma 3: ||J_LN(x)||_2 = sqrt(d) / ||x - mean(x)||, i.e. LayerNorm divides
   gradients by the scale of its input.
3. Theorem 1 / Figure 3: at initialization the gradient of the last FFN matrix
   W^{2,L} stays roughly constant with depth for Post-LN but shrinks like
   1/sqrt(L) for Pre-LN; across layers Post-LN gradients grow toward the
   output, Pre-LN gradients stay flat (paper's Fig. 3a,b). This last, per-layer
   claim is only "preliminary" in the paper (Appendix F, an upper bound); the
   toy here does NOT reproduce it -- see section 4 of the output.
4. The warm-up + inverse-square-root schedule of Eq. (1) vs Pre-LN without warm-up.

Run:
    python3 papers/to-2026/code/pre_ln_minimal.py
"""

from __future__ import annotations

import math
import random
from typing import List, Tuple

Vec = List[float]
Mat = List[List[float]]


# ---------------------------------------------------------------------------
# tiny linear algebra
# ---------------------------------------------------------------------------

def gauss_mat(rows: int, cols: int, std: float, rng: random.Random) -> Mat:
    return [[rng.gauss(0.0, std) for _ in range(cols)] for _ in range(rows)]


def vecmat(v: Vec, m: Mat) -> Vec:
    """Row vector times matrix: (1 x r) @ (r x c)."""
    cols = len(m[0])
    out = [0.0] * cols
    for vi, row in zip(v, m):
        if vi:
            for j in range(cols):
                out[j] += vi * row[j]
    return out


def matvec_t(m: Mat, g: Vec) -> Vec:
    """Gradient through y = v @ m: dv = m @ g."""
    return [sum(a * b for a, b in zip(row, g)) for row in m]


def add(a: Vec, b: Vec) -> Vec:
    return [x + y for x, y in zip(a, b)]


def sqnorm(v: Vec) -> float:
    return sum(x * x for x in v)


def layer_norm(v: Vec) -> Tuple[Vec, float]:
    d = len(v)
    mu = sum(v) / d
    sigma = math.sqrt(sum((x - mu) ** 2 for x in v) / d) + 1e-12
    return [(x - mu) / sigma for x in v], sigma


def layer_norm_backward(g: Vec, y: Vec, sigma: float) -> Vec:
    """Vector-Jacobian product of y = LN(v) with gamma = 1, beta = 0."""
    d = len(g)
    mg = sum(g) / d
    mgy = sum(a * b for a, b in zip(g, y)) / d
    return [(gi - mg - yi * mgy) / sigma for gi, yi in zip(g, y)]


def relu(v: Vec) -> Vec:
    return [x if x > 0 else 0.0 for x in v]


# ---------------------------------------------------------------------------
# the two architectures (Table 1 of the paper, one position, uniform attention)
# ---------------------------------------------------------------------------

class Model:
    def __init__(self, n_layers: int, d: int, vocab: int, pre_ln: bool, seed: int):
        rng = random.Random(seed)
        std = math.sqrt(2.0 / (d + d))  # Xavier for a d x d matrix
        self.pre_ln = pre_ln
        self.d = d
        self.layers = [
            {k: gauss_mat(d, d, std, rng) for k in ("WV", "W1", "W2")} for _ in range(n_layers)
        ]
        self.emb = gauss_mat(d, vocab, math.sqrt(2.0 / (d + vocab)), rng)

    def forward_backward(self, x: Vec, label: int):
        """Return (per-layer ||dL/dW2||_F, hidden-state stats)."""
        caches = []
        stats = []
        for p in self.layers:
            if not self.pre_ln:
                a = vecmat(x, p["WV"])                   # x^{post,1}
                x2 = add(x, a)                           # x^{post,2}
                x3, s3 = layer_norm(x2)                  # x^{post,3}
                h = vecmat(x3, p["W1"])
                r = relu(h)
                f = vecmat(r, p["W2"])                   # x^{post,4}
                x5 = add(x3, f)                          # x^{post,5}
                out, s5 = layer_norm(x5)                 # x_{l+1}
                caches.append((x, x3, s3, h, r, x5, out, s5))
                stats.append(sqnorm(x5))
            else:
                x1, s1 = layer_norm(x)                   # x^{pre,1}
                a = vecmat(x1, p["WV"])                  # x^{pre,2}
                x3 = add(x, a)                           # x^{pre,3}
                x4, s4 = layer_norm(x3)                  # x^{pre,4}
                h = vecmat(x4, p["W1"])
                r = relu(h)
                f = vecmat(r, p["W2"])                   # x^{pre,5}
                out = add(x3, f)                         # x_{l+1}
                caches.append((x, x1, s1, x3, x4, s4, h, r))
                stats.append(sqnorm(out))
            x = out
        if self.pre_ln:
            final, sf = layer_norm(x)                    # final LayerNorm
        else:
            final, sf = x, None
        logits = vecmat(final, self.emb)
        m = max(logits)
        exps = [math.exp(z - m) for z in logits]
        tot = sum(exps)
        g_logits = [e / tot for e in exps]
        g_logits[label] -= 1.0                           # d(-log softmax_y)/d logits
        g = matvec_t(self.emb, g_logits)
        if self.pre_ln:
            g = layer_norm_backward(g, final, sf)

        grad_w2 = [0.0] * len(self.layers)
        for li in range(len(self.layers) - 1, -1, -1):
            p = self.layers[li]
            if not self.pre_ln:
                x_in, x3, s3, h, r, x5, out, s5 = caches[li]
                g5 = layer_norm_backward(g, out, s5)
                # dW2 = r^T g5 -> ||dW2||_F = ||r|| * ||g5||
                grad_w2[li] = math.sqrt(sqnorm(r) * sqnorm(g5))
                gr = matvec_t(p["W2"], g5)
                gh = [gi if hi > 0 else 0.0 for gi, hi in zip(gr, h)]
                g3 = add(g5, matvec_t(p["W1"], gh))
                g2 = layer_norm_backward(g3, x3, s3)
                g = add(g2, matvec_t(p["WV"], g2))
            else:
                x_in, x1, s1, x3, x4, s4, h, r = caches[li]
                grad_w2[li] = math.sqrt(sqnorm(r) * sqnorm(g))
                gr = matvec_t(p["W2"], g)
                gh = [gi if hi > 0 else 0.0 for gi, hi in zip(gr, h)]
                g3 = add(g, layer_norm_backward(matvec_t(p["W1"], gh), x4, s4))
                g = add(g3, layer_norm_backward(matvec_t(p["WV"], g3), x1, s1))
        return grad_w2, stats


def average_run(n_layers: int, pre_ln: bool, d: int = 48, vocab: int = 64,
                samples: int = 24, seeds: int = 3):
    grads = [0.0] * n_layers
    norms = [0.0] * n_layers
    count = 0
    for seed in range(seeds):
        model = Model(n_layers, d, vocab, pre_ln, seed)
        rng = random.Random(1000 + seed)
        for _ in range(samples):
            x = [rng.gauss(0.0, 1.0) for _ in range(d)]  # Gaussian input, E||x||^2 = d
            gw, st = model.forward_backward(x, rng.randrange(vocab))
            grads = [a + b for a, b in zip(grads, gw)]
            norms = [a + b for a, b in zip(norms, st)]
            count += 1
    return [g / count for g in grads], [n / count for n in norms]


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------

def check_lemma2(d: int = 48) -> None:
    print("== 1. Lemma 2: hidden-state scale at initialization ==")
    _, post = average_run(6, pre_ln=False, d=d)
    _, pre = average_run(6, pre_ln=True, d=d)
    print(f"Post-LN E||x^(post,5)||^2 / d per layer: " + " ".join(f"{v/d:.2f}" for v in post)
          + "   (theory: 1.50)")
    print("Pre-LN  E||x_(l+1)||^2 / d per layer:    " + " ".join(f"{v/d:.2f}" for v in pre))
    print("        theory band (1 + l/2) .. (1 + 3l/2): "
          + " ".join(f"[{1 + l/2:.1f},{1 + 3*l/2:.1f}]" for l in range(1, 7)))
    print("        (here each Pre-LN layer adds ~1.5d: attention ~d + ReLU-FFN ~d/2, so values sit on")
    print("         the upper edge; small excesses are sampling noise)")
    print("-> Post-LN stays flat, Pre-LN grows linearly with depth\n")


def check_lemma3(d: int = 48) -> None:
    print("== 2. Lemma 3: ||J_LN(x)||_2 = sqrt(d) / ||x - mean|| ==")
    rng = random.Random(7)
    for scale in (1.0, 2.0, 4.0):
        x = [rng.gauss(0.0, scale) for _ in range(d)]
        y, sigma = layer_norm(x)
        # spectral norm by power iteration on J (J is symmetric)
        v = [rng.gauss(0.0, 1.0) for _ in range(d)]
        for _ in range(30):
            w = layer_norm_backward(v, y, sigma)
            nrm = math.sqrt(sqnorm(w))
            v = [a / nrm for a in w]
        est = math.sqrt(sqnorm(layer_norm_backward(v, y, sigma)))
        mu = sum(x) / d
        pred = math.sqrt(d) / math.sqrt(sum((a - mu) ** 2 for a in x))
        print(f"  input std {scale}: power-iteration {est:.4f}, sqrt(d)/||x-mu|| {pred:.4f}")
    print("-> a bigger input to LayerNorm means a smaller gradient through it\n")


def check_theorem1() -> None:
    print("== 3. Theorem 1 / Fig. 3(c,d): ||dL/dW^{2,L}||_F of the LAST layer vs depth ==")
    print(f"{'layers':>6} {'Post-LN':>9} {'Pre-LN':>9} {'Pre*sqrt(L)':>12}")
    for n in (2, 4, 6, 8, 12):
        gpost, _ = average_run(n, pre_ln=False)
        gpre, _ = average_run(n, pre_ln=True)
        print(f"{n:>6} {gpost[-1]:>9.3f} {gpre[-1]:>9.3f} {gpre[-1] * math.sqrt(n):>12.3f}")
    print("-> Post-LN is independent of L; Pre-LN shrinks ~ 1/sqrt(L)\n")

    print("== 4. Fig. 3(a,b) check: ||dL/dW^{2,l}||_F across layers of one 6-layer stack ==")
    gpost, _ = average_run(6, pre_ln=False)
    gpre, _ = average_run(6, pre_ln=True)
    print("layer   " + " ".join(f"{l:>6}" for l in range(1, 7)))
    print("Post-LN " + " ".join(f"{v:>6.3f}" for v in gpost))
    print("Pre-LN  " + " ".join(f"{v:>6.3f}" for v in gpre))
    print("Post-LN ratio of adjacent layers ~ sqrt(2/3) = "
          f"{math.sqrt(2/3):.3f} (Appendix F): "
          + " ".join(f"{gpost[i]/gpost[i+1]:.2f}" for i in range(5)))
    print("-> NOT reproduced here. Appendix F only bounds the Post-LN gradient by a factor")
    print("   O((2/3)^((L-l)/2)); in this toy the residual/FFN Jacobians cancel that factor, and")
    print("   Pre-LN gradients are larger in lower layers. The paper's Fig. 3(a,b) measures the")
    print("   norm of the EXPECTED gradient on a real 6-6 translation model, which this toy")
    print("   (one position, random labels, per-sample norms) does not emulate.\n")


def warmup_inverse_sqrt(step: int, lr_max: float, warmup: int) -> float:
    """Eq. (1) followed by inverse-square-root decay (Vaswani et al.)."""
    if warmup <= 1:
        return lr_max / math.sqrt(max(step, 1))
    if step <= warmup:
        return lr_max * step / warmup
    return lr_max * math.sqrt(warmup / step)


def show_schedules() -> None:
    print("== 5. learning-rate schedules used in the experiments ==")
    print(f"{'step':>6} {'Post-LN warmup 4000':>20} {'Pre-LN no warmup':>18}")
    for step in (1, 500, 2000, 4000, 8000, 16000):
        post = warmup_inverse_sqrt(step, 5e-4, 4000)
        pre = 5e-4  # IWSLT: constant 5e-4, decayed x0.1 at epoch 8 (step counts not given)
        print(f"{step:>6} {post:>20.2e} {pre:>18.2e}")
    print("Post-LN spends its first 4000 steps below lr_max; Pre-LN starts at lr_max.")


if __name__ == "__main__":
    check_lemma2()
    check_lemma3()
    check_theorem1()
    show_schedules()
