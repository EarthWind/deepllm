"""Adam: A Method for Stochastic Optimization, with no dependencies.

Companion code for Kingma & Ba, "Adam: A Method for Stochastic Optimization"
(arXiv:1412.6980, ICLR 2015).  Numbers in the companion notes come from here.

It does not reproduce the MNIST / IMDB / CIFAR-10 / VAE experiments.  It
isolates the claims that define the paper and checks them:

1. Algorithm 1 line by line, and the "more efficient" ordering of Sec. 2
   (alpha_t folded into the step size), which matches it up to where eps sits;
2. bias correction (Sec. 3): E[v_t] = (1 - beta2^t) E[g^2] for a stationary
   gradient, and how large the first steps get without the correction;
3. the step-size bounds of Sec. 2.1: |Delta| <= alpha in common cases and
   alpha (1 - beta1) / sqrt(1 - beta2) in the most severe sparse case;
   invariance to rescaling the gradient; smaller steps when the SNR is low;
4. Sec. 5: with beta1 = 0, beta2 -> 1 and alpha_t = alpha / sqrt(t), Adam
   becomes AdaGrad -- and only because of the bias correction;
5. AdaMax (Sec. 7.1): the L^p moving average tends to max(beta2 u, |g|)
   as p -> infinity, and its steps obey |Delta| <= alpha;
6. temporal averaging (Sec. 7.2) with its own bias correction;
7. a small race on (a) an ill-conditioned quadratic and (b) sparse-feature
   logistic regression: SGD, momentum, AdaGrad, RMSProp, Adam;
8. after the paper: the online counterexample of Reddi, Kale & Kumar (2018)
   on which Adam converges to the worst point, and AMSGrad which fixes it;
   decoupled weight decay (AdamW); and the memory cost of Adam's two states.

Run:
    python3 adam_minimal.py
"""

from __future__ import annotations

import math
import random

Vector = list[float]


def check(cond: bool, msg: str) -> None:
    print(("  [ok] " if cond else "  [FAIL] ") + msg)
    if not cond:
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# Algorithm 1 and its relatives (all element-wise, on plain lists)
# ---------------------------------------------------------------------------


class Adam:
    """Algorithm 1 exactly as printed (defaults: 0.001, 0.9, 0.999, 1e-8)."""

    def __init__(self, n, alpha=1e-3, beta1=0.9, beta2=0.999, eps=1e-8,
                 bias_correction=True, alpha_decay=False, amsgrad=False,
                 weight_decay=0.0, decoupled=False):
        self.a, self.b1, self.b2, self.eps = alpha, beta1, beta2, eps
        self.bc, self.decay, self.ams = bias_correction, alpha_decay, amsgrad
        self.wd, self.decoupled = weight_decay, decoupled
        self.m = [0.0] * n                      # 1st moment vector
        self.v = [0.0] * n                      # 2nd raw moment vector
        self.vmax = [0.0] * n                   # AMSGrad only
        self.t = 0

    def step(self, theta: Vector, g: Vector) -> Vector:
        self.t += 1
        t, b1, b2 = self.t, self.b1, self.b2
        alpha = self.a / math.sqrt(t) if self.decay else self.a
        if self.wd and not self.decoupled:     # L2 in the loss: goes through m and v
            g = [gi + self.wd * th for gi, th in zip(g, theta)]
        out = []
        for i in range(len(theta)):
            self.m[i] = b1 * self.m[i] + (1 - b1) * g[i]
            self.v[i] = b2 * self.v[i] + (1 - b2) * g[i] * g[i]
            v = self.v[i]
            if self.ams:
                self.vmax[i] = max(self.vmax[i], v)
                v = self.vmax[i]
            m_hat = self.m[i] / (1 - b1 ** t) if self.bc else self.m[i]
            v_hat = v / (1 - b2 ** t) if self.bc else v
            th = theta[i] - alpha * m_hat / (math.sqrt(v_hat) + self.eps)
            if self.wd and self.decoupled:     # AdamW: shrink the weight directly
                th -= alpha * self.wd * theta[i]
            out.append(th)
        return out


class AdamFast:
    """The reordered loop of Sec. 2: alpha_t = alpha sqrt(1-b2^t)/(1-b1^t)."""

    def __init__(self, n, alpha=1e-3, beta1=0.9, beta2=0.999, eps_hat=1e-8):
        self.a, self.b1, self.b2, self.eps = alpha, beta1, beta2, eps_hat
        self.m, self.v, self.t = [0.0] * n, [0.0] * n, 0

    def step(self, theta, g):
        self.t += 1
        at = self.a * math.sqrt(1 - self.b2 ** self.t) / (1 - self.b1 ** self.t)
        out = []
        for i in range(len(theta)):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g[i]
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g[i] * g[i]
            out.append(theta[i] - at * self.m[i] / (math.sqrt(self.v[i]) + self.eps))
        return out


class AdaMax:
    """Algorithm 2 (defaults: 0.002, 0.9, 0.999)."""

    def __init__(self, n, alpha=2e-3, beta1=0.9, beta2=0.999):
        self.a, self.b1, self.b2 = alpha, beta1, beta2
        self.m, self.u, self.t = [0.0] * n, [0.0] * n, 0

    def step(self, theta, g):
        self.t += 1
        out = []
        for i in range(len(theta)):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g[i]
            self.u[i] = max(self.b2 * self.u[i], abs(g[i]))
            if self.u[i] == 0.0:
                out.append(theta[i])
                continue
            out.append(theta[i] - (self.a / (1 - self.b1 ** self.t)) * self.m[i] / self.u[i])
        return out


class SGD:
    def __init__(self, n, alpha=0.1, momentum=0.0, nesterov=False):
        self.a, self.mu, self.nest = alpha, momentum, nesterov
        self.buf = [0.0] * n

    def step(self, theta, g):
        out = []
        for i in range(len(theta)):
            self.buf[i] = self.mu * self.buf[i] + g[i]
            d = g[i] + self.mu * self.buf[i] if self.nest else self.buf[i]
            out.append(theta[i] - self.a * d)
        return out


class AdaGrad:
    def __init__(self, n, alpha=0.1, eps=1e-8):
        self.a, self.eps, self.s = alpha, eps, [0.0] * n

    def step(self, theta, g):
        out = []
        for i in range(len(theta)):
            self.s[i] += g[i] * g[i]
            out.append(theta[i] - self.a * g[i] / (math.sqrt(self.s[i]) + self.eps))
        return out


class RMSProp:
    def __init__(self, n, alpha=1e-3, rho=0.9, eps=1e-8):
        self.a, self.rho, self.eps, self.s = alpha, rho, eps, [0.0] * n

    def step(self, theta, g):
        out = []
        for i in range(len(theta)):
            self.s[i] = self.rho * self.s[i] + (1 - self.rho) * g[i] * g[i]
            out.append(theta[i] - self.a * g[i] / (math.sqrt(self.s[i]) + self.eps))
        return out


# ---------------------------------------------------------------------------
# 1. Algorithm 1 and the efficient ordering
# ---------------------------------------------------------------------------


def section1():
    print("\n1. Algorithm 1 vs. the reordered loop of Sec. 2")
    rng = random.Random(0)
    n = 5
    th1 = [rng.uniform(-1, 1) for _ in range(n)]
    th2 = th1[:]
    a, b = Adam(n, eps=0.0), AdamFast(n, eps_hat=0.0)
    for _ in range(200):
        g = [rng.gauss(0.3 * x, 1.0) for x in th1]
        th1 = a.step(th1, g)
        th2 = b.step(th2, g)
    diff = max(abs(x - y) for x, y in zip(th1, th2))
    check(diff < 1e-12, f"with eps = 0 both orderings give the same theta after 200 steps (max diff {diff:.1e})")
    # with eps > 0 the two are not identical: eps vs eps_hat = eps * sqrt(1-b2^t)
    t = 1
    print(f"  at t = 1 the reordered loop's eps_hat plays the role of eps * sqrt(1 - b2^t) = eps * {math.sqrt(1 - 0.999 ** t):.4f}"
          " -> 'eps' and 'eps_hat' are different hyper-parameters")
    print("  memory: two extra vectors (m, v) of the same size as theta; work: O(n) per step")


# ---------------------------------------------------------------------------
# 2. Bias correction
# ---------------------------------------------------------------------------


def section2():
    print("\n2. Initialization bias correction (Sec. 3)")
    b2 = 0.999
    rng = random.Random(1)
    # stationary gradient: g ~ N(0.5, 1)  =>  E[g^2] = 1.25
    trials, T = 4000, 10
    mean_v = [0.0] * (T + 1)
    for _ in range(trials):
        v = 0.0
        for t in range(1, T + 1):
            g = rng.gauss(0.5, 1.0)
            v = b2 * v + (1 - b2) * g * g
            mean_v[t] += v / trials
    for t in (1, 5, 10):
        pred = 1.25 * (1 - b2 ** t)
        check(abs(mean_v[t] / pred - 1) < 0.05,
              f"t={t:2d}: E[v_t] = {mean_v[t]:.5f} ~ (1-b2^t) E[g^2] = {pred:.5f}; "
              f"after dividing by (1-b2^t): {mean_v[t] / (1 - b2 ** t):.3f} ~ 1.25")

    # first step with and without correction, gradient = constant 1
    print("  size of the first update for a constant gradient g = 1 (alpha = 1e-3):")
    for b1, b2 in ((0.9, 0.999), (0.9, 0.9999), (0.0, 0.9999)):
        with_c = Adam(1, beta1=b1, beta2=b2).step([0.0], [1.0])[0]
        no_c = Adam(1, beta1=b1, beta2=b2, bias_correction=False).step([0.0], [1.0])[0]
        print(f"    beta1={b1:<3} beta2={b2:<6}: corrected {abs(with_c):.4f}   uncorrected "
              f"{abs(no_c):.4f}  ({abs(no_c) / abs(with_c):.1f} x alpha) = (1-b1)/sqrt(1-b2)")
    check(abs(abs(Adam(1, beta1=0.0, beta2=0.9999, bias_correction=False).step([0.0], [1.0])[0]) - 0.1) < 1e-6,
          "beta1 = 0, beta2 = 0.9999 without correction: first step is 100 x alpha (RMSProp-like blow-up)")

    # Uncorrected steps over the first 2000 steps (beta1=0.9, beta2=0.999), gradient = 1
    o = Adam(1, bias_correction=False)
    th, steps = [0.0], []
    for _ in range(2000):
        new = o.step(th, [1.0])
        steps.append(abs(new[0] - th[0]) / 1e-3)
        th = new
    peak = max(steps)
    print(f"  uncorrected, constant g: step/alpha starts at {steps[0]:.2f}, peaks at {peak:.2f} "
          f"(t={steps.index(peak) + 1}), still {steps[999]:.2f} at t=1000; corrected stays exactly 1.00")


# ---------------------------------------------------------------------------
# 3. Step-size bounds, scale invariance, SNR
# ---------------------------------------------------------------------------


def section3():
    print("\n3. The update rule (Sec. 2.1)")
    alpha = 1e-3
    rng = random.Random(2)
    # (a) common case: noisy gradients => |Delta| <= alpha
    o, th, worst = Adam(1, eps=0.0), [0.0], 0.0
    for _ in range(5000):
        new = o.step(th, [rng.gauss(0.2, 1.0)])
        worst = max(worst, abs(new[0] - th[0]))
        th = new
    hard = (1 - 0.9) / math.sqrt(1 - 0.999)
    check(worst <= hard * alpha and worst < 1.1 * alpha,
          f"dense noisy gradients: max |Delta| = {worst / alpha:.3f} alpha -- 'approximately' <= alpha "
          f"(the strict bound for the defaults is {hard:.2f} alpha, since 1-b1 > sqrt(1-b2))")

    # (b) most severe sparsity: zeros for 999 steps, then one gradient
    for b1, b2 in ((0.9, 0.999), (0.9, 0.99)):
        o, th = Adam(1, beta1=b1, beta2=b2, eps=0.0), [0.0]
        for _ in range(999):
            o.t += 1                                # gradient exactly zero => m, v stay 0
        new = o.step(th, [1.0])
        bound = (1 - b1) / math.sqrt(1 - b2)
        print(f"    beta1={b1}, beta2={b2}: one gradient after 999 zeros -> |Delta| = "
              f"{abs(new[0]) / alpha:.3f} alpha; bound (1-b1)/sqrt(1-b2) = {bound:.3f}")
    check(abs(abs(new[0]) / alpha - (1 - 0.9) / math.sqrt(1 - 0.99)) < 1e-3,
          "the sparse case reaches the bound alpha (1-b1)/sqrt(1-b2) (here 1.000 because 1-b1 = sqrt(1-b2))")

    # (c) scale invariance
    gs = [rng.gauss(0.1, 1.0) for _ in range(300)]
    runs = []
    for c in (1.0, 1e-3, 1e3):
        o, th = Adam(1, eps=0.0), [0.0]
        for g in gs:
            th = o.step(th, [c * g])
        runs.append(th[0])
    check(max(runs) - min(runs) < 1e-12, f"rescaling all gradients by c in {{1e-3, 1, 1e3}} leaves theta unchanged ({runs[0]:.6f})")
    o, th = Adam(1, eps=1e-8), [0.0]
    for g in gs:
        th = o.step(th, [1e-9 * g])
    print(f"    ...until gradients approach eps: with c = 1e-9 theta = {th[0]:.6f} (eps dominates)")

    # (d) SNR: same noise, shrinking mean -> smaller steps (automatic annealing)
    for mu in (1.0, 0.3, 0.1, 0.0):
        o, th, tot = Adam(1, eps=0.0), [0.0], 0.0
        r = random.Random(3)
        for _ in range(2000):
            new = o.step(th, [r.gauss(mu, 1.0)])
            tot += abs(new[0] - th[0])
            th = new
        print(f"    gradient mean {mu:.1f}, std 1.0 -> average |Delta| = {tot / 2000 / alpha:.3f} alpha")


# ---------------------------------------------------------------------------
# 4. Adam -> AdaGrad
# ---------------------------------------------------------------------------


def section4():
    print("\n4. Adam with beta1 = 0, beta2 -> 1, alpha_t = alpha/sqrt(t) is AdaGrad (Sec. 5)")
    rng = random.Random(4)
    gs = [[rng.gauss(0, 1) if rng.random() < 0.3 else 0.0 for _ in range(4)] for _ in range(50)]
    gs[0] = [1.0, -0.5, 0.2, 0.7]                    # no all-zero coordinate at t=1
    a = Adam(4, alpha=0.1, beta1=0.0, beta2=1 - 1e-9, eps=0.0, alpha_decay=True)
    b = AdaGrad(4, alpha=0.1, eps=0.0)
    ta, tb = [0.0] * 4, [0.0] * 4
    for g in gs:
        ta, tb = a.step(ta, g), b.step(tb, g)
    d = max(abs(x - y) for x, y in zip(ta, tb))
    check(d < 1e-6, f"after 50 sparse steps the two parameter vectors agree (max diff {d:.1e})")
    c = Adam(4, alpha=0.1, beta1=0.0, beta2=1 - 1e-9, eps=0.0, alpha_decay=True, bias_correction=False)
    tc = c.step([0.0] * 4, gs[0])
    print(f"  without bias correction the same setting moves the first step by {abs(tc[0]):.0f} (AdaGrad: 0.1)"
          " -> 'infinitely large parameter updates'")


# ---------------------------------------------------------------------------
# 5. AdaMax
# ---------------------------------------------------------------------------


def section5():
    print("\n5. AdaMax (Sec. 7.1)")
    b2 = 0.999
    rng = random.Random(5)
    gs = [rng.gauss(0, 1) for _ in range(30)]
    u = 0.0
    for g in gs:
        u = max(b2 * u, abs(g))
    t = len(gs)
    for p in (2, 8, 32, 128, 512):
        # v_t with decay b2^p, then v_t^(1/p); computed in log space for large p
        logs = [p * (t - i - 1) * math.log(b2) + p * math.log(abs(g)) for i, g in enumerate(gs)]
        mx = max(logs)
        log_sum = mx + math.log(sum(math.exp(x - mx) for x in logs))
        log_v = math.log(1 - b2 ** p) + log_sum
        print(f"    p = {p:3d}: v_t^(1/p) = {math.exp(log_v / p):.5f}")
    print(f"    recursion max(b2 u, |g|)     = {u:.5f}")
    check(abs(math.exp(log_v / 512) / u - 1) < 0.02, "the L^p average approaches the AdaMax recursion as p grows")
    o, th, worst = AdaMax(1), [0.0], 0.0
    for g in [0.0] * 50 + gs + [0.0] * 50 + [5.0]:
        new = o.step(th, [g])
        worst = max(worst, abs(new[0] - th[0]))
        th = new
    check(worst <= 2e-3 * (1 + 1e-9), f"AdaMax steps never exceed alpha (max {worst / 2e-3:.3f} alpha), even right after zeros")


# ---------------------------------------------------------------------------
# 6. Temporal averaging
# ---------------------------------------------------------------------------


def section6():
    print("\n6. Temporal averaging with bias correction (Sec. 7.2)")
    rng = random.Random(6)
    b2 = 0.999
    avg, last = 0.0, None
    for t in range(1, 301):
        theta = 2.0 + rng.gauss(0, 0.5)           # noisy iterates around 2.0
        avg = b2 * avg + (1 - b2) * theta
        last = theta
    corr = avg / (1 - b2 ** 300)
    print(f"  last iterate {last:.3f}; raw EMA {avg:.3f} (biased to 0); corrected EMA {corr:.3f}; truth 2.000")
    check(abs(corr - 2.0) < 0.1 and avg < 1.0, "the raw EMA is pulled toward 0, the corrected one is not")


# ---------------------------------------------------------------------------
# 7. A small race
# ---------------------------------------------------------------------------


def quad_race():
    # f(x) = 0.5 * sum h_i x_i^2 with h = (100, 1): condition number 100
    h = [100.0, 1.0]
    rng = random.Random(7)
    res = {}
    configs = {
        "SGD (lr 0.01)": lambda: SGD(2, 0.0099),
        "Momentum 0.9": lambda: SGD(2, 0.0099, 0.9),
        "AdaGrad": lambda: AdaGrad(2, 0.5),
        "RMSProp": lambda: RMSProp(2, 0.01),
        "Adam": lambda: Adam(2, 0.05),
    }
    for name, make in configs.items():
        o, x = make(), [1.0, 1.0]
        for _ in range(300):
            g = [hi * xi + 0.01 * rng.gauss(0, 1) for hi, xi in zip(h, x)]
            x = o.step(x, g)
        res[name] = 0.5 * sum(hi * xi * xi for hi, xi in zip(h, x))
    return res


def make_sparse_data(n=600, d=300, seed=8):
    """Bag-of-words-like data: rare but informative features."""
    rng = random.Random(seed)
    w_true = [rng.gauss(0, 1) * (3.0 if j % 10 == 0 else 0.5) for j in range(d)]
    freq = [0.3 / (1 + j / 10) for j in range(d)]            # Zipf-like: high j = rare
    X, Y = [], []
    for _ in range(n):
        idx = [j for j in range(d) if rng.random() < freq[j]]
        z = sum(w_true[j] for j in idx)
        X.append(idx)
        Y.append(1 if rng.random() < 1 / (1 + math.exp(-z)) else 0)
    return X, Y, d


def logreg_race():
    X, Y, d = make_sparse_data()
    configs = {
        "SGD (lr 0.5)": lambda: SGD(d, 0.5),
        "Nesterov 0.9": lambda: SGD(d, 0.05, 0.9, nesterov=True),
        "AdaGrad": lambda: AdaGrad(d, 0.3),
        "RMSProp": lambda: RMSProp(d, 0.01),
        "Adam": lambda: Adam(d, 0.03),
    }
    res = {}
    for name, make in configs.items():
        rng = random.Random(9)
        o, w = make(), [0.0] * d
        order = list(range(len(X)))
        for epoch in range(5):
            rng.shuffle(order)
            for k in range(0, len(order), 32):       # minibatches of 32
                g = [0.0] * d
                for i in order[k:k + 32]:
                    z = sum(w[j] for j in X[i])
                    p = 1 / (1 + math.exp(-z))
                    for j in X[i]:
                        g[j] += (p - Y[i]) / 32
                w = o.step(w, g)
        loss = 0.0
        for idx, y in zip(X, Y):
            z = sum(w[j] for j in idx)
            loss += math.log(1 + math.exp(-z)) if y else math.log(1 + math.exp(z))
        res[name] = loss / len(X)
    return res


def section7():
    print("\n7. A small race (toy problems, not the paper's experiments)")
    print("  (a) ill-conditioned quadratic, curvatures 100 and 1, 300 noisy steps -> final loss")
    for k, v in quad_race().items():
        print(f"      {k:14s} {v:.2e}")
    print("  (b) sparse bag-of-words logistic regression, 5 epochs, batch 32 -> training NLL")
    res = logreg_race()
    for k, v in res.items():
        print(f"      {k:14s} {v:.4f}")
    check(res["Adam"] < res["SGD (lr 0.5)"] and res["AdaGrad"] < res["SGD (lr 0.5)"],
          "per-coordinate methods (AdaGrad, Adam) beat plain SGD on sparse features")
    print("  learning rates were picked by hand from a short grid; the race shows the mechanism, not a benchmark")


# ---------------------------------------------------------------------------
# 8. After the paper
# ---------------------------------------------------------------------------


def section8():
    print("\n8. After the paper")
    # Reddi, Kale & Kumar (2018), "On the Convergence of Adam and Beyond", Sec. 3:
    # f_t(x) = C x if t mod 3 == 1 else -x, on [-1, 1], C = 3.  Optimum: x = -1.
    C = 3.0
    b2 = 1 / (1 + C * C)

    def run(amsgrad):
        o = Adam(1, alpha=0.1, beta1=0.0, beta2=b2, eps=0.0, alpha_decay=True,
                 bias_correction=False, amsgrad=amsgrad)
        x, regret = [0.0], 0.0
        for t in range(1, 30001):
            g = C if t % 3 == 1 else -1.0
            regret += g * x[0] - g * (-1.0)
            x = [min(1.0, max(-1.0, o.step(x, [g])[0]))]
        return x[0], regret / 30000

    xa, ra = run(False)
    xm, rm = run(True)
    print(f"  Reddi et al. counterexample (C = 3, beta1 = 0, beta2 = 1/(1+C^2) = {b2:.2f}):")
    print(f"    Adam    ends at x = {xa:+.3f}, average regret {ra:.3f}")
    print(f"    AMSGrad ends at x = {xm:+.3f}, average regret {rm:.3f}   (optimum x = -1)")
    check(xa > 0.9 and xm < -0.9, "Adam drifts to the worst point +1; AMSGrad (v = running max) reaches -1")

    # L2 inside Adam vs decoupled decay (AdamW): a weight whose loss gradient is large
    for dec in (False, True):
        o, th = Adam(2, alpha=1e-2, weight_decay=0.1, decoupled=dec), [1.0, 1.0]
        rng = random.Random(10)
        for _ in range(2000):
            th = o.step(th, [rng.gauss(0, 10.0), rng.gauss(0, 0.01)])   # noisy big vs tiny grads
        name = "AdamW (decoupled)" if dec else "Adam + L2 in loss"
        print(f"    {name:18s}: weight with large grads -> {th[0]:+.3f}, weight with tiny grads -> {th[1]:+.3f}")
    print(f"    pure decoupled decay would give (1 - alpha*wd)^2000 = {(1 - 1e-2 * 0.1) ** 2000:.3f} for both weights")
    print("    Adam + L2: the decay term is divided by sqrt(v), so the weight with large (noisy) gradients"
          " is hardly decayed and the one with tiny gradients is decayed hard; AdamW applies the same"
          " shrink factor to both (the large-gradient weight also random-walks with the noise)")

    print("  memory of the optimizer state (m and v, fp32, 4 bytes each):")
    for name, n in (("Transformer base 65M", 65e6), ("GPT-3 175B", 175e9), ("Llama 3 405B", 405e9)):
        print(f"    {name:20s}: m + v = {8 * n / 1e9:8.1f} GB; mixed precision total "
              f"(2+2+4+4+4 = 16 B/param, ZeRO's count) = {16 * n / 1e9:8.1f} GB")
    check(8 * 175e9 / 1e9 == 1400.0, "GPT-3: Adam's two moments alone are 1.4 TB in fp32")


def main():
    section1()
    section2()
    section3()
    section4()
    section5()
    section6()
    section7()
    section8()
    print("\nall checks passed")


if __name__ == "__main__":
    main()
