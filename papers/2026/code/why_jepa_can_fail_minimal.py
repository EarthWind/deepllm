"""Numerical companion to Chen (arXiv:2612.26987v1). Python 3.9+, no packages.

Evaluate the finite constants, then compare two white tables of equal loss.
The small eight-state construction is pedagogical, not a Lean proof or training.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from math import cos, erf, exp, fsum, isclose, isfinite, sqrt

M, K, N = 10_000, 100, 128
ALPHA, BETA = Fraction(199, 200), Fraction(98, 99)
LAM = .05
C = (1 - LAM) / 2


def accuracy(q):
    """Theorem 2. q counts additional correctly decoded current states."""
    if not isinstance(q, int) or not 0 <= q <= M*(K-1):
        raise ValueError("q must be an integer from 0 to 990000")
    return Fraction(1, K) + BETA * q / (M*K)


def nodes():
    for j in range(-8, 9):
        t = j * 5 / 8
        target = exp(-t*t/2)
        yield t, target, target * (5/8 if abs(j) < 8 else 5/16)


def margins():
    w = fsum(weight*t*t for t, _, weight in nodes())
    align = C * float(ALPHA - BETA + (1-ALPHA)/M)
    cost = LAM * (N-1) * w / M
    return w, align, cost, align - cost


def balanced_soft(radius):
    """Eq. 3-4 for a background equally likely to give +radius and -radius."""
    total = []
    for t, p, weight in nodes():
        phi = cos(t * radius)
        total.append(weight * (N * (phi-p)**2 + 1-phi**2))
    return C * float(1-ALPHA) * radius**2 + LAM * fsum(total)


def binary(t, sigma=.04, gain=1.):
    """Section 4.2 with known background for noise, Eq. 13 with no side info."""
    if not (0 <= t <= .4 and sigma >= 0 and gain >= 0 and
            isfinite(sigma) and isfinite(gain)):
        raise ValueError("expected 0 <= t <= .4 and finite nonnegative sigma, gain")
    exact = .8 if t > 0 else .5
    noisy = .5 + .3*erf(t/(sqrt(2)*sigma)) if sigma else exact
    return .45*t*t, exact, noisy, .64+max(.6-gain*t, 0)**2


def audit_table(table):
    """Fit p(Z) and the next-class Bayes rule by summing the 8x8 transition.

    The two background signs refresh as a single four-valued variable.
    Use explicit cell IDs for ties, so tiny offsets need no floating comparison.
    """
    groups = defaultdict(list)
    for state, (key, z) in table.items():
        groups[key].append((state, z))
    loss, success = 0., 0.
    for group in groups.values():
        assert all(z == group[0][1] for _, z in group)
        future = []
        labels = Counter()
        for (a, b, d), _ in group:
            for (u, v, y), (_, zp) in table.items():
                prob = (.9*((a,b) == (u,v)) + .1/4) * (.6*(d == y) + .4/2)
                future.append((prob, zp))
                labels[y] += prob
        pred = fsum(prob * zp for prob, zp in future) / len(group)
        loss += fsum(prob * (zp-pred)**2 for prob, zp in future)
        success += max(labels.values())
    return loss / len(table), success / len(table)


def paired(t):
    """Z1 = sqrt(1-t²) A1 + t D, Z2 = sqrt(1-s²) A1 + s A2 D."""
    binary(t)
    s = sqrt((.9**2-.6**2)/(.9**2*(1-.6**2))) * t
    left, right = {}, {}
    for a, b, d in product((-1, 1), repeat=3):
        left[a,b,d] = ((a, d if t else 0), sqrt(1-t*t)*a + t*d)
        right[a,b,d] = ((a, b*d if s else 0), sqrt(1-s*s)*a + s*b*d)
    return audit_table(left), audit_table(right)


def self_test():
    assert accuracy(0) == Fraction(1, 100)
    assert accuracy(M*(K-1)) == BETA + (1-BETA)/K == Fraction(99, 100)
    assert len(list(nodes())) == 17
    assert margins()[3] > 1/4000
    assert balanced_soft(.1) < balanced_soft(0)
    assert isclose(binary(.1)[3], .89) and isclose(binary(.1, gain=6)[3], .64)
    for t in (0., .001, .04, .1, .4):
        a = sqrt(1-t*t)
        for background, task in product((-1, 1), repeat=2):
            z = a*background + t*task
            assert isclose(abs(a-abs(z+a/2))-a/2, t*task, abs_tol=1e-14)
        (x, good), (y, blind) = paired(t)
        e, exact, noisy, _ = binary(t)
        assert isclose(x, y, abs_tol=1e-13) and isclose(x, .19+e, abs_tol=1e-13)
        assert isclose(good, exact) and isclose(blind, .5) and .5 <= noisy <= exact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--t", type=float, default=.1)
    parser.add_argument("--sigma", type=float, default=.04)
    parser.add_argument("--gain", type=float, default=1.)
    parser.add_argument("--q", type=int, default=495_000)
    args = parser.parse_args()
    self_test()
    try:
        e, exact, noisy, risk = binary(args.t, args.sigma, args.gain)
        acc = accuracy(args.q)
    except ValueError as err:
        parser.error(str(err))
    w, align, cost, margin = margins()
    print(f"100 classes: grid size={M*(K-1)+1:,}, q={args.q}, accuracy={float(acc):.6%}")
    print(f"white minimum={float(1-ALPHA**2):.6f}, gap coefficient={float(ALPHA**2-BETA**2):.9f}")
    print(f"W={w:.9f}, alignment >= {align:.9f}h, regularizer cost <= {cost:.9f}h")
    print(f"margin={margin:.9f}, F(0)={balanced_soft(0):.6f}, F(±.1)={balanced_soft(.1):.6f}")
    print(f"binary: excess={e:.9g}, exact={exact:.2%}, noisy (A given)={noisy:.4%}, risk={risk:.6f}")
    for name, (loss, score) in zip(('task', 'interaction'), paired(args.t)):
        print(f"8 states, {name}: S={loss:.9f}, next-sign accuracy={score:.2%}")


if __name__ == "__main__":
    main()
