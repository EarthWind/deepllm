"""Small numeric helpers shared by the figures (same math as code/adam_minimal.py)."""
import math
import random


def uncorrected_ratio(T, b1=0.9, b2=0.999, eps=1e-8, alpha=1e-3):
    """step/alpha for constant gradient g=1, Adam without bias correction."""
    m = v = 0.0
    out = []
    for t in range(1, T + 1):
        m = b1 * m + (1 - b1)
        v = b2 * v + (1 - b2)
        out.append(m / (math.sqrt(v) + eps))
    return out


def snr_steps(mu, n=2000, seed=3, b1=0.9, b2=0.999):
    r = random.Random(seed)
    m = v = 0.0
    tot = 0.0
    trace = []
    for t in range(1, n + 1):
        g = r.gauss(mu, 1.0)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        d = (m / (1 - b1 ** t)) / math.sqrt(v / (1 - b2 ** t))
        tot += abs(d)
        trace.append(abs(d))
    return tot / n, trace


def polyline(pts, stroke, sw=2.2, dash=None):
    d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    a = f'd="{d}" fill="none" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round"'
    if dash:
        a += f' stroke-dasharray="{dash}"'
    return f"<path {a}/>"
