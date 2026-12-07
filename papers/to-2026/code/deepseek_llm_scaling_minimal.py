#!/usr/bin/env python3
"""Executable teaching examples for DeepSeek LLM (arXiv:2401.02954).

This is NOT DeepSeek training code. It reproduces the paper's public formulas
with the Python standard library only:

1. model-scale representations 6*N1, 6*N2 and non-embedding FLOPs/token M
   (Formula 2), checked against Table 3;
2. hyperparameter scaling laws eta_opt(C) and B_opt(C) (Formula 1), applied to
   the 7B / 67B configurations of Table 2;
3. the optimal model / data allocation M_opt(C), D_opt(C) (Formula 4) and the
   allocation exponents of Table 4;
4. the multi-step learning-rate schedule of Section 2.3 (80% / 10% / 10%);
5. an IsoFLOP fit on a SYNTHETIC loss surface, to show how exponents like
   a = 0.5243 are estimated. The synthetic surface is not DeepSeek data.

Run:
    python3 papers/to-2026/code/deepseek_llm_scaling_minimal.py
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, log, sqrt
from typing import Sequence


# ---------------------------------------------------------------------------
# 1. Model-scale representations (Section 3.2, Formula 2, Table 3)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Shape:
    n_layer: int
    d_model: int
    n_vocab: int = 102400
    l_seq: int = 4096


def six_n1(s: Shape) -> float:
    """6 * non-embedding parameters (Kaplan-style): 72 * n_layer * d_model^2."""
    return 72 * s.n_layer * s.d_model**2


def six_n2(s: Shape) -> float:
    """6 * complete parameters (Chinchilla-style): adds the vocabulary matrix."""
    return six_n1(s) + 6 * s.n_vocab * s.d_model


def flops_per_token_m(s: Shape) -> float:
    """Non-embedding FLOPs/token M: adds attention score/value FLOPs, drops vocab."""
    return 72 * s.n_layer * s.d_model**2 + 12 * s.n_layer * s.d_model * s.l_seq


# Table 3 of the paper: (n_layer, d_model) -> (N1, N2, M, 6N1/M, 6N2/M)
TABLE3 = [
    ((8, 512), (25.2e6, 77.6e6, 352e6, 0.43, 1.32)),
    ((12, 768), (84.9e6, 164e6, 963e6, 0.53, 1.02)),
    ((24, 1024), (302e6, 407e6, 3.02e9, 0.60, 0.81)),
    ((24, 2048), (1.21e9, 1.42e9, 9.66e9, 0.75, 0.88)),
    ((32, 4096), (6.44e9, 6.86e9, 45.1e9, 0.85, 0.91)),
    ((40, 5120), (12.6e9, 13.1e9, 85.6e9, 0.88, 0.92)),
    ((80, 8192), (64.4e9, 65.3e9, 419e9, 0.92, 0.94)),
]


def check_table3() -> None:
    print("== 1. 6N1 / 6N2 / M  (Formula 2 vs Table 3) ==")
    print(f"{'layers':>6} {'d_model':>7} {'M':>10} {'6N1/M':>7} {'6N2/M':>7}   paper")
    for (n_layer, d_model), (_, _, m_paper, r1_paper, r2_paper) in TABLE3:
        s = Shape(n_layer, d_model)
        m = flops_per_token_m(s)
        r1, r2 = six_n1(s) / m, six_n2(s) / m
        assert abs(m / m_paper - 1) < 0.01, (n_layer, d_model, m, m_paper)
        assert abs(r1 - r1_paper) < 0.01 and abs(r2 - r2_paper) < 0.01  # paper rounds or truncates
        print(f"{n_layer:>6} {d_model:>7} {m:>10.3g} {r1:>7.2f} {r2:>7.2f}   "
              f"M={m_paper:.3g}, {r1_paper:.2f}, {r2_paper:.2f}")
    print("small models: 6N1 under-counts attention (0.43x), 6N2 over-counts vocab (1.32x)\n")


# ---------------------------------------------------------------------------
# 2. Hyperparameter scaling laws (Section 3.1, Formula 1)
# ---------------------------------------------------------------------------

def eta_opt(compute: float) -> float:
    """Near-optimal peak learning rate."""
    return 0.3118 * compute**-0.1250


def batch_opt(compute: float) -> float:
    """Near-optimal batch size, in tokens."""
    return 0.2920 * compute**0.3271


@dataclass(frozen=True)
class Released:
    name: str
    shape: Shape
    tokens: float
    paper_lr: float
    paper_batch_seqs: int


RELEASED = [
    Released("7B", Shape(30, 4096), 2.0e12, 4.2e-4, 2304),
    Released("67B", Shape(95, 8192), 2.0e12, 3.2e-4, 4608),
]


def check_hyperparameters() -> None:
    print("== 2. eta_opt(C), B_opt(C)  (Formula 1 vs Table 2) ==")
    for r in RELEASED:
        m = flops_per_token_m(r.shape)
        c = m * r.tokens  # C = M * D
        lr = eta_opt(c)
        b_seq = batch_opt(c) / r.shape.l_seq
        print(f"{r.name:>4}: M={m:.3g} FLOPs/token, C=M*D={c:.3g}")
        print(f"      eta_opt={lr:.2e} (paper {r.paper_lr:.1e}),"
              f" B_opt={b_seq:.0f} seqs x 4096 (paper {r.paper_batch_seqs})")
    print("note: the paper uses Formula 2's dense MHA approximation; 67B actually uses GQA.\n")


# ---------------------------------------------------------------------------
# 3. Optimal model / data allocation (Section 3.2, Formula 4, Table 4)
# ---------------------------------------------------------------------------

M_BASE, A_EXP = 0.1715, 0.5243
D_BASE, B_EXP = 5.8316, 0.4757

TABLE4 = {
    "OpenAI (OpenWebText2)": 0.73,
    "Chinchilla (MassiveText)": 0.49,
    "Ours (Early Data)": 0.450,
    "Ours (Current Data)": 0.524,
    "Ours (OpenWebText2)": 0.578,
}


def m_opt(compute: float) -> float:
    return M_BASE * compute**A_EXP


def d_opt(compute: float) -> float:
    return D_BASE * compute**B_EXP


def check_allocation() -> None:
    print("== 3. M_opt(C), D_opt(C)  (Formula 4) ==")
    assert abs(A_EXP + B_EXP - 1) < 1e-9 and abs(M_BASE * D_BASE - 1) < 1e-3
    print("a + b = 1 and M_base * D_base ~= 1, so M_opt * D_opt = C exactly")
    for c in (1e17, 1e20, 3e20):
        print(f"  C={c:.0e}: M_opt={m_opt(c):.3g}, D_opt={d_opt(c):.3g}, D/M={d_opt(c)/m_opt(c):.2f}")
    for r in RELEASED:
        m = flops_per_token_m(r.shape)
        c = m * r.tokens
        print(f"  {r.name:>3} (C={c:.2g}): actual M={m:.2g}, D={r.tokens:.2g} | "
              f"formula M_opt={m_opt(c):.2g}, D_opt={d_opt(c):.2g}")
    print("  (our arithmetic, not a paper claim: 7B is trained past its compute-optimal D;"
          " 67B sits close to it)")
    print("Table 4 model exponent a  (bigger a -> spend extra compute on the model):")
    for k, v in TABLE4.items():
        print(f"  {k:<26} a={v:.3f}  b={1 - v:.3f}")
    # How much does a 10x compute increase scale the model under each a?
    print("  10x compute -> model grows 10^a:",
          ", ".join(f"a={v:.2f}: x{10**v:.1f}" for v in (0.45, 0.524, 0.578, 0.73)))
    print()


# ---------------------------------------------------------------------------
# 4. Multi-step learning-rate schedule (Section 2.3, Figure 1)
# ---------------------------------------------------------------------------

def multi_step_lr(tokens_seen: float, total_tokens: float, peak: float, step: int,
                  warmup_steps: int = 2000, stages=(0.8, 0.9), factors=(1.0, 0.316, 0.1)) -> float:
    if step < warmup_steps:
        return peak * (step + 1) / warmup_steps
    frac = tokens_seen / total_tokens
    if frac < stages[0]:
        return peak * factors[0]
    if frac < stages[1]:
        return peak * factors[1]
    return peak * factors[2]


def show_schedule() -> None:
    print("== 4. multi-step LR: 100% -> 31.6% -> 10% at 80% / 90% of tokens ==")
    print(f"31.6% = 1/sqrt(10) = {1/sqrt(10):.3f}: two equal factor steps on a log scale")
    peak, total = 4.2e-4, 2.0e12
    for frac in (0.0, 0.5, 0.79, 0.81, 0.89, 0.91, 1.0):
        lr = multi_step_lr(frac * total, total, peak, step=10_000 if frac > 0 else 0)
        print(f"  tokens {frac:>4.0%}: lr={lr:.2e}")
    print("  continual training: a 2T run and a 3T run share the whole first stage (constant LR),")
    print("  so the 3T run can restart from the 2T run's stage-1 checkpoint; cosine cannot.\n")


# ---------------------------------------------------------------------------
# 5. IsoFLOP profile on a synthetic surface
# ---------------------------------------------------------------------------

def synthetic_loss(m: float, d: float) -> float:
    """A made-up Chinchilla-form surface whose optimum exponent equals 0.5243.

    For L = E + A/M^alpha + B/D^beta the compute-optimal M grows as C^(beta/(alpha+beta)).
    """
    alpha, beta = 0.30, 0.30 * A_EXP / (1 - A_EXP)
    return 0.55 + 420.0 / m**alpha + 900.0 / d**beta


def _linear_fit(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float]:
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - slope * mx, slope


def _parabola_vertex(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Least-squares y = p0 + p1 x + p2 x^2, return argmin x = -p1 / (2 p2)."""
    n = len(xs)
    s = [sum(x**k for x in xs) for k in range(5)]
    t = [sum(y * x**k for x, y in zip(xs, ys)) for k in range(3)]
    mat = [[s[0], s[1], s[2], t[0]], [s[1], s[2], s[3], t[1]], [s[2], s[3], s[4], t[2]]]
    for i in range(3):  # Gauss-Jordan elimination
        piv = mat[i][i]
        mat[i] = [v / piv for v in mat[i]]
        for j in range(3):
            if j != i:
                f = mat[j][i]
                mat[j] = [a - f * b for a, b in zip(mat[j], mat[i])]
    p1, p2 = mat[1][3], mat[2][3]
    assert n >= 3 and p2 > 0
    return -p1 / (2 * p2)


def isoflop_fit() -> None:
    print("== 5. IsoFLOP fit on a synthetic loss surface ==")
    budgets = [1e17 * (3e20 / 1e17) ** (i / 7) for i in range(8)]  # 8 budgets, 1e17..3e20
    log_c, log_m = [], []
    for c in budgets:
        center = m_opt(c)
        xs, ys = [], []
        for k in range(-5, 5):  # ~10 allocations per budget
            m = center * 10 ** (k * 0.12)
            xs.append(log(m))
            ys.append(synthetic_loss(m, c / m))
        best_log_m = _parabola_vertex(xs, ys)
        log_c.append(log(c))
        log_m.append(best_log_m)
    intercept, a_hat = _linear_fit(log_c, log_m)
    print(f"  fitted M_opt = {exp(intercept):.3g} * C^{a_hat:.4f}  (surface built for a = {A_EXP})")
    print("  recipe: per budget, scan allocations -> fit a parabola in log M -> take the vertex;")
    print("          then regress log M_opt on log C across budgets.\n")


if __name__ == "__main__":
    check_table3()
    check_hyperparameters()
    check_allocation()
    show_schedule()
    isoflop_fit()
