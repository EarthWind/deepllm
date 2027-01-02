"""ID-WM teaching lab. Standard library only. No learned model or paper training.

Two bounded 1-D transitions stand in for DDIM and a forward transformer.
Run with --check to exercise both CEM loops and audit rounded table entries.
"""
import argparse
from math import isclose
from random import Random
from statistics import mean, pstdev

# Tables 1, 3, 4 and 8. Success rates as percentages, excluding coverage.
STATE = {
    "HIQL": (83, 62, 45, 2, 87, 32),
    "GCBC": (80, 100, 100, 21, 100, 15),
    "Diffuser": (80, 7, 0, 0, 1, 1),
    "H-Diffuser": (92, 10, 1, 1, 55, 27),
    "SL-WM": (97, 88, 19, 21, 10, 10),
    "ID-WM": (99, 100, 100, 77, 100, 100),
}
VISION = {"DINO-WM": (84, 16, 0, 0), "HWM": (96, 46, 14, 2),
          "ID-WM": (90, 60, 50, 26)}
HORIZONS = (3, 4, 5, 6, 8, 12, 25)
SWEEP = ((6, 4, 6, 8, 4, 10, 6), (14, 14, 28, 50, 64, 48, 24),
         (50, 56, 64, 82, 76, 74, 42), (60, 76, 86, 86, 100, 90, 44),
         (74, 84, 96, 98, 94, 76, 38))
BUDGET = (21, 28, 77)
CANDIDATES = {"A": (1, 3), "B": (1.5, 1.5)}


def gain(baseline):
    return 100 * (mean(STATE["ID-WM"]) / mean(STATE[baseline]) - 1)


def rollout(start, sequence, bound):
    """One upper hop <= 3, one lower action <= 1. Return future states."""
    states = []
    for u in sequence:
        start += max(-bound, min(bound, u))
        states.append(start)
    return states


def penalty(z):
    return mean(max(0, abs(x) - 2) for x in z)


def upper_cost(z, goal, alpha, start=0):
    return (rollout(start, z, 3)[-1] - goal)**2 + alpha * penalty(z)


def cem(rng, length, score, samples=100, elites=10, rounds=9):
    """Diagonal Gaussian cross-entropy method with a small variance floor."""
    mu, sigma = [0.] * length, [1.] * length
    best = (float("inf"), ())
    for _ in range(rounds):
        population = []
        for _ in range(samples):
            x = tuple(rng.gauss(m, s) for m, s in zip(mu, sigma))
            population.append((score(x), x))
        population.sort()
        best = min(best, population[0])
        for i, values in enumerate(zip(*(x for _, x in population[:elites]))):
            mu[i], sigma[i] = mean(values), max(.01, pstdev(values))
    return best[1]


def plan(goal, alpha, seed):
    rng = Random(seed)
    actual, history = 0., []
    for _ in range(4):
        z = cem(rng, 2, lambda v: upper_cost(v, goal, alpha, actual))
        targets = rollout(actual, z, 3)
        for target in targets:
            actions = cem(rng, 3, lambda a: (rollout(actual, a, 1)[-1] - target)**2)
            actual = rollout(actual, actions, 1)[-1]
            history.append((target, actions, actual))
        if abs(actual - goal) < .02:
            break
    return history


def check():
    assert rollout(0, (4, -4), 3) == [3, 0]
    assert penalty((-3, 2)) == .5
    assert [upper_cost(CANDIDATES["A"], 4, a) for a in (0, 2, 4)] == [0, 1, 2]
    assert upper_cost(CANDIDATES["B"], 4, 4) == 1
    assert isclose(gain("GCBC"), 100 * 160 / 416)
    assert round(gain("SL-WM"), 1) == 135.1
    assert SWEEP[4][HORIZONS.index(5)] == 96
    for goal in (-4, 0, 4, 8):
        trace = plan(goal, 2, 42)
        assert len(trace) % 2 == 0 and abs(trace[-1][-1] - goal) < .02
    print("Checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--goal", type=float, default=4)
    parser.add_argument("--alpha", type=float, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
    print("Table 1, mean SR (%)", {k: round(mean(v), 2) for k, v in STATE.items()})
    for baseline in ("GCBC", "SL-WM"):
        print(f"Relative gain over {baseline}: {gain(baseline):.2f}%")
    print("Toy comparison, two fixed candidates:")
    for name, z in CANDIDATES.items():
        print(name, z, "cost", upper_cost(z, args.goal, args.alpha))
    print("Fresh two-level CEM search, bounded 1-D toy:")
    for t, actions, x in plan(args.goal, args.alpha, args.seed):
        print(f"target {t:.4f}, raw controls {tuple(round(a, 3) for a in actions)}, observed {x:.4f}")
    print(f"Residual {abs(x - args.goal):.5f}")
