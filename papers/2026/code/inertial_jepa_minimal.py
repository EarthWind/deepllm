"""Inertial-JEPA (arXiv:2612.26477v1) teaching example, Python 3.9+.

Only the standard library is needed. --results accepts the authors' results/
directory to independently aggregate the three published release records.
No model weights are used. Synthetic features are not physical coordinates.
"""
import argparse
import csv
import json
from math import exp, hypot, isclose, sqrt
from pathlib import Path
from random import Random
from statistics import mean, median


def weights(fit):
    """OLS extrapolation one step after 'fit' evenly spaced observations."""
    if fit < 2:
        raise ValueError("need at least two points to fit a line")
    center = (fit - 1) / 2
    denominator = sum((i - center)**2 for i in range(fit))
    return [1/fit + (fit-center)*(i-center)/denominator for i in range(fit)]


def residual(history, fit=None):
    """Predict the last observed vector using only the preceding observations."""
    fit = len(history)-1 if fit is None else fit
    if fit >= len(history) or len({len(x) for x in history}) != 1:
        raise ValueError("need a rectangular history with one held-out observation")
    w = weights(fit)
    baseline = [sum(a*b for a, b in zip(w, dim))
                for dim in zip(*history[-fit-1:-1])]
    return baseline, [x-y for x, y in zip(history[-1], baseline)]


def unit_vectors(raw, training, eps=1e-6):
    """Fixed coordinate-wise median and unscaled MAD, then row normalization."""
    columns = list(zip(*training))
    center = [median(c) for c in columns]
    mad = [median(abs(x-m) for x in c) for c, m in zip(columns, center)]
    result = []
    for row in raw:
        if len(row) != len(center):
            raise ValueError("training and evaluation feature dimensions differ")
        scaled = [(x-m)/(d+eps) for x, m, d in zip(row, center, mad)]
        norm = max(hypot(*scaled), eps)
        result.append([x/norm for x in scaled])
    return result


def identity_mixer(vectors):
    """Illustrate Eq. 5 with identity projections, before the time embedding."""
    attention, mixed = [], []
    for q in vectors:
        logits = [sum(x*y for x, y in zip(q, k))/sqrt(len(q)) for k in vectors]
        scores = [exp(t-max(logits)) for t in logits]
        probs = [s/sum(scores) for s in scores]
        attention.append(probs)
        mixed.append([sum(p*v for p, v in zip(probs, col)) for col in zip(*vectors)])
    return attention, mixed


def sample_indices(n, budget, rng):
    if not 0 <= budget <= n:
        raise ValueError("invalid token budget")
    return sorted(rng.sample(range(n), rng.randint(0, budget)))


def release_statistics(assets):
    """Read the original CSV/JSONL files from github.com/TianchiXu1/injepa."""
    with (assets/'clevrer_validation_counts_by_video.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len({r['video_id'] for r in rows}) == len(rows) == 5000
    totals = [sum(int(v) for r in rows for k, v in r.items() if k.endswith(suffix))
              for suffix in ('_correct', '_total')]
    with (assets/'pusht_trials.jsonl').open() as f:
        trials = [json.loads(line)['metrics']['pusht_success_rate'] for line in f]
    assert len(trials) == 50 and set(trials) <= {0, 1}
    videos = {}
    with (assets/'movic_rollout.csv').open() as f:
        for row in csv.DictReader(f):
            seq = videos.setdefault(row['video_id'], {})
            step = int(row['step'])
            assert step not in seq
            seq[step] = float(row['per_frame_hungarian_mse'])
    steps = range(1, 18)
    assert len(videos) == 125 and all(set(s) == set(steps) for s in videos.values())
    curve = [mean(s[t] for s in videos.values()) for t in steps]
    print(f'CLEVRER {totals[0]}/{totals[1]} = {totals[0]/totals[1]:.2%}')
    print(f'Push-T release only: {sum(trials)}/{len(trials)} = {mean(trials):.2%}')
    print(f'MOVi-C step 17: {curve[-1]:.5f}, mean: {mean(curve):.5f}')
    return curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--last', type=float, default=7, help='latest value for A')
    parser.add_argument('--fit', type=int, choices=range(2, 6), default=5)
    parser.add_argument('--budget', type=int, choices=range(8), default=4)
    parser.add_argument('--seed', type=int, default=335)
    parser.add_argument('--results', type=Path, help="path to authors' results directory")
    args = parser.parse_args()
    for fit in range(2, 7):
        w = weights(fit)
        assert isclose(sum(w), 1) and isclose(sum(i*a for i, a in enumerate(w)), fit)
    print('OLS weights:', [round(x, 4) for x in weights(args.fit)])
    raw = []
    for name, values in [('A', [0, 2, 4, 6, 8, args.last]),
                         ('B', [12]*5+[15]), ('C', [0]*6)]:
        base, r = residual([(x, 0) for x in values], args.fit)
        print(f'{name}: baseline={base[0]:.2f} observed={values[-1]:.2f} r={r[0]:+.2f}')
        raw.append(r)
    units = unit_vectors(raw, [(-1, -2), (0, 0), (1, 2)])
    attention, mixed = identity_mixer(units)
    print('Identity attention, row A:', [round(x, 4) for x in attention[0]])
    print('Mixed A before time embedding:', [round(x, 4) for x in mixed[0]])
    rng = Random(args.seed)
    selected = [sample_indices(7, args.budget, rng) for _ in range(10000)]
    print(f'k mean={mean(map(len, selected)):.3f}, P(k=0)={selected.count([])/len(selected):.2%}')
    print(f'Theory: {args.budget/2:.2f}, {1/(args.budget+1):.2%}')
    if args.results:
        release_statistics(args.results)


if __name__ == '__main__':
    main()
