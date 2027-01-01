"""A²-JEPA (arXiv:2612.28528v1) teaching examples, Python 3.9+ stdlib.

Table 2 rates are reported percentages. All model calculations below are
analytical toy examples. No simulator, trained model or robot is needed.
"""
import argparse
from math import isclose, sqrt
from statistics import fmean

TASKS = ('Push', 'Drawer', 'Pick-place', 'Plate-slide', 'Bin-pick', 'Window', 'Door-lock')
# Rows: expert, expert with IDM, excitation, excitation with IDM.
SHIFTED = (
    (24.9, 28.3, 28.1, 15.7, 27.2, 22.4, 20.9),
    (30.8, 24.7, 25.7, 15.6, 27.0, 21.7, 20.0),
    (61.6, 85.2, 55.0, 32.6, 50.8, 18.3, 14.4),
    (85.4, 87.9, 71.3, 51.6, 70.8, 78.9, 57.6),
)
BASE = (
    (56.8, 72.7, 55.3, 31.3, 33.0, 30.9, 17.0),
    (56.7, 71.9, 59.6, 27.1, 31.8, 35.5, 21.7),
    (92.1, 98.2, 76.5, 62.3, 77.9, 12.3, 4.9),
    (95.6, 98.6, 99.1, 78.8, 76.3, 83.8, 57.3),
)
# Published means may differ from the mean of the rounded cells.
MEANS = (23.9, 23.6, 45.4, 71.9)


def excite(command, std, normal):
    """Equation 4: one coordinate. normal is a supplied N(0,1) draw."""
    return min(1., max(-1., command + 1.5 * std * normal))


def plan(b):
    """Scalar F(a)=a, training mean +1, goal -1, in abstract units."""
    predictions = [a + b * (a - 1.) for a in (-1., 1.)]
    costs = [(z + 1.) ** 2 for z in predictions]
    choice = 'tie' if costs[0] == costs[1] else ('close' if costs[0] < costs[1] else 'open')
    return predictions, costs, choice


def forward_excess(q, b):
    """Compute, rather than assume, Prop. 3.1 for a two-point training law."""
    actions = (1 - sqrt(q), 1 + sqrt(q))
    return fmean((a + b * (a - 1) - a) ** 2 for a in actions)


def risks(q, k, alpha=1., sigma=1.):
    """Example 6.1, summed squared errors. k controls response retention."""
    if q < 0 or not -1 <= k <= 1 or sigma <= 0:
        raise ValueError('require q >= 0, |k| <= 1, sigma > 0')
    signal = alpha**2 * q
    forward = 1 + sigma**2 / (signal + sigma**2)
    inverse = q * sigma**2 / (k**2 * signal + sigma**2)
    return forward, inverse


def hit(steps, tolerance=.02):
    """Both errors in metres must meet their bounds on the SAME step."""
    return any(hand <= .05 and obj <= tolerance for hand, obj in steps)


def check():
    assert excite(.8, .2, 1) == 1 and isclose(excite(.8, .2, -1), .5)
    assert [plan(b)[2] for b in (-2, -1, 0)] == ['open', 'tie', 'close']
    assert plan(-2)[1] == [16., 4.]
    assert not hit([(.01, .04), (.06, .01)]) and hit([(.05, .02)])
    for q in (0, .04, .25, 1, 2):
        for b in (-2, -.75, 0, 1):
            assert isclose(forward_excess(q, b), b*b*q, abs_tol=1e-13)
        f0, i0 = risks(q, 0)
        f1, i1 = risks(q, 1)
        assert f0 == f1 and isclose(i0 - i1, q*q/(1+q), abs_tol=1e-13)
    assert all(abs(fmean(row)-m) <= .1 for row, m in zip(SHIFTED, MEANS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--q', type=float, default=.25, help='action variance [0, 2]')
    parser.add_argument('--b', type=float, default=-2, help='slope error [-3, 1]')
    args = parser.parse_args()
    q, b = args.q, args.b
    if not (0 <= q <= 2 and -3 <= b <= 1):
        parser.error('require 0 <= q <= 2 and -3 <= b <= 1')
    check()
    print('Fig. 01: executed', [excite(.8, .2, n) for n in (1, -1)])
    pred, costs, choice = plan(b)
    print('Fig. 03: [close, open] predictions', pred, 'costs', costs, 'choice', choice)
    print(f'Forward excess: {forward_excess(q, b):.6f} (theory: {b*b*q:.6f})')
    for k in (0, 1):
        f, inv = risks(q, k)
        print(f'Fig. 04: k={k}, forward={f:.6f}, inverse={inv:.6f}')
    print(f'IDM deletion cost: {risks(q,0)[1]-risks(q,1)[1]:.6f}')
    print('Table 2: shifted / base means from rounded cells (%)')
    for label, s, t in zip(('expert', 'expert+IDM', 'excitation', 'both'), SHIFTED, BASE):
        print(f'{label:12} {fmean(s):.3f} / {fmean(t):.3f}')
    e, ei, a, ai = MEANS
    print(f'Published shifted means: gain {ai-e:+.1f} pp, interaction {(ai-a)-(ei-e):+.1f} pp')


if __name__ == '__main__':
    main()
