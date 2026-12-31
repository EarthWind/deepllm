"""JEPA-SIM (arXiv:2612.27831v1) teaching calculations. Python 3.9+, stdlib.

Recompute from reported rounded tables and show geometry and buffer indexing.
No checkpoints, recorded clips or learned policy are involved.
"""
from argparse import ArgumentParser
from math import ceil, dist, floor, isclose, isfinite
from statistics import fmean

# P3-P6: native height, width, patch side. Table S3.
LEVELS = ((116, 200, 8), (58, 100, 4), (29, 50, 2), (15, 25, 1))
OFFSETS = (.5, 1.5, 2.5, 4.)
# Plan ADE in metres from Tables 1 and 5, at OFFSETS, not planning horizons.
ADE = {
    'JEPA-SIM': (.165, .279, .362, .454),
    'OmniRe': (.274, .562, .617, .641),
    'SplatAD': (.310, .701, .758, .789),
    'TF-only': (.164, .287, .397, .530),
    'No layout': (.192, .332, .433, .545),
    'Direct BEV': (.459, 1.038, 1.491, 2.059),
}


def pyramid():
    for h, w, p in LEVELS:
        rows, cols = ceil(h/p), ceil(w/p)
        yield (h, w), (rows*p, cols*p), p, rows*cols


def project(x, z, right=0., forward=0.):
    """Toy level pinhole camera. X right, Z forward, camera height 1.5 m.

    Returns the ground contact point without clipping or occlusion handling.
    """
    depth = z - forward
    if not all(map(isfinite, (x, z, right, forward))) or depth <= 0:
        raise ValueError("need finite coordinates and positive target depth")
    return 320 + 400*(x-right)/depth, 180 + 400*1.5/depth


def warp_line(values, flow, residual):
    """One spatial row of backward bilinear sampling, replicated border."""
    if not values or not len(values) == len(flow) == len(residual):
        raise ValueError("arrays must be nonempty and equally long")
    out = []
    for j, (delta, r) in enumerate(zip(flow, residual)):
        x = min(len(values)-1, max(0., j+delta))
        lo, hi = floor(x), ceil(x)
        out.append(values[lo] + (x-lo)*(values[hi]-values[lo]) + r)
    return out


def windows(k, steps):
    """R = observed history, P = prediction, index t -> t+1."""
    if k < 1 or steps < 1:
        raise ValueError("positive window and horizon required")
    history = [f'R{i}' for i in range(k)]
    for target in range(k, k+steps):
        yield tuple(history), target
        history = history[1:] + [f'P{target}']


def loss(tf_positions, recurrent):
    """Eq. 7. Each argument contains already level-averaged errors."""
    return (fmean(tf_positions)+sum(recurrent))/(1+len(recurrent))


def displacement(reference, plan):
    if not reference or len(reference) != len(plan):
        raise ValueError("need matched, nonempty waypoints")
    errors = [dist(a, b) for a, b in zip(reference, plan)]
    return fmean(errors), errors[-1]


def improvement(baseline, prediction):
    return 100*(baseline-prediction)/baseline


def self_test():
    assert 6*sum(t[-1] for t in pyramid()) == 9000
    assert project(2, 20) == (360., 210.)
    assert project(2, 20, .5, 5) == (360., 220.)
    assert warp_line([2, 6, 10], [-1, .25, 1], [0, -1, 0]) == [2, 6, 10]
    assert list(windows(4, 5))[-1] == (('P4','P5','P6','P7'), 8)
    assert loss([1, 2, 3, 4], []) == 2.5
    assert loss([1, 2, 3, 4], [5, 6]) == 4.5
    assert displacement([(0,0),(1,0)], [(0,0),(4,4)]) == (2.5, 5.)
    assert isclose(improvement(.530, .454), 14.3396226415, abs_tol=1e-8)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--right', type=float, default=.5, help='ego rightward travel (m)')
    parser.add_argument('--forward', type=float, default=5., help='ego forward travel (m)')
    parser.add_argument('--steps', type=int, default=8, choices=range(1, 9))
    parser.add_argument('--offset', type=float, choices=OFFSETS, default=4.)
    args = parser.parse_args()
    self_test()
    try:
        uv = project(2, 20, args.right, args.forward)
    except ValueError as error:
        parser.error(str(error))
    print(f'Toy projection (px): {project(2, 20)} -> {uv}')
    print('Backward sample, before residual:', warp_line([2,6,10], [0,.25,0], [0]*3))
    print('UniAD tokens/frame:', 6*sum(level[-1] for level in pyramid()))
    for h, target in windows(4, args.steps):
        print(' '.join(h), f'+ motion {target-1}->{target}, layout {target} -> P{target}, target R{target}')
    print('Toy training loss:', loss([1,2,3,4], [5,6]))
    print('Toy ADE/FDE (m):', displacement([(0,0),(1,0)], [(0,0),(4,4)]))
    i = OFFSETS.index(args.offset)
    full = ADE['JEPA-SIM'][i]
    print(f'nuScenes offset {args.offset:g}s, Plan ADE={full:.3f} m')
    for name in ('TF-only', 'OmniRe', 'Direct BEV'):
        print(f'  reduction vs {name}: {improvement(ADE[name][i], full):+.2f}%')
    print(f'In-house trajectory reductions: ADE {improvement(.964,.848):.1f}%, FDE {improvement(2.945,2.545):.1f}%')
    print(f'Observation only: nuScenes SplatAD {280/28:.1f}x, OpenScene VH {72.24/14.14:.1f}x')


if __name__ == '__main__':
    main()
