"""Layer Normalization (Ba et al., 2016). Python 3.9+, standard library only.

Two-dimensional batch: compare statistics by row (LN) and by column
(training BN), then check the LN backward pass with central differences.
No trained model or reproduction of paper benchmark scores is implied.
"""
import argparse
from math import isclose, isfinite, sqrt
from statistics import fmean

ROW = (1, 3, 5, 7)
GAIN = (1, 2, 1, .5)
BIAS = (0, 1, 0, -1)


def standardize(x, eps=1e-5):
    """Return standardized coordinates, mean, population variance, divisor."""
    if not x or eps < 0 or not isfinite(eps):
        raise ValueError("need a nonempty row and a finite nonnegative epsilon")
    mu = fmean(x)
    var = fmean((v-mu)**2 for v in x)
    scale = sqrt(var + eps)
    if scale == 0:
        raise ValueError("constant row requires positive epsilon")
    return [(v-mu)/scale for v in x], mu, var, scale


def layer_norm(x, gain, bias, eps=1e-5):
    if not len(x) == len(gain) == len(bias):
        raise ValueError("expect one gain and one bias per feature")
    z = standardize(x, eps)[0]
    return [a*g+b for a, g, b in zip(z, gain, bias)]


def training_bn(batch, eps=1e-5):
    """Return standardized columns before affine parameters. No running stats."""
    if len(batch) < 2 or len({len(row) for row in batch}) != 1:
        raise ValueError("expected a rectangular batch with at least two rows")
    cols = [standardize(col, eps)[0] for col in zip(*batch)]
    return list(zip(*cols))


def backward(x, gain, dy, eps=1e-5):
    """Vector-Jacobian product for one row. Sum parameter gradients across rows."""
    if not len(x) == len(gain) == len(dy):
        raise ValueError("inconsistent dimensions")
    z, _, _, scale = standardize(x, eps)
    g = [a*b for a, b in zip(gain, dy)]
    avg = fmean(g)
    projected = fmean(a*b for a, b in zip(g, z))
    dx = [(a-avg-b*projected)/scale for a, b in zip(g, z)]
    return dx, [a*b for a, b in zip(dy, z)], list(dy)


def gradient_check():
    x, gain, bias = list(ROW), list(GAIN), list(BIAS)
    dy = [.8, -.2, .4, 1.1]

    def objective():
        return sum(a*b for a, b in zip(layer_norm(x, gain, bias), dy))

    errors = []
    step = 1e-5
    for values, gradients in zip((x, gain, bias), backward(x, gain, dy)):
        for i, expected in enumerate(gradients):
            old = values[i]
            values[i] = old + step
            high = objective()
            values[i] = old - step
            low = objective()
            values[i] = old
            errors.append(abs((high-low)/(2*step)-expected))
    return max(errors)


def self_test():
    z, mu, var, _ = standardize(ROW, 0)
    assert (mu, var) == (4, 5)
    for alpha, delta in ((1, 10), (3, -7), (-1, 0)):
        changed = standardize([alpha*v+delta for v in ROW], 0)[0]
        assert all(isclose(a, b if alpha > 0 else -b) for a, b in zip(changed, z))
    assert standardize([2, 2])[0] == [0, 0]
    assert layer_norm([9], [3], [7]) == [7]
    dx = backward(ROW, [1]*4, [0, 0, 1, 0], 0)[0]
    assert abs(sum(dx)) < 1e-12 and abs(sum(a*b for a, b in zip(dx, z))) < 1e-12
    for d in (2, -2):
        batch = [ROW, [x+d for x in ROW]]
        assert training_bn(batch, 0)[0][2] == (-1 if d > 0 else 1)
    assert gradient_check() < 1e-8


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--peer-shift', type=float, default=2, help="B = A + shift")
    parser.add_argument('--eps', type=float, default=1e-5)
    args = parser.parse_args()
    if (not isfinite(args.eps) or args.eps < 0 or not isfinite(args.peer_shift)
            or (args.eps == 0 and args.peer_shift == 0)):
        parser.error("use finite inputs and eps >= 0, positive for identical rows")
    self_test()
    peer = [x+args.peer_shift for x in ROW]
    z, mu, var, scale = standardize(ROW, args.eps)
    bn = training_bn([ROW, peer], args.eps)
    print(f'A={ROW}, B={peer}, eps={args.eps:g}')
    print(f'A[2] before affine: LN={z[2]:+.6f}  training BN={bn[0][2]:+.6f}')
    print(f'mean={mu}, var={var}, divisor={scale:.6f}')
    print('z:', [round(v, 6) for v in z])
    print('y:', [round(v, 6) for v in layer_norm(ROW, GAIN, BIAS, args.eps)])
    dx, _, _ = backward(ROW, [1]*4, [0, 0, 1, 0], args.eps)
    print('d z[2] / d A:', [round(v, 6) for v in dx])
    print(f'gradient check (eps=1e-5), max abs error: {gradient_check():.3e}')


if __name__ == '__main__':
    main()
