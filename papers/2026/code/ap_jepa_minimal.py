"""AP-JEPA (arXiv:2612.24874v1), two-dimensional teaching example.

Python 3, standard library only. Risks sum over coordinates. No network training.
Run python3 ap_jepa_minimal.py --help for settings.
"""
import argparse
from math import atan2, cos, degrees, isclose, radians, sin, sqrt
from random import Random


def exact(angle, slow=.9, fast=.5):
    """Population risks and readout for Q(angle) applied to two OU factors."""
    c, s = cos(radians(angle)), sin(radians(angle))
    a = slow*c*c + fast*s*s
    b = (slow-fast)*c*s
    d = slow*s*s + fast*c*c
    dense = 2 - slow**2 - fast**2
    ap = 2 - a*a - d*d
    assert isclose(ap-dense, 2*b*b, abs_tol=1e-12)
    return (a, b, d), dense, ap, max(abs(c), abs(s))


def posthoc(n, seed, angle, slow, fast):
    """Estimate a common whitening map and diagonalize symmetric lag covariance.

    Use unlabelled train pairs. Report absolute loading on fresh population
    factors analytically using the known simulation map, never for fitting.
    """
    rng = Random(seed)
    c, s = cos(radians(angle)), sin(radians(angle))

    def observe(z, w):
        return c*z-s*w, s*z+c*w

    pairs = []
    for _ in range(n):
        u, v, e, f = (rng.gauss(0, 1) for _ in range(4))
        pairs.append((observe(u, v), observe(slow*u+sqrt(1-slow**2)*e,
                                             fast*v+sqrt(1-fast**2)*f)))
    points = [p for pair in pairs for p in pair]
    mx, my = (sum(p[j] for p in points)/(2*n) for j in (0, 1))
    # Inverse Cholesky whitening. Either whitening convention works.
    l11 = sqrt(sum((x-mx)**2 for x, y in points)/(2*n))
    l21 = sum((x-mx)*(y-my) for x, y in points)/(2*n*l11)
    l22 = sqrt(sum((y-my)**2 for x, y in points)/(2*n)-l21**2)

    def whiten(x, y):
        return x/l11, (y-l21*x/l11)/l22

    z = [[whiten(x-mx, y-my) for x, y in pair] for pair in pairs]
    a = sum(x*u for (x, y), (u, v) in z)/n
    b = sum(x*v+y*u for (x, y), (u, v) in z)/(2*n)
    d = sum(y*v for (x, y), (u, v) in z)/n
    phi = .5*atan2(2*b, a-d)
    cp, sp = cos(phi), sin(phi)
    residual = b*cos(2*phi)+(d-a)*sin(2*phi)/2
    assert abs(residual) < 1e-12

    def column(x, y):
        u, v = whiten(*observe(x, y))
        return cp*u+sp*v, -sp*u+cp*v

    (p, r), (q, t) = column(1, 0), column(0, 1)
    mcc = max(abs(p)/sqrt(p*p+q*q)+abs(t)/sqrt(r*r+t*t),
              abs(q)/sqrt(p*p+q*q)+abs(r)/sqrt(r*r+t*t))/2
    return degrees(phi), mcc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--angle', type=float, default=45)
    parser.add_argument('--slow', type=float, default=.9)
    parser.add_argument('--fast', type=float, default=.5)
    parser.add_argument('--pairs', type=int, default=20000)
    parser.add_argument('--seed', type=int, default=334)
    args = parser.parse_args()
    if not (0 < args.fast <= args.slow < 1 and args.pairs >= 3 and 0 <= args.angle <= 90):
        parser.error('need 0 < fast <= slow < 1, pairs >= 3 and 0 <= angle <= 90')
    a, b = args.slow, args.fast
    print('angle    K11    K12    K22    dense      AP    extra    MCC   single_R2 full_R2')
    for angle in sorted({0, args.angle, 45, 90}):
        (x, y, z), dense, ap, mcc = exact(angle, a, b)
        print(f'{angle:5.1f} {x:6.3f} {y:6.3f} {z:6.3f} {dense:8.4f} {ap:7.4f}'
              f' {ap-dense:8.4f} {mcc:6.3f} {mcc*mcc:9.3f}   1.000')
    print(f'AP risk with (slow, normalized square of slow): {2-a*a-a**4:.4f}, fast R2=0')
    phi, mcc = posthoc(args.pairs, args.seed, args.angle, a, b)
    print(f'Estimated slow direction in whitened space: {phi:.2f} deg, aligned MCC={mcc:.5f}')
    if a == b:
        print('Tied rates: sample orientation is arbitrary, no identifiable axes.')


if __name__ == '__main__':
    main()
