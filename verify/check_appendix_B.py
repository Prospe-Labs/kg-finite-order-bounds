"""Check the numerical lemma of Appendix B in dimensions 3, 4 and 5.
NumPy evaluates dyadic interval products over the full rectangular mesh in batches.
Measured full run: 24.842 s on AMD Ryzen 5 5600H / Windows 11 x86-64.
"""

import argparse
from fractions import Fraction as F
from math import floor, isqrt
import numpy as np

if not __debug__:
    raise SystemExit("Verification requires enabled checks. Run without -O or -OO.")
S = 1 << 22
ENDPOINT_LIMIT = (1 << 31) - 1


class Dyadic:
    """Endpoints in units of 2^-22. Integer products and sums stay in int64."""

    def __init__(self, lo, hi):
        self.lo = np.asarray(lo, dtype=np.int64)
        self.hi = np.asarray(hi, dtype=np.int64)
        # Every signed corner product of two accepted endpoints fits in int64.
        if (
            self.lo.min() < -ENDPOINT_LIMIT
            or self.hi.max() > ENDPOINT_LIMIT
            or np.any(self.lo > self.hi)
        ):
            raise ArithmeticError("interval range")

    def __add__(a, b):
        b = const(b)
        return Dyadic(a.lo + b.lo, a.hi + b.hi)

    __radd__ = __add__

    def __neg__(a):
        return Dyadic(-a.hi, -a.lo)

    def __sub__(a, b):
        return a + -const(b)

    def __rsub__(a, b):
        return const(b) + -a

    def __mul__(a, b):
        b = const(b)
        pairs = (a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi)
        lo = np.minimum(np.minimum(pairs[0], pairs[1]), np.minimum(pairs[2], pairs[3]))
        hi = np.maximum(np.maximum(pairs[0], pairs[1]), np.maximum(pairs[2], pairs[3]))
        return Dyadic(lo // S, -((-hi) // S))

    __rmul__ = __mul__

    def root(a):
        lo = np.maximum(a.lo, 0) * S
        hi = a.hi * S
        if hi.min() < 0:
            raise ArithmeticError("negative radicand")
        lower = np.sqrt(lo).astype(np.int64)
        u = np.sqrt(hi).astype(np.int64) + 1
        if np.any(lower * lower > lo):
            lower = lower - (lower * lower > lo)
        if np.any(lower * lower > lo) or np.any(u * u < hi):
            raise ArithmeticError("sqrt bounds")
        return Dyadic(lower, u)


def const(x):
    if isinstance(x, Dyadic):
        return x
    q = F(x) * S
    return Dyadic(q.numerator // q.denominator, -((-q.numerator) // q.denominator))


def sqrtfrac(x):
    z = F(x) * S * S
    k = isqrt(z.numerator // z.denominator)
    upper = k + int(k * k != z)
    assert k * k <= z <= upper * upper
    return Dyadic(k, upper)


def params(d):
    m2 = F(1, d)
    m4 = F(3, d * (d + 2))
    m6 = F(15, d * (d + 2) * (d + 4))
    k = d + 2
    # Entries are squared norms, in angular degree order 0, 1, 2, 3.
    norms_squared = [
        k * k * m6 - 6 * k * m4 + 9 * m2,
        1 - (1 + 2 * k) * m2 + (2 * k + k * k) * m4 - k * k * m6,
        m2 - 2 * m4 + m6,
        1 - 3 * m2 + 3 * m4 - m6,
    ]
    D = F(d, d - 1)
    B = 3 / ((d + 1) * norms_squared[0])
    C = F(k, d + 1) / norms_squared[0]
    K = 1 / ((d + 1) ** 2 * norms_squared[0])
    gamma = 1 / norms_squared[3]
    return D, B, C, K, norms_squared, gamma, D / (B + gamma)


def setup(d):
    _, B, C, K, norms, _, mu = params(d)
    inverse_density = {3: F(1), 4: F(11, 14)}[d]
    return mu, B, C, norms, inverse_density, K


def features(d, r, s):
    mu, B, C, n, _, _ = setup(d)
    a, b, c, e = [sqrtfrac(1 / x) for x in n]
    p = (d + 2) * b + r * e
    q = b + r * e
    h = c + 3 * s * a
    j = c + (d + 2) * s * a

    def evaluate(t):
        z = t * t
        v = (1 - z).root()
        return (
            e * v * (1 - z),
            v * (p * z - q),
            a * t * ((d + 2) * z - 3),
            t * (h - j * z),
            v,
        )

    return evaluate


def absupper(x):
    return np.maximum(-x.lo, x.hi)


def row_bounds(d, r, N, M):
    mu, B, C, n, _, _ = setup(d)
    D = F(d, d - 1)
    s = F(-2, 5)
    f = features(d, r, s)
    ke = const(1 / (1 - r * r))
    ko = const(1 / (1 - s * s))
    assert S % N == S % M == 0 and M <= 16384 and N <= 32768
    u = np.arange(M, dtype=np.int64)[None, :] * (S // M)
    U = Dyadic(u, u + S // M)
    result = []
    for i in range(0, N, 16):
        z = np.arange(i, min(i + 16, N), dtype=np.int64)[:, None] * (S // N)
        t = Dyadic(z, z + S // N)
        v = t * U
        e, h, o, b, _ = f(t)
        even_inner, H, odd_inner, A, wt = f(v)
        even_inner = e * even_inner + ke * h * H
        odd_inner = o * odd_inner + ko * b * A
        prod = Dyadic(0, np.maximum(absupper(even_inner), absupper(odd_inner))) * (
            wt if d == 4 else 1
        )
        # Entries <= ENDPOINT_LIMIT and M<=16384, including this accumulation.
        integral = -(np.sum(-prod.hi, axis=1, dtype=np.int64) // M)
        Z = const(D - mu * B) + const(mu * C) * t * t
        result.extend((Z.lo.ravel() - (const(mu) * Dyadic(0, integral)).hi).tolist())
    return result


def outer(d):
    mu, B, C, n, iv, kappa = setup(d)
    D = F(d, d - 1)
    jlo = F(1, 500)
    jhi = F(123 if d == 3 else 131, 1000)
    tau = F(1, 4)
    assert mu == {3: F(3, 7), 4: F(35, 76)}[d]
    assert D - mu * B == mu / n[3]
    gamma = 1 / n[3]
    eta = (d + 1) ** 2 / (n[1] - n[3])
    eta_o = (d - 1) ** 2 / (9 * n[2] - n[0])
    assert 9 / n[0] * tau**2 + eta_o * tau**6 < gamma * (1 - tau**2) ** 3
    a = F(147, 100)
    b = a if d == 3 else 2 - tau * tau
    # Convexity of (1-z)^(3/2) places its graph under its endpoint chord.
    assert (1 - tau * tau) ** 3 <= (1 - a * tau * tau) ** 2 and 1 - a * tau * tau > 0
    assert 1 - b * tau * tau > 0 and (1 - tau * tau) ** d <= (1 - b * tau * tau) ** 2
    assert mu * (C + gamma * (a + b / 3) - (gamma * a * b + eta) * tau * tau / 3) > F(
        d, 2
    )
    A = 2 * (D / mu - B + C * tau * tau)
    h = 7 if d == 3 else 16
    rest = 2 * (D - mu * B) - 2 * d * jlo - mu * h * jlo / (tau * tau)
    assert rest > 0 and rest**2 > 4 * mu**2 * A * jlo * h / (tau * tau)
    assert d - 2 * mu * C > 0
    for j in (jhi, F(1, d - 1)):
        v = 2 * (D - mu * B) - (d - 2 * mu * C) * j
        assert v > 0 and j * v * v >= 2 * mu**2 * iv * iv
    # Small r: v=r/r_c in [0,1], an upper sum in t and v.
    N = 512
    ix = np.arange(N, dtype=np.int64) * (S // N)
    t = Dyadic(ix, ix + S // N)
    wt = (1 - t * t).root() if d == 4 else const(1)
    top = None
    for i in range(64):
        v = Dyadic(i * S // 64, (i + 1) * S // 64)
        y = 2 * t * (C * t * t - B * (1 - v))
        mx = Dyadic(0, np.maximum(absupper(y), const(iv).hi)) * wt
        ub = (
            mu * F(int(mx.hi.sum()), N * S)
            - mu**2 * B**2 * F(i, 64) ** 2 / d
            + 2 * kappa * mu
            - F(d, (d - 1) ** 2)
        )
        top = ub if top is None else max(ub, top)
    assert top < 0
    return jlo, jhi, top


def weight(d, t):
    base = 1 - t * t
    result = const(1)
    for _ in range((d - 3) // 2):
        result = result * base
    if d % 2 == 0:
        result = result * base.root()
    return result


def feature(d, t, a, b):
    n = params(d)[4]
    x, y, z, v = [sqrtfrac(1 / i) for i in n]
    T = t * t
    u = (1 - T).root()
    return (
        v * u * (1 - T),
        u * (((d + 2) * y + a * v) * T - (y + a * v)),
        x * t * ((d + 2) * T - 3),
        t * ((z + 3 * b * x) - (z + (d + 2) * b * x) * T),
    )


def rows(d, mu, a, b, N, M, near=False):
    D, B, C, K, n, g, _ = params(d)
    assert (
        N > 0 and M > 0 and N % 16 == 0 and S % N == S % M == 0 and max(N, M) <= 16384
    )
    grid = np.arange(M, dtype=np.int64)[None, :] * (S // M)
    U = Dyadic(grid, grid + S // M)
    low = []
    cap = []
    for i in range(0, N, 16):
        ix = np.arange(i, i + 16, dtype=np.int64)[:, None] * (S // N)
        t = Dyadic(ix, ix + S // N)
        s = t * U
        if near:
            # Exact equator-matching correlation in the even plane.
            T = t * t
            su = s * s
            u = (1 - T).root()
            v = (1 - su).root()
            even_inner = (
                u
                * v
                * (g * (1 - T) * (1 - su) + F((d + 1) ** 2) / (n[1] - n[3]) * T * su)
            )
            _, __, o, p = feature(d, t, F(0), b)
            _, __, odd_inner, P = feature(d, s, F(0), b)
        else:
            e, h, o, p = feature(d, t, a, b)
            ee, hh, odd_inner, P = feature(d, s, a, b)
            even_inner = e * ee + h * hh * const(1 / (1 - a * a))
        odd_inner = o * odd_inner + p * P * const(1 / (1 - b * b))
        Kmax = Dyadic(
            0, np.maximum(absupper(even_inner), absupper(odd_inner))
        ) * weight(d, s)
        integ = -(np.sum(-Kmax.hi, axis=1, dtype=np.int64) // M)
        Z = const(D - mu * B) + mu * C * t * t
        low.extend((Z.lo.ravel() - (const(mu) * Dyadic(0, integ)).hi).tolist())
        cap.extend(
            (
                (2 * np.arange(i, i + 16, dtype=np.int64) + 1) * weight(d, t).hi.ravel()
            ).tolist()
        )
    return low, cap


def mass_check(d, z, caps, N, left, right):
    """Fill by increasing lower price and test both ends of every cost segment."""
    W = 2 * N * N * S
    m = 0
    total = 0
    worst = None
    knots = 0
    for i in sorted(range(N), key=z.__getitem__):
        nextm = m + caps[i]
        lo = max(left, F(m, W))
        hi = min(right, F(nextm, W))
        if lo <= hi:
            for j in (lo, hi):
                gap = (F(total, W) + (j - F(m, W)) * z[i]) / S - d * j * j / 2
                if j > 0:
                    worst = gap if worst is None else min(worst, gap)
                else:
                    assert gap == 0
                knots += 1
        m = nextm
        total += caps[i] * z[i]
        if F(m, W) >= right:
            break
    assert F(m, W) >= right and worst is not None
    return worst, knots


def small_r(d, mu, N=2048, M=256):
    D, B, C, K, n, g, _ = params(d)
    assert d == 5
    iv = F(2, 3)
    ix = np.arange(N, dtype=np.int64) * (S // N)
    t = Dyadic(ix, ix + S // N)
    w = weight(d, t)
    worst = None
    for i in range(M):
        v = Dyadic(i * (S // M), (i + 1) * (S // M))
        vP = 2 * t * (C * t * t - B * (1 - v))
        integrand = Dyadic(0, np.maximum(absupper(vP), const(iv).hi)) * w
        ub = (
            mu * F(int(integrand.hi.sum()), N * S)
            - mu**2 * B**2 * F(i, M) ** 2 / d
            + 2 * mu * K
            - F(d, (d - 1) ** 2)
        )
        worst = ub if worst is None else max(ub, worst)
    return worst


def rational_root(q):
    """Tight rational endpoints for rounding the printed chord and slope rules."""
    unit = 1 << 80
    k = isqrt(q.numerator * unit**2 // q.denominator)
    low = F(k, unit)
    high = low if low**2 == q else F(k + 1, unit)
    assert 0 <= low and low**2 <= q <= high**2
    return low, high


def big_mass(d, mu, jlo, N=4096):
    # Dual supporting slopes for the equatorial-band filling bound, including t=0.
    D, B, C, K, n, g, _ = params(d)
    assert d == 5
    iv = F(2, 3)
    i = np.arange(N, dtype=np.int64) * (S // N)
    t = Dyadic(i, i + S // N)
    w = weight(d, t)
    H = 2 * t * (D - mu * B + mu * C * t * t) - mu * iv
    worst = None
    jmax = F(1, d - 1)
    for j in range(128):
        lo = jlo + (jmax - jlo) * j / 128
        hi = jlo + (jmax - jlo) * (j + 1) / 128
        mid = (lo + hi) / 2
        # In dimension five the boundary is sqrt(1-sqrt(1-4*mid)).
        low, high = rational_root(1 - 4 * mid)
        left = rational_root(1 - high)[0]
        right = rational_root(1 - low)[1]

        def rounded_slope(x):
            return round(32768 * (2 * (D - mu * B + mu * C * x * x) - mu * iv / x))

        # The slope increases with x, so agreement determines the unique rounding.
        nearest = rounded_slope(left)
        assert left > 0 and nearest == rounded_slope(right)
        slope = F(nearest, 32768)
        paid = Dyadic(0, np.maximum(0, (slope * t - H).hi)) * w
        discount = F(int(paid.hi.sum()), N * S)
        for J in (lo, hi):
            gap = slope * J - discount - d * J * J
            worst = gap if worst is None else min(worst, gap)
    return worst


def near_mass(d, mu, J, tau, delta, N, M):
    D, B, C, K, n, g, crit = params(d)
    assert mu == crit
    # Match the even plane on the equator. The odd plane uses b=-2/5 throughout.
    eta = (d + 1) ** 2 / (n[1] - n[3])

    def chord(k):
        low, high = rational_root((1 - delta**2) ** k)
        rounded = floor(100000 * (1 - high) / delta**2)
        assert rounded == floor(100000 * (1 - low) / delta**2)
        lam = F(rounded - 2, 100000)
        assert (
            1 - lam * delta**2 > 0 and (1 - delta**2) ** k <= (1 - lam * delta**2) ** 2
        )
        return lam

    a = chord(3)
    b = chord(d)
    assert mu * (C + g * (a + b / 3) - (g * a * b + eta) * delta**2 / 3) > F(d, 2)
    # Outside that core, the odd-plane correlation may not be changed on its own:
    # keep b=-2/5 on the whole near region and verify odd_inner<=even_inner on [0,delta].
    b = F(-2, 5)
    n0, n1, n2, n3 = n
    # Bound the odd kernel by the product of the two diagonal norm bounds.
    max_o = 3 * sqrtfrac(1 / n0)
    offset = sqrtfrac(1 / n2) + 3 * b * sqrtfrac(1 / n0)
    slope = sqrtfrac(1 / n2) + (d + 2) * b * sqrtfrac(1 / n0)
    # Upper bound for |offset|+delta^2 |slope|:
    res = F(int(absupper(offset)), S) + delta**2 * F(int(absupper(slope)), S)
    assert (
        delta**2 * (F(int(max_o.hi), S) ** 2 + res**2 / (1 - b * b))
        < g * (1 - delta**2) ** 3
    )
    z, cap = rows(d, mu, 0, b, N, M, near=True)
    lowest = None
    for i, x in enumerate(z):
        if F(i + 1, N) <= delta or F(i, N) >= tau:
            continue
        # J_n^2=2 int t w m(t) int_0^t s w m(s) ds dt.
        gap = F(x, S) - d * min(J, F((i + 1) ** 2, 2 * N * N))
        lowest = gap if lowest is None else min(lowest, gap)
    H = d * (d - 1) * (d + 4) // 6
    A = 2 * (D / mu - B + C * tau * tau)
    # Joint budget J_n+J_f<=J, so the worst cross coefficient is at J_n=J.
    assert J <= A * tau * tau / H
    rest = 2 * (D - mu * B + mu * C * tau**2) - 2 * d * J
    assert rest > 0 and rest**2 > 4 * mu**2 * A * J * H / tau**2
    return lowest


def verify():
    N, M = 4096, 1024
    limits = {3: F("0.0000050391"), 4: F("0.0000017159"), 5: F("0.000017604")}
    for d, ends, correlations in (
        (3, (".010", ".040", ".123"), ("-.765", "-.735", "-.650")),
        (4, (".006", ".025", ".050", ".131"), ("-.739", "-.720", "-.680", "-.630")),
    ):
        left, last, small = outer(d)
        margins = []
        for right, a in zip(map(F, ends), map(F, correlations)):
            heights = row_bounds(d, a, N, M)
            capacities = [(2 * i + 1) * S for i in range(N)]
            margin, _ = mass_check(d, heights, capacities, N, left, right)
            margins.append(margin)
            left = right
        assert left == last and min(margins) > limits[d]
        print(
            f"d={d} minimum half-slack = {min(margins)} ({float(min(margins)):.14g}); B1 upper = {small}",
            flush=True,
        )

    d, mu = 5, F(16, 33)
    left, last = F(17, 2000), F(13, 100)
    small = small_r(d, mu, 4096, 512)
    near = near_mass(d, mu, left, F(51, 100), F(9, 100), N, M)
    large = big_mass(d, mu, last, 4096)
    assert (
        small < 0 and near >= F(77547, 33554432) and large >= F(570499671, 536870912000)
    )
    margins = []
    for right, a, b in (
        (".021", "-.70", "-.4"),
        (".041", "-.656", "-.4"),
        (".068", "-.585", "-.55"),
        (".096", "-.525", "-.58"),
        (".130", "-.465", "-.59"),
    ):
        right = F(right)
        heights, caps = rows(d, mu, F(a), F(b), N, M)
        margin, _ = mass_check(d, heights, caps, N, left, right)
        margins.append(margin)
        left = right
    assert left == last and min(margins) > limits[d]
    print(
        f"d={d} minimum half-slack = {min(margins)} ({float(min(margins)):.14g}); B1 upper = {small}"
    )
    print(f"d={d} near-transition lower = {near}; large-mass lower = {large}")
    print("PASS Appendix B")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    verify()
