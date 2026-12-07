"""Replay the complete rational tables and the circle bound in Appendices C and D.
NumPy evaluates batches of outward binary64 intervals and nonnegative sums.
Measured full run: 48.745 s on AMD Ryzen 5 5600H / Windows 11 x86-64.
"""

import argparse
import json
import math
from fractions import Fraction as Q
from pathlib import Path
import numpy as np

if not __debug__:
    raise SystemExit("Verification requires enabled checks. Run without -O or -OO.")


def read_table(default):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "table",
        type=Path,
        nargs="?",
        default=Path(default),
        help=f"JSON input inside the current package (default: {default})",
    )
    path = parser.parse_args().table.resolve()
    if Path.cwd().resolve() not in path.parents:
        raise ValueError("The input table must be inside the package.")

    def reject_float(value):
        raise ValueError(f"Expected integer or rational string, got {value}")

    return json.loads(
        path.read_bytes(), parse_float=reject_float, parse_constant=reject_float
    )


def down(a):
    return np.nextafter(a, -np.inf)


def up(a):
    return np.nextafter(a, np.inf)


class Interval:
    def __init__(self, a, b=None):
        if isinstance(a, Q):
            self.lower = down(float(a))
            self.upper = up(float(a))
            return
        self.lower = np.asarray(a, dtype=float)
        self.upper = self.lower if b is None else np.asarray(b, dtype=float)

    def __add__(self, v):
        o = iv(v)
        return Interval(down(self.lower + o.lower), up(self.upper + o.upper))

    __radd__ = __add__

    def __neg__(self):
        return Interval(-self.upper, -self.lower)

    def __sub__(self, v):
        return self + (-iv(v))

    def __rsub__(self, v):
        return iv(v) + (-self)

    def __mul__(self, v):
        o = iv(v)
        m = [
            self.lower * o.lower,
            self.lower * o.upper,
            self.upper * o.lower,
            self.upper * o.upper,
        ]
        return Interval(down(np.minimum.reduce(m)), up(np.maximum.reduce(m)))

    __rmul__ = __mul__

    def sq(self):
        return Interval(
            down(np.maximum(0, np.maximum(self.lower, -self.upper)) ** 2),
            up(np.maximum(abs(self.lower), abs(self.upper)) ** 2),
        )

    def sqrt(self):
        return Interval(
            down(np.sqrt(np.maximum(0, self.lower))),
            up(np.sqrt(np.maximum(0, self.upper))),
        )

    def absupper(self):
        return np.maximum(abs(self.lower), abs(self.upper))


def iv(v):
    return v if isinstance(v, Interval) else Interval(v)


def power(v, n):
    ret = Interval(1)
    while n:
        if n % 2:
            ret = ret * v
        n //= 2
        if n:
            v = v.sq()
    return ret


def nonnegative_sum_upper(v, axis=None):
    a = np.maximum(0, v)
    # A multiple of n times machine epsilon covers addition rounding, even in serial order.
    n = a.size if axis is None else a.shape[axis]
    return up(np.sum(a, axis=axis) * (1 + 4 * n * np.finfo(float).eps) + 1e-280)


def dimension_constants(d):
    D = Q(d, d - 1)
    B = Q(d * (d + 4), 2 * (d - 1) * (d + 1))
    c = B * Q(d + 2, 3 * d)
    k = Q(d * d * (d + 4), 6 * (d - 1) * (d + 1) ** 2)
    g = Q(d * (d + 2) * (d + 4), (d - 1) * (d + 1) * (d + 3))
    return D, B, c, k, g


def mass_beta2(d):
    # Square the density integral before rounding. Enclose pi by alternating sums.
    def atan(z):
        a = sum((-1) ** j * z ** (2 * j + 1) / (2 * j + 1) for j in range(16))
        return a, a + z**33 / 33

    a, b = atan(Q(1, 5))
    c, e = atan(Q(1, 239))
    pi = (16 * a - 4 * e, 16 * b - 4 * c)
    assert Q(333, 106) < pi[0] <= pi[1] < Q(22, 7)
    val = Q(1) if d % 2 else Q(1, 2)
    for s in range(3 if d % 2 else 2, d, 2):
        val *= Q(s - 1, s)
    return (d * val**2, d * val**2) if d % 2 else tuple(d * (val * p) ** 2 for p in pi)


class RadialPrices:
    """Bound a single price on a radial grid using the mass at the right endpoint."""

    def __init__(self, d, n, m):
        assert (
            n > 0 and n & (n - 1) == 0 and m > 0 and m & (m - 1) == 0 and 5 <= d <= 64
        )
        self.d = d
        self.m = m
        self.D, self.B, self.c, self.k, self.g = dimension_constants(d)
        self.h = Q(1, d)
        self.dim = d * (d - 1) * (d + 4) // 6
        self.beta2 = mass_beta2(d)[1]
        self.beta = Interval(self.beta2).sqrt().upper
        self.dx = Q(8, n)
        edges = np.arange(n + 1) * float(self.dx)
        k = np.searchsorted(edges * edges, d, side="left")
        self.x = Interval(edges[:k], edges[1 : k + 1])
        self.w = self.weight(self.x).upper
        self.yedge = np.arange(m + 1) / m
        self.angles = {}

    def weight(self, x):
        base = 1 - x.sq() * self.h
        base = Interval(np.clip(base.lower, 0, 1), np.clip(base.upper, 0, 1))
        ans = power(base, (self.d - 3) // 2)
        if self.d % 2 == 0:
            ans = ans * base.sqrt()
        return ans

    def radials(self, x):
        h = self.h
        v = x.sq()
        ss = 1 - v * h
        s2 = Interval(np.clip(ss.lower, 0, 1), np.clip(ss.upper, 0, 1))
        s = s2.sqrt()
        return [
            Interval((1 + 4 * h) / (6 * (1 - h))).sqrt() * x * (v * (1 + 2 * h) - 3),
            Interval(self.B).sqrt() * s * (v * (1 + 2 * h) - 1),
            Interval(6 * self.c).sqrt() * x * s2,
            Interval(self.g).sqrt() * s * s2,
        ]

    def kernels(self, indices):
        pairs = [
            (None, Q(-3, 5)),
            (Q(-7, 10), Q(-3, 5)),
            (Q(-3, 5), Q(-1, 2)),
            (Q(-9, 20), Q(-2, 5)),
        ]
        for i in indices:
            self.angles[i] = np.empty_like(self.w)
        inner = Interval(self.yedge[:-1], self.yedge[1:])
        for start in range(0, len(self.w), 32):
            sl = slice(start, start + 32)
            x = Interval(self.x.lower[sl, None], self.x.upper[sl, None])
            y = x * inner
            G = self.radials(x)
            F = self.radials(y)
            w = self.weight(y)

            def side(i, j, a):
                if a is None:
                    # For a=-sqrt(B/gamma), g1-a*g3=sqrt(B)*(1+h)*x²*s.
                    def sx(z):
                        v = 1 - z.sq() * self.h
                        return Interval(
                            np.clip(v.lower, 0, 1), np.clip(v.upper, 0, 1)
                        ).sqrt()

                    coef = self.B * (1 + self.h) ** 2 / (1 - self.B / self.g)
                    return G[3] * F[3] + sx(x) * sx(y) * x.sq() * y.sq() * coef
                return G[i] * F[i] + (G[j] - G[i] * a) * (F[j] - F[i] * a) * (
                    1 / (1 - a * a)
                )

            ev = {a: side(3, 1, a).absupper() for a in {pairs[i][0] for i in indices}}
            od = {b: side(0, 2, b).absupper() for b in {pairs[i][1] for i in indices}}
            for i in indices:
                a, b = pairs[i]
                v = (Interval(np.maximum(ev[a], od[b])) * w).upper
                self.angles[i][sl] = (
                    Interval(nonnegative_sum_upper(v, axis=1)) * Q(1, self.m)
                ).upper

    def get(self, key, mtop):
        i, ep, tau = key
        if ep == -4:
            key = ("tilt", i)
            if key not in self.angles:
                tilt = {
                    29: (Q(-1, 4), Q(-1, 2), Q(0), Q(-3, 8)),
                    40: (Q(0), Q(-3, 5), Q(0), Q(-3, 4)),
                }
                a, b, u, v = tilt[i]
                crit = self.D / (self.B + self.g)
                inner = Interval(self.yedge[:-1], self.yedge[1:])
                assert 1 - crit * u * u > 0 and 1 - crit * v * v > 0

                def field(x):
                    G = self.radials(x)
                    ss = 1 - x.sq() * self.h
                    s = Interval(
                        np.clip(ss.lower, 0, 1), np.clip(ss.upper, 0, 1)
                    ).sqrt()
                    G[0] = (G[0] - x * u) * Interval(1 / (1 - crit * u * u)).sqrt()
                    G[1] = (G[1] - Interval(self.D).sqrt() * s * v) * Interval(
                        1 / (1 - crit * v * v)
                    ).sqrt()
                    return G

                ans = np.empty_like(self.w)
                for start in range(0, len(ans), 32):
                    sl = slice(start, start + 32)
                    x = Interval(self.x.lower[sl, None], self.x.upper[sl, None])
                    y = x * inner
                    G = field(x)
                    F = field(y)
                    even = G[3] * F[3] + (G[1] - G[3] * a) * (F[1] - F[3] * a) * (
                        1 / (1 - a * a)
                    )
                    odd = G[0] * F[0] + (G[2] - G[0] * b) * (F[2] - F[0] * b) * (
                        1 / (1 - b * b)
                    )
                    V = Interval(
                        np.maximum(even.absupper(), odd.absupper())
                    ) * self.weight(y)
                    ans[sl] = (
                        Interval(nonnegative_sum_upper(V.upper, axis=1)) * Q(1, self.m)
                    ).upper
                self.angles[key] = ans
            return self.angles[key], 0
        if ep == -2:
            assert tau == 0 and i == 0
            if "lead" not in self.angles:
                lead = np.empty_like(self.w)
                inner = Interval(self.yedge[:-1], self.yedge[1:])
                for start in range(0, len(self.w), 32):
                    sl = slice(start, start + 32)
                    x = Interval(self.x.lower[sl, None], self.x.upper[sl, None])
                    y = x * inner
                    X = self.radials(x)
                    Y = self.radials(y)
                    w = self.weight(y)
                    top = Interval(np.maximum((X[3] * Y[3]).upper, (X[2] * Y[2]).upper))
                    lead[sl] = (
                        Interval(nonnegative_sum_upper((top * w).upper, axis=1))
                        * Q(1, self.m)
                    ).upper
                self.angles["lead"] = lead
            h = self.h
            v = self.x.sq()
            base = 1 - v * h
            ss = Interval(np.clip(base.lower, 0, 1), np.clip(base.upper, 0, 1))
            b = Q(-4, 5)
            r1 = v * ss * ((self.d - 1) * self.B * (1 + h) ** 2 / (1 - self.B / self.g))
            r0 = (
                Interval((1 + 4 * h) / (6 * (1 - h))).sqrt() * (v * (1 + 2 * h) - 3)
                - Interval(6 * self.c).sqrt() * ss * b
            )
            return (
                Interval(self.angles["lead"])
                + (r1 + r0.sq() * (1 / (1 - b * b))) * (mtop / 2)
            ).upper, 0
        if i not in self.angles:
            self.kernels([i])
        angular = self.angles[i]
        if tau == 0:
            assert 0 <= ep <= 1
            return (Interval(angular) * ep).upper, (
                Interval(self.beta) * (Q(193, 200) * (1 - ep) / 2)
            ).upper
        assert (tau / self.dx).denominator == 1
        mask = self.x.lower < float(tau)
        if ep == -1:
            # Certified upper envelope in the far mass via the tangent of sqrt.
            # Max_{0<=t<=Nm} sqrt(2 a t)+(Nm-t)/(2 tau).
            a = Q.from_float(float(np.max(angular[mask])))
            nf = mtop * self.dim
            t = min(nf, 2 * a * tau * tau)
            s = (Interval(2 * a * t).sqrt() + Interval((nf - t) / (2 * tau))).upper
            return np.where(mask, angular, 0), np.where(mask, 0, s)
        assert ep > 0
        return np.where(mask, (Interval(angular) * (1 + ep)).upper, 0), np.where(
            mask, 0, (Interval(self.beta) * (Q(193, 200) * (1 + 1 / ep) / 2)).upper
        )

    def bound(self, mu, ua, ub, row):
        lo = self.D * ua
        hi = self.D * ub
        assert 0 <= lo <= hi <= self.D
        if row[0] == "p":
            return float(
                mu * self.beta2
                + (1 - mu) * (self.D - lo) ** 2
                - self.D**2
                + mu * self.k
            )
        _, i, ep, tau, z, multiplier = row
        p, s = self.get((i, ep, tau), hi)
        # Exact mass multiplier on (deficit,disagreement), allowing all real multiplier.
        T = (self.x.sq() * (z * self.c) + multiplier).lower

        def at(x):
            x = Interval(x)
            return np.maximum.reduce(
                [
                    np.zeros_like(T),
                    (-2 * x * Interval(T)).upper,
                    ((Interval(p) - Interval(T)) * x + s).upper,
                ]
            )

        cost = (
            Interval(
                nonnegative_sum_upper(
                    (
                        (Interval(at(self.x.lower)) + Interval(at(self.x.upper)))
                        * Interval(self.w)
                    ).upper
                )
            )
            * self.dx
            * Q(1, 2)
        ).upper
        vals = [
            m * m
            - 2 * (self.D - mu * z * self.B - mu * multiplier) * m
            + mu * self.k * (z - 1) ** 2
            for m in (lo, hi)
        ]
        return float((Interval(max(vals)) + Interval(cost) * (2 * mu)).upper)

    def local(self, mu, u, tau):
        # z(m)=1-Bm/k and the multiplier is gamma. Check p(x)<=gamma+z(m)c x².
        assert (tau / self.dx).denominator == 1
        M = self.D * u
        zlo = 1 - self.B * M / self.k
        if zlo <= 0:
            return False
        if 0 not in self.angles:
            self.kernels([0])
        p, s = self.get((0, Q(-1), tau), M)
        X = self.x
        outer = X.lower >= float(tau)
        inner = (X.lower >= 0.125) & (~outer)
        target = self.g + X.sq() * (zlo * self.c)
        if np.any(target.lower[inner] < p[inner]):
            return False
        if np.any((Interval(X.lower) * target).lower[outer] < s[outer]):
            return False
        # x<=1/8, y<=x. Even block <=gamma+(A/64)x².
        A = self.B * (1 + self.h) ** 2 / (1 - self.B / self.g)
        if A / 64 > zlo * self.c:
            return False
        # |g0|<=3A0*x, |g2|<=A2*x; b=-3/5.
        a0 = Interval((1 + 4 * self.h) / (6 * (1 - self.h))).sqrt()
        a2 = Interval(6 * self.c).sqrt()
        odd = 9 * a0.sq() + (a2 + 3 * a0 * Q(3, 5)).sq() * Q(25, 16)
        if (odd * Q(1, 64)).upper >= Interval(self.g).lower:
            return False
        # support bound: U<= -2(D-mu(B+g))m+(1-mu B²/k)m².
        linear = -2 * (self.D - mu * (self.B + self.g))
        quad = 1 - mu * self.B**2 / self.k
        return linear <= 0 and linear + max(quad, 0) * M <= 0


class AngularPrices(RadialPrices):
    """Integrate mixtures, retaining the angular coordinate for residual prices."""

    def __init__(self, d, n, M, na=32):
        super().__init__(d, n, M)
        assert na > 0 and na & (na - 1) == 0
        s = Interval(np.arange(na) / na, np.arange(1, na + 1) / na)
        self.s2 = s.sq()
        ss = 1 - self.s2
        ss = Interval(np.maximum(0, ss.lower), np.maximum(0, ss.upper))
        den = power(ss, (d - 4) // 2)
        if d % 2:
            den = den * ss.sqrt()
        rho = Interval(Q(d - 1) / mass_beta2(d - 1)[0]).sqrt()
        self.aw = (den * rho * Q(1, na)).upper
        self.angular_cache = {}

    def residual(self, i, mu):
        if (i, mu) in self.angular_cache:
            return self.angular_cache[i, mu]
        shift = [Q(0), Q(1, 2), Q(1)][i]
        h = self.h
        v = self.x.sq()
        ss = 1 - v * h
        ss = Interval(np.clip(ss.lower, 0, 1), np.clip(ss.upper, 0, 1))
        A0 = (1 + 4 * h) / (6 * (1 - h))
        A2 = 6 * self.c
        delta = 9 * A0 - A2
        den = 1 - mu * delta * shift**2
        assert delta > 0 and den > 0
        r0 = (v * (3 * A0 * (1 + 2 * h) - A2 * h) - (1 - shift) * delta).sq() * (
            1 / (delta * den)
        )
        r1 = (
            v * ss * (self.B * (1 + h) ** 2 * (self.d - 1) / (1 - self.B / self.g))
        ).upper
        risk = (Interval(r0.upper[:, None]) + Interval(r1[:, None]) * self.s2).upper
        self.angular_cache[i, mu] = risk
        return risk

    def local(self, mu, u, tau):
        if tau:
            return super().local(mu, u, tau)
        M = self.D * u
        z = 1 - self.B * M / self.k
        if z <= 0:
            return False
        if "lead" not in self.angles:
            self.get((0, Q(-2), Q(0)), M)
        risk = self.residual(2, mu)[:, -1]
        P = (Interval(self.angles["lead"]) + Interval(risk) * (M / 2)).upper
        target = self.g + self.x.sq() * (z * self.c)
        outer = self.x.lower >= 0.125
        if np.any(P[outer] > target.lower[outer]):
            return False
        h = self.h
        A0 = (1 + 4 * h) / (6 * (1 - h))
        A2 = 6 * self.c
        delta = 9 * A0 - A2
        b0 = (3 * A0 * (1 + 2 * h) - A2 * h) ** 2 / (delta * (1 - mu * delta))
        b1 = (self.d - 1) * self.B * (1 + h) ** 2 / (1 - self.B / self.g)
        if 6 * self.c / 64 > self.g or M * (b1 + b0 / 64) / 2 > z * self.c:
            return False
        lin = -2 * (self.D - mu * (self.B + self.g))
        quad = 1 - mu * self.B**2 / self.k
        return lin <= 0 and lin + max(quad, 0) * M <= 0

    def mixture_prices(self, mu, b, profiles):
        m = self.D * b
        assert sum(p[3] for p in profiles) == 1000000 and all(
            p[3] > 0 for p in profiles
        )
        P = Interval(0)
        S = Interval(0)
        for i, ep, t, numer in profiles:
            q = Q(numer, 1000000)
            if ep == -3:
                if "lead" not in self.angles:
                    self.get((0, Q(-2), Q(0)), m)
                p = (
                    Interval(self.angles["lead"][:, None])
                    + Interval(self.residual(i, mu)) * (m / 2)
                ).upper
                s = 0
            else:
                p, s = self.get((i, ep, t), m)
                p = np.broadcast_to(p, self.w.shape)[:, None]
                s = np.broadcast_to(s, self.w.shape)[:, None]
            P = P + Interval(p) * q
            S = S + Interval(s) * q
        return P.upper, S.upper

    def mixed(self, mu, a, b, z, multiplier, profiles):
        P, S = self.mixture_prices(mu, b, profiles)
        # If every price is independent of angle, use its exact total mass 1.
        aw = self.aw if P.shape[1] > 1 else np.ones(1)
        t = (self.x.sq() * (self.c * z)).lower[:, None]
        T = (Interval(t) + multiplier).lower

        def part(xx):
            x = Interval(xx[:, None])
            val = np.maximum(
                0,
                np.maximum(
                    (-2 * x * Interval(T)).upper,
                    ((Interval(P) - Interval(T)) * x + Interval(S)).upper,
                ),
            )
            return nonnegative_sum_upper((Interval(val) * Interval(aw)).upper, axis=1)

        cost = (
            Interval(
                nonnegative_sum_upper(
                    (
                        (Interval(part(self.x.lower)) + Interval(part(self.x.upper)))
                        * Interval(self.w)
                    ).upper
                )
            )
            * self.dx
            * Q(1, 2)
        ).upper
        base = max(
            m * m
            - 2 * (self.D - mu * z * self.B - mu * multiplier) * m
            + mu * self.k * (z - 1) ** 2
            for m in (self.D * a, self.D * b)
        )
        val = float((Interval(base) + Interval(cost) * (2 * mu)).upper)
        return val

    def row_bound(self, mu, a, b, row):
        if row[0] == "d":
            # 333/106 < pi. Directed upper endpoint for a nonpositive result.
            return up(
                float(
                    (1 - mu) * (self.D * (1 - a)) ** 2
                    - self.D**2
                    + mu * (self.k + self.beta2 * Q(80, 9) / Q(333, 106) ** 2)
                )
            )
        if row[0] == "m":
            _, z, multiplier, ps = row
            data = [(int(i), Q(ep), Q(t), int(w)) for i, ep, t, w in ps]
            return self.mixed(mu, a, b, Q(z), Q(multiplier), data)
        if row[0] == "p":
            return up(self.bound(mu, a, b, ("p",)))
        return self.bound(mu, a, b, (row[0], int(row[1]), *map(Q, row[2:])))


def check_circle():
    """Enclose all circle directions by a finite grid and a direction error."""
    n = 512
    c = Interval(0)
    for _ in range(7):
        c = ((1 + c) * Q(1, 2)).sqrt()  # cos(pi/256)
    ss = (1 - c.sq()).sqrt()
    X = [Interval(1)]
    Y = [Interval(0)]
    for j in range(n - 1):
        x, y = X[-1], Y[-1]
        X.append(x * c - y * ss)
        Y.append(y * c + x * ss)
    co = Interval([x.lower for x in X], [x.upper for x in X])
    theta = np.arange(n)
    top = 0.0
    den = np.arange(1, n + 1) * n
    for ai in range(0, 129, 2):
        for ph in range(0, 257, 4):
            ind = (3 * theta + ph) % n
            val = (
                Interval(2).sqrt()
                * (co * X[ai] + Interval(co.lower[ind], co.upper[ind]) * Y[ai])
            ).absupper()
            cumul = up(
                np.cumsum(np.sort(val)[::-1]) * (1 + 4 * n * np.finfo(float).eps)
                + 1e-280
            )
            score = (Interval(cumul).sq() * Interval(up(1.0 / den))).upper.max()
            top = max(top, score)
    # alpha spacing 2*2pi/n; phi spacing 4*2pi/n.
    # dot >=1-(da²+df²)/2 where da,df are maximum distances to a node.
    pi = Q(22, 7)
    da = 2 * pi / n
    df = 4 * pi / n
    dot = 1 - (da**2 + df**2) / 2
    # fixed grid norm: integral of convex hinge <= trapezoid plus
    # 2*lambda * h²/8 * sup |Y''|, lambda<=2, sup |Y''|<=sqrt(164)<13.
    err = 4 * 13 * (2 * pi / n) ** 2 / 8
    certified = (Q.from_float(top) + err) / dot**2
    assert certified < Q("0.964702") < Q(193, 200)
    print(f"D circle upper = {up(float(certified)):.17g} < 193/200", flush=True)
    return certified


def box(a, b):
    return Interval(iv(a).lower, iv(b).upper)


def inv(a):
    assert np.all(a.lower > 0)
    return Interval(
        np.nextafter(1 / a.upper, -np.inf), np.nextafter(1 / a.lower, np.inf)
    )


def positive(a):
    return Interval(np.maximum(0, a.lower), np.maximum(0, a.upper))


def positive_sum_upper(z, axis=None):
    assert np.min(z) >= 0
    n = z.size if axis is None else z.shape[axis]
    return np.nextafter(
        z.sum(axis=axis) * (1 + 4 * (n + 2) * 2.220446049250313e-16) + 1e-280, np.inf
    )


def scalar(h):
    D = 1 / (1 - h)
    B = (1 + 4 * h) / (2 * (1 - h * h))
    C = B * (1 + 2 * h) / 3
    return D, B, C


def norms(h):
    return (
        (1 + 4 * h) / (6 * (1 - h)),
        (1 + 4 * h) / (2 * (1 - h * h)),
        (1 + 2 * h) * (1 + 4 * h) / (1 - h * h),
        (1 + 2 * h) * (1 + 4 * h) / ((1 - h * h) * (1 + 3 * h)),
    )


def weight(x, h_low, h):
    # x >= 0; the left endpoint maximizes the density on this cell.
    xx = Interval(np.maximum(0, x.lower)).sq()
    if h_low == h and h_low and (1 / h_low).denominator == 1 and h_low >= Q(1, 16):
        d = int(1 / h_low)
        base = positive(1 - h_low * xx)
        v = base.sqrt() if d % 2 == 0 else Interval(1)
        for _ in range((d - 3) // 2):
            v = v * base
    else:
        X = xx * h_low
        z = Interval(np.minimum(1, np.maximum(0, X.lower)))
        b = iv(Q(1, 20))
        for j in range(19, 0, -1):
            b = b * z + Q(1, j)
        A = xx * b * ((1 - 3 * h) / 2)
        v = inv(1 + A * Q(1, 2**19))
        for _ in range(19):
            v = v.sq()
    return Interval(np.where((h_low * xx).lower >= 1, 0.0, np.minimum(1, v.upper)))


def funcs(x, h_low, h):
    n = [box(a, b).sqrt() for a, b in zip(norms(h_low), norms(h))]
    H = box(h_low, h)
    xx = x.sq()
    z = positive(1 - H * xx)
    s = z.sqrt()
    t = (1 + 2 * H) * xx
    return (n[0] * x * (t - 3), n[1] * s * (t - 1), n[2] * x * z, n[3] * s * z)


def grid(scale, n):
    assert n > 0 and n & (n - 1) == 0
    e = np.arange(n + 1, dtype=float) * (scale / n)
    return Interval(e[:-1], e[1:])


def check_c_block(raw):
    """Cover the initial radii, every intermediate chord, and the final anchor."""
    h_low, h = map(Q, raw["h"])
    mu = Q(raw["mu"])
    assert mu == Q(1, 2)
    assert 0 <= h_low <= h <= Q(1, 6)
    N, M = raw["mesh"]
    assert (N, M) in ((2048, 256), (4096, 512), (16384, 1024))
    dx = Q(8, N)
    x = grid(8, N)
    w = weight(x, h_low, h)
    n = int(np.flatnonzero(w.upper > 0)[-1]) + 1
    x = Interval(x.lower[:n], x.upper[:n])
    w = Interval(w.upper[:n])
    dxi = iv(dx)
    xl = Interval(x.lower)
    xr = Interval(x.upper)
    xx = x.sq()
    tail = h_low < Q(1, 64)
    assert not tail or h <= Q(1, 32)
    if tail:
        # The positive partial exponential series bounds exp(32 lambda) from below.
        lam = 1 - 3 * h
        exp_lower = sum((32 * lam) ** j / math.factorial(j) for j in range(33))
        assert 1 / (8 * lam * exp_lower) < Q(1, 10**6)
        assert 5000 * (64 / lam + 2 / lam**2) / exp_lower < Q(1, 10**6)
    beta = Interval(positive_sum_upper(w.upper)) * dxi + (Q(1, 10**6) if tail else 0)
    D, B, C = [box(a, b) for a, b in zip(scalar(h_low), scalar(h))]
    params = [tuple(map(Q, p)) for p in raw["profiles"].values()] + [
        tuple(map(Q, raw["profile"]))
    ]
    pairs = set((a, b) for a, b, c, cut, g in params if c)
    data = {p: np.empty(n) for p in pairs}
    s = grid(1, M)
    inner = C * xx
    for i in range(0, n, 24):
        sl = slice(i, i + 24)
        t = Interval(x.lower[sl, None], x.upper[sl, None])
        y = t * s
        ga = funcs(t, h_low, h)
        gb = funcs(y, h_low, h)
        wy = weight(y, h_low, h)

        def product(j, k, a):
            assert abs(a) < 1
            return (
                ga[j] * gb[j]
                + (ga[k] - ga[j] * a) * (gb[k] - gb[j] * a) * (1 / (1 - a * a))
            ).absupper()

        ev = {a: product(3, 1, a) for a, b in pairs}
        od = {b: product(0, 2, b) for a, b in pairs}
        for a, b in pairs:
            top = (Interval(np.maximum(ev[a], od[b])) * wy).upper
            data[a, b][sl] = (Interval(positive_sum_upper(top, 1)) * Q(1, M)).upper

    def profile(p):
        a, b, c, cut, g = p
        assert abs(a) < 1 and abs(b) < 1
        if cut:
            assert (
                0 < cut <= 8
                and (cut / dx).denominator == 1
                and c > 1
                and g == 1 + 1 / (c - 1)
            )
        else:
            assert 0 <= c <= 1 and g == 1 - c
        on = x.lower < float(cut) if cut else np.ones(n, bool)
        k = Interval(np.where(on, data[a, b], 0)) * c if c else Interval(np.zeros(n))
        sg = Interval((~on if cut else np.ones(n)).astype(float)) * beta * (g / 2)
        if tail:
            assert abs(a) <= Q(7, 10) and abs(b) <= Q(7, 10)
            assert (beta * (g / 16)).upper < (C * 64 - B).lower
        return k, sg, Q(1, 10**6) if (tail and not cut and c) else Q(0)

    P = params[-1]
    dag = Q(raw["anchor"])
    assert dag >= 1
    k, sg, _ = profile(P)
    a, b, c, cut, g = P
    assert cut or (g == 0 and not tail)
    far = Interval(np.zeros(n))
    if cut:
        far = Interval(
            np.where(
                x.lower >= float(cut),
                (beta * (g / 2) * inv(Interval(np.maximum(x.lower, float(cut))))).upper,
                0,
            )
        )
    margin = (inner + B * (dag - 1) - k - far).lower.min()
    room = (D - mu * B * dag).lower.item()
    assert margin > 0 and room > 0
    start = Q(raw["start"])
    assert 1 <= start <= dag
    scaled_k = (1 + 4 * box(h_low, h)) * inv(
        6 * (1 - box(h_low, h)) * (1 + box(h_low, h)).sq()
    )
    par = (
        mu * beta.sq() + (1 - mu) * (mu * B * start).sq() - D.sq() + mu * scaled_k
    ).upper.item()
    assert par < 0
    pool = {j: profile(tuple(map(Q, p))) for j, p in raw["profiles"].items()}
    prev = start
    worst = -math.inf
    for left, right, key in raw["cells"]:
        u, v = Q(left), Q(right)
        assert u == prev and u < v
        prev = v
        k, sg, qtail = pool[str(key)]
        res = k - Interval((inner + B * (u - 1)).lower)
        chords = positive(res * xl + sg) + positive(res * xr + sg)
        q = Interval(positive_sum_upper((w * chords).upper)) * dxi * Q(1, 2) + qtail
        ub = (2 * mu * q - (D - mu * B * box(u, v)).sq()).upper.item()
        assert ub < 0, (h_low, h, u, v, ub)
        worst = max(worst, ub)
    assert prev == dag
    mut = Q(float(D.lower)) / (Q(float(B.upper)) * dag)
    return dict(
        h=[str(h_low), str(h)],
        cells=len(raw["cells"]),
        mu_anchor_lb=mut,
        worst=worst,
    )


def validate_price(term, d):
    i, e, cut = term[:3]
    # Single-price rows encode indices as strings; mixture rows use JSON integers.
    assert type(i) is int or (isinstance(i, str) and i.isascii() and i.isdecimal())
    i = int(i)
    e, cut = Q(e), Q(cut)
    if e >= 0:
        assert i in range(4) and ((cut == 0 and e <= 1) or (cut > 0 and e > 0))
    elif e == -1:
        assert i in range(4) and cut > 0
    else:
        assert cut == 0
        assert (
            (e == -2 and i == 0)
            or (e == -3 and i in range(3) and d >= 9)
            or (e == -4 and i in (29, 40))
        )


def check_d_block(raw, d):
    assert raw["d"] == d
    mesh = (2048, 256, 32) if d <= 8 else (4096, 512, 64)
    assert tuple(raw["mesh"]) == mesh
    mu = Q(raw["mu"])
    D, B, _, _, gamma = dimension_constants(d)
    assert mu == D / (B + gamma)
    start, cut = map(Q, raw["local"])
    assert start == Q(1, (64, 128, 128, 256, 256, 64, 512)[d - 6])
    assert cut == Q((1, 1, "9/8", 1, "9/8", 0, 1)[d - 6])
    assert len(raw["cells"]) == (10, 14, 14, 12, 13, 11, 24)[d - 6]
    audit = AngularPrices(d, *mesh)
    assert audit.local(mu, start, cut), (d, "equatorial strip")
    largest = -math.inf
    for left, right, row in raw["cells"]:
        left, right = Q(left), Q(right)
        assert left == start < right <= 1
        if row[0] in ("p", "d"):
            assert len(row) == 1
        elif row[0] == "m":
            assert len(row) == 4 and row[3]
            for term in row[3]:
                assert len(term) == 4 and type(term[3]) is int and term[3] > 0
                validate_price(term, d)
        else:
            assert row[0] == "s" and len(row) == 6
            validate_price(row[1:4], d)
        if row[0] == "s" and Q(row[2]) == -3:
            result = audit.mixed(
                mu,
                left,
                right,
                Q(row[4]),
                Q(row[5]),
                [(int(row[1]), Q(row[2]), Q(row[3]), 1000000)],
            )
        else:
            result = audit.row_bound(mu, left, right, row)
        assert result < 0, (d, left, right, result)
        largest = max(largest, result)
        start = right
    assert start == 1
    print(
        f"D d={d} weight={mu} cells={len(raw['cells'])} strip=PASS largest_upper={largest:.17g}",
        flush=True,
    )
    return largest


def verify():
    assert np.finfo(np.float64).nmant == 52
    np.seterr(over="raise", invalid="raise", divide="raise")
    data = read_table("supplement/entradas-CD.json")
    expected = [(Q(i, 256), Q(i + 1, 256)) for i in range(16)] + [
        (Q(1, d), Q(1, d)) for d in range(6, 16)
    ]
    assert sorted(tuple(map(Q, b["h"])) for b in data["C"]) == sorted(expected)
    rows = []
    for block in data["C"]:
        record = check_c_block(block)
        rows.append(record)
        print(
            f"C h=[{','.join(record['h'])}] cells={record['cells']} largest_upper={record['worst']:.17g}",
            flush=True,
        )
    count = sum(r["cells"] for r in rows)
    largest = max(r["worst"] for r in rows)
    anchor = min(r["mu_anchor_lb"] for r in rows)
    assert (
        count == 931
        and Q(float(largest)) < Q("-0.0000079365")
        and anchor > Q(".50135559")
    )
    print(
        f"C blocks={len(rows)} cells={count} largest_upper={largest:.17g} minimum_anchor_lower={down(float(anchor)):.17g}",
        flush=True,
    )
    check_circle()
    assert len(data["D"]) == 7
    largest = max(check_d_block(b, d) for d, b in enumerate(data["D"], 6))
    count = sum(len(b["cells"]) for b in data["D"])
    assert count == 98 and Q(float(largest)) < Q("-0.00000052688")
    print(f"D strips=7 cells={count} largest_upper={largest:.17g}")
    print("PASS Appendices C and D")


if __name__ == "__main__":
    verify()
