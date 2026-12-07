"""Recompute every rational leaf bound and verify the full cover in Appendix E.
Standard library only. All certificate arithmetic uses integers or fractions.
Measured full run: 12.270 s on AMD Ryzen 5 5600H / Windows 11 x86-64.
"""

import argparse
import json
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import ceil, floor, isqrt
from pathlib import Path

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


M = F(99, 200)
SIGMA = F(-11, 40)
B02 = F(3, 25)
TARGET = F(6659, 10000)
N = 256
D = 2**22
S = 2**30
DECIMAL_SCALE = 10**12


def sqrt_iv(q, bits=120):
    n = isqrt((q.numerator << (2 * bits)) // q.denominator)
    low, h = F(n, 2**bits), F(n + 1, 2**bits)
    assert 0 <= low and low * low <= q < h * h
    return low, h


def atan_iv(k):
    n = 32
    lo = sum((F((-1) ** i, (2 * i + 1) * k ** (2 * i + 1)) for i in range(n)), F(0))
    return lo, lo + F(1, (2 * n + 1) * k ** (2 * n + 1))


def pi_iv():
    a, b = atan_iv(5)
    c, d = atan_iv(239)
    return 16 * a - 4 * d, 16 * b - 4 * c


def times(p, q):
    ends = [a * b for a in p for b in q]
    return min(ends), max(ends)


def horner(co, iv):
    a = b = 0
    for c in co:
        a, b = times((a, b), iv)
        a += c
        b += c
    return a, b


# Polynomial coefficients here run from constant term to highest power.
def add(*polys):
    out = [0] * max(map(len, polys))
    for p in polys:
        for j, v in enumerate(p):
            out[j] += v
    return out


def scale(p, factor):
    return [factor * v for v in p]


def mul(p, q):
    out = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            out[i + j] += a * b
    return out


def derivative_numerator(p, m):
    # The derivative of P/(1+x^2)^m has denominator (1+x^2)^(m+1).
    derivative = [i * p[i] for i in range(1, len(p))]
    return add(mul([1, 0, 1], derivative), scale([0] + p, -2 * m))


def quadrature():
    """Construct the six trapezoidal fields and twice their integrated errors."""
    q = [1, 0, 1]
    t = [0, 2]
    z = [1, 0, -1]
    q2 = mul(q, q)
    t2 = mul(t, t)
    z2 = mul(z, z)
    cubic = add(scale(mul(t2, t), 8), scale(mul(t, q2), -4))
    fields = [
        scale(mul(t, q2), 2),
        scale(cubic, -M * SIGMA),
        scale(cubic, M),
        scale(mul(z, add(scale(t2, 6), scale(q2, -1))), 4 * M),
        scale(mul(t, z2), 8 * M),
        scale(mul(z, z2), 8 * M),
    ]
    pi_low, pi_high = pi_iv()
    nodes = [[] for _ in range(N + 1)]
    errors = []
    for field, radicand in zip(fields, (1, 1, 1, 15, 5, 35)):
        p = scale(mul(z2, field), 8)
        second = derivative_numerator(derivative_numerator(p, 6), 7)[::-1]
        root_low, root_high = sqrt_iv(F(radicand)) if radicand != 1 else (1, 1)
        factor = (1 / (pi_high * root_high), 1 / (pi_low * root_low))
        error = F(0)
        for j, node in enumerate(nodes):
            x = F(j, N)
            val = horner(p[::-1], (x, x))[0] / (1 + x * x) ** 6
            val /= N * (2 if j in (0, N) else 1)
            a, b = times((val, val), factor)
            lower, upper = floor(a * S), ceil(b * S)
            node.extend((lower, upper - lower))
            if j < N:
                a, b = horner(second, (x, x + F(1, N)))
                error += max(abs(a), abs(b)) * factor[1] / ((1 + x * x) ** 8 * 6 * N**3)
        errors.append(ceil(error * S))
    assert errors == [54152, 20977, 76279, 65919, 49068, 27482]
    print(
        "Twice the interpolation errors, rounded up at scale",
        S,
        ":",
        *errors,
        flush=True,
    )
    return nodes, errors


def vertex_checker():
    nodes, errors = quadrature()

    @lru_cache(maxsize=65536)
    def integral(r, v0, v1, v2, v3):
        total = 0
        ar, av0, av1, av2, av3 = abs(r), abs(v0), abs(v1), abs(v2), abs(v3)
        for a, da, b, db, c, dc, e, de, f, df, g, dg in nodes:
            field = abs(a * r + b * D) + da * ar + db * D
            even = c * v0 + f * v2
            odd = e * v1 + g * v3
            radius = dc * av0 + de * av1 + df * av2 + dg * av3
            total += max(field, abs(even + odd) + radius) + max(
                field, abs(even - odd) + radius
            )
        total += sum(a * b for a, b in zip(errors, (ar, D, av0, av1, av2, av3)))
        return F(total, S * D)

    @lru_cache(maxsize=65536)
    def corner(p, b13):
        r, v0, v1, v2, v3 = p
        penalty = (
            -r * r
            - M * (v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3)
            + 2 * B02 * v0 * v2
            + 2 * b13 * v1 * v3
        )
        return integral(*p) + penalty / D**2 + M * SIGMA**2

    def bound(lo, hi, b13):
        value = max(corner(p, b13) for p in product(*zip(lo, hi)))
        correction = sum(
            w * (h - low) ** 2 for w, low, h in zip((1, M, M, M, M), lo, hi)
        ) / (4 * D**2)
        return value + correction

    return bound


def tangent_bound(lo, hi, b13):
    # For any positive rational h, 2 sqrt(u) <= h + u/h. The result is affine in Z.
    zlo = sum(
        F(min(a * a, b * b) if a * b > 0 else 0, D**2) for a, b in zip(lo[1:], hi[1:])
    )
    zhi = sum(F(max(a * a, b * b), D**2) for a, b in zip(lo[1:], hi[1:]))
    k = F(1448, 1000) * M**2
    lam = M - max(B02, b13)
    c = F(hi[0], D) ** 2 + (M * SIGMA) ** 2
    z = max(zlo, min(zhi, k / lam**2 - c / k))
    h = sqrt_iv(c + k * z)[1]
    return (
        h
        + c / h
        - F(lo[0], D) ** 2
        + M * SIGMA**2
        + max((k / h - lam) * u for u in (zlo, zhi))
    )


def check_roots(banks):
    """Check the seven closed roots and the analytic estimates outside them."""
    cuts = list(map(F, (".30", ".50", ".66", ".75", ".81", ".89", "1.05", "1.65")))
    for i, V in enumerate([3, 4, 6, 7, 8, 8, 6]):
        a, b = cuts[i : i + 2]
        low = floor(a * D)
        h = ceil(b * D)
        bank = banks[i]
        assert bank["V"] == V
        assert (
            bank["root"]
            == [[low, -V * D, -V * D, 0, 0], [h, V * D, V * D, V * D, V * D]]
            and F(bank["r"][0]) == a
            and F(bank["r"][1]) == b
        )
        w = F([16, 24, 30, 34, 36, 36, 30][i], 100)
        assert F(bank["b13"]) == w
        k = F(1448, 1000) * M * M
        lam = M - max(B02, w)
        S2 = F(h, D) ** 2 + (M * SIGMA) ** 2 + k * V * V
        zlo, zhi = sqrt_iv(S2)
        assert (
            k / zlo < lam
            and 2 * zhi - F(low, D) ** 2 + M * SIGMA**2 - lam * V**2 < TARGET
        )
        assert len(bank["leaves"]) * 2 - 1 == bank["visited"]
    assert M * (1 + 2 * SIGMA**2) + (1 / M - 1) * cuts[0] ** 2 < F(".662")
    assert 2 * sqrt_iv(cuts[-1] ** 2 + (M * SIGMA) ** 2)[1] - cuts[
        -1
    ] ** 2 + M * SIGMA**2 < F(".627")


def visit(bank, vertex):
    """Consume leaves in traversal order; every split must exhaust both children."""
    bounds = bank["leaves"]
    assert bounds and len(bounds) * 2 - 1 == bank["visited"]
    remaining = [bank["root"]]
    cursor = visited = 0
    largest = None
    methods = Counter()
    b13 = F(bank["b13"])
    while remaining:
        lo, hi = remaining.pop()
        visited += 1
        assert visited <= bank["visited"] and cursor < len(bounds), "Incomplete tree"
        a, b, tag, num = bounds[cursor]
        if [lo, hi] != [a, b]:
            # Integer midpoint, first coordinate on ties. Pop the upper child first.
            axis = max(
                range(5), key=lambda j: (143 if j == 0 else 100) * (hi[j] - lo[j])
            )
            mid = (lo[axis] + hi[axis]) // 2
            assert lo[axis] < mid < hi[axis], "Tree does not match the declared leaves"
            lower_top = hi.copy()
            upper_base = lo.copy()
            lower_top[axis] = upper_base[axis] = mid
            remaining.extend(((lo, lower_top), (upper_base, hi)))
            continue
        assert all(type(v) is int for v in a + b) and type(num) is int
        assert tag in ("G", "V")
        value = tangent_bound(lo, hi, b13) if tag == "G" else vertex(lo, hi, b13)
        stored = F(num, DECIMAL_SCALE)
        assert value <= stored < TARGET, (cursor + 1, tag, value, stored)
        largest = value if largest is None else max(largest, value)
        methods[tag] += 1
        cursor += 1
    assert cursor == len(bounds) and visited == bank["visited"]
    return largest, methods, visited


def decimal_up(value):
    n = ceil(value * DECIMAL_SCALE)
    return f"{n // DECIMAL_SCALE}.{n % DECIMAL_SCALE:012d}"


def verify():
    data = read_table("supplement/caixas-E.json")
    assert data["format"] == "E-T1-v1"
    assert data["coordinates"] == ["r", "v0", "v1", "v2", "v3"]
    assert data["leaf_fields"] == ["lo", "hi", "method", "upper_numerator"]
    assert data["order"] == "depth first, upper child first"
    assert (data["coordinate_denominator"], data["upper_denominator"]) == (
        D,
        DECIMAL_SCALE,
    )
    assert tuple(F(data[k]) for k in ("target", "mu", "sigma", "b02")) == (
        TARGET,
        M,
        SIGMA,
        B02,
    )
    banks = data["slices"]
    counts = [530, 886, 1206, 1705, 2878, 1190, 456]
    assert [len(b["leaves"]) for b in banks] == counts
    check_roots(banks)
    vertex = vertex_checker()
    maxima = []
    methods = Counter()
    visits = 0
    for i, bank in enumerate(banks, 1):
        value, kinds, n = visit(bank, vertex)
        visits += n
        maxima.append(value)
        methods.update(kinds)
        print(
            f"slice={i} nodes={n} leaves={sum(kinds.values())} upper_rounded_up={decimal_up(value)}",
            flush=True,
        )
    upper = max(maxima)
    archived = max(
        F(row[-1], DECIMAL_SCALE) for bank in banks for row in bank["leaves"]
    )
    print(
        f"nodes={visits} leaves={sum(counts)} tangent={methods['G']} vertex={methods['V']}"
    )
    print(
        f"largest_recomputed={upper} upper_rounded_up={decimal_up(upper)} largest_archived={decimal_up(archived)} target={TARGET}"
    )
    print("PASS Appendix E")


if __name__ == "__main__":
    verify()
