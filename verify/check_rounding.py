#!/usr/bin/env python3
"""Check the closed-form lower bounds of Theorems 2 and 3 and the direction of every rounding in the table of Section 0.

Python standard library only (fractions). pi is enclosed by Machin's formula with an explicit remainder,
so every comparison below is exact: a printed lower bound must be <= the true value, and must equal the
value rounded DOWN to six decimals.

    1/H_d(mu_*(d)) = 3 (d-1)^2 (d+1) (3d+7) / (4 rho_d^2 d (d+2) (2d+3))     (Theorem 2, 3 <= d <= 12)
    1/H_d(1/2)     = 12 (d^2-1)^2 / (rho_d^2 d (11 d^2 + 21 d + 16))           (Theorem 3, d >= 6)
    rho_3 = 1, rho_4 = 4/pi, rho_{d+2} = d rho_d / (d-1).
"""
from fractions import Fraction as F

def arctan_inv(n, terms):
    # arctan(1/n) = sum (-1)^k / ((2k+1) n^(2k+1)); alternating with decreasing terms
    s = F(0)
    for k in range(terms):
        s += F((-1) ** k, (2 * k + 1) * n ** (2 * k + 1))
    nxt = F(1, (2 * terms + 1) * n ** (2 * terms + 1))
    return (s, s + nxt) if terms % 2 == 0 else (s - nxt, s)

def pi_enclosure(terms=40):
    a_lo, a_hi = arctan_inv(5, terms)
    b_lo, b_hi = arctan_inv(239, terms)
    return 16 * a_lo - 4 * b_hi, 16 * a_hi - 4 * b_lo        # pi = 16 arctan(1/5) - 4 arctan(1/239)

PI_LO, PI_HI = pi_enclosure()
assert PI_LO < PI_HI and PI_HI - PI_LO < F(1, 10 ** 50)

def rho2(d):
    """rho_d^2 as (rational coefficient, power of pi), i.e. rho_d^2 = c * pi^k with k in {0, -2}."""
    if d % 2 == 1:
        r, dd = F(1), 3
    else:
        r, dd = F(4), 4                      # rho_4 = 4/pi: carry the 1/pi separately
    while dd < d:
        r = r * dd / (dd - 1)
        dd += 2
    return (r * r, 0) if d % 2 == 1 else (r * r, -2)

def enclose(coef, k):
    """Interval for coef * pi^k, with coef > 0."""
    if k == 0:
        return coef, coef
    if k == 2:
        return coef * PI_LO ** 2, coef * PI_HI ** 2
    raise ValueError(k)

def theorem2(d):
    c, k = rho2(d)
    num = F(3 * (d - 1) ** 2 * (d + 1) * (3 * d + 7), 4 * d * (d + 2) * (2 * d + 3))
    return enclose(num / c, -k)              # value = num / rho^2 = (num/c) * pi^(-k)

def theorem3(d):
    c, k = rho2(d)
    num = F(12 * (d * d - 1) ** 2, d * (11 * d * d + 21 * d + 16))
    return enclose(num / c, -k)

def floor6(q):
    return F((q.numerator * 10 ** 6) // q.denominator, 10 ** 6)

TABLE2 = {3: "1.422222", 4: "1.498315", 5: "1.547252", 6: "1.581281", 7: "1.606274", 8: "1.625390",
          9: "1.640474", 10: "1.652675", 11: "1.662743", 12: "1.671191"}
TABLE3 = {24: "1.682926", 32: "1.690844", 64: "1.702422"}
ok = True
print("d    printed      exact value lies in                              printed is the floor   printed <= value")
for d, s in sorted(TABLE2.items()):
    lo, hi = theorem2(d)
    p = F(s)
    f_ok = floor6(lo) == floor6(hi) == p
    print("%-4d %s  [%.15f, %.15f]  %-20s %s" % (d, s, float(lo), float(hi), f_ok, p <= lo))
    ok &= f_ok and p <= lo
print("half weight (Theorem 3):")
for d, s in sorted(TABLE3.items()):
    lo, hi = theorem3(d)
    p = F(s)
    f_ok = floor6(lo) == floor6(hi) == p
    print("%-4d %s  [%.15f, %.15f]  %-20s %s" % (d, s, float(lo), float(hi), f_ok, p <= lo))
    ok &= f_ok and p <= lo
lo16, _ = theorem3(16); lo12, _ = theorem2(12)
print("d = 16: 1/H_16(1/2) >= %s (rounded down), below the d = 12 value; the table uses monotonicity in d: %s" % (floor6(lo16), lo16 < lo12))
c1 = 6 * PI_LO / 11 > F("1.713595")
c2 = F(10000, 6659) > F("1.501726") and floor6(F(10000, 6659)) == F("1.501726")
print("6 pi/11 > 1.713595: %s ;  10000/6659 > 1.501726 (and 1.501726 is its floor): %s" % (c1, c2))
ok &= c1 and c2
print("ALL CHECKS PASS" if ok else "SOME CHECK FAILED")
raise SystemExit(0 if ok else 1)
