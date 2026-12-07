#!/usr/bin/env python3
"""Independent check of the box certificate of Appendix E (K_G(4) >= 10000/6659), from the file and the text alone.

Usage:  python3 verify/check_boxes_E.py [supplement/caixas-E.json]      (needs numpy; a few seconds)

A. Structure, in exact integers: the roots are those of the table in Appendix E (Compact domain); every leaf lies
   in its root; the leaves of a root are pairwise disjoint and their volumes add up to the volume of the root.
   Together these two facts say that the leaves cover each root exactly. The counts of leaves and visited nodes
   are those stated in the text, and every stored bound is below S = 6659/10000.
B. The splitting rule stated in the text (largest weighted integer width, weights 143,100,100,100,100, ties to the
   first coordinate, cut at the floor of the midpoint, upper child first) is replayed from each root, using the list
   of leaves only to decide where to stop. It must meet every leaf, in the stored order, with the stated node count.
C. The 14 leaves closed by the tangent bound ('G') are checked in exact rational arithmetic: for any h > 0,
   h + C/h - r_-^2 + mu sigma^2 + max over the two ends of (k/h - lambda) Z is an upper bound for the square-root
   bound of the text, and it must be <= the stored bound and < S.
D. The 8837 leaves closed by the 32-vertex test ('V') are recomputed in binary64 floating point, with the 257-node
   trapezoid rule, the six error integers and the half-width correction of the text. This part is a CHECK, not a
   certificate: the certified values are the stored ones, obtained with the integer arithmetic described in the text.
   We require that our value never exceeds the stored one and that the gap stays below 1e-5.
"""
import hashlib, itertools, json, math, sys
from fractions import Fraction as Fr
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else 'supplement/caixas-E.json'
raw = open(path, 'rb').read()
print("sha256 of %s: %s" % (path, hashlib.sha256(raw).hexdigest()))
d = json.loads(raw.decode('utf-8'))
L = d['coordinate_denominator']; UD = d['upper_denominator']
MU, SG, S, B02 = Fr(d['mu']), Fr(d['sigma']), Fr(d['target']), Fr(d['b02'])
assert L == 2**22 and UD == 10**12 and MU == Fr(99, 200) and SG == Fr(-11, 40) and S == Fr(6659, 10000) and B02 == Fr(3, 25)
# the table of Appendix E (Compact domain) and the counts stated in Finite certificate
TA = [Fr(30,100), Fr(50,100), Fr(66,100), Fr(75,100), Fr(81,100), Fr(89,100), Fr(105,100)]
TB = [Fr(50,100), Fr(66,100), Fr(75,100), Fr(81,100), Fr(89,100), Fr(105,100), Fr(165,100)]
TV = [3, 4, 6, 7, 8, 8, 6]
TB13 = [Fr(16,100), Fr(24,100), Fr(30,100), Fr(34,100), Fr(36,100), Fr(36,100), Fr(30,100)]
T_NODES = [1059, 1771, 2411, 3409, 5755, 2379, 911]
T_LEAVES = [530, 886, 1206, 1705, 2878, 1190, 456]
fl = lambda q: q.numerator // q.denominator
ce = lambda q: -((-q.numerator) // q.denominator)
word = lambda ok: "PASS" if ok else "FAIL"

print("\n== A. Structure (exact integers) ==")
okA = True; tot_l = 0; tot_n = 0; maxup = 0
for s, sl in enumerate(d['slices']):
    lo, hi = sl['root']
    a, b = Fr(sl['r'][0]), Fr(sl['r'][1]); V = sl['V']; b13 = Fr(sl['b13'])
    table = (a == TA[s] and b == TB[s] and V == TV[s] and b13 == TB13[s])
    root = (lo == [fl(L*a), -L*V, -L*V, 0, 0] and hi == [ce(L*b), L*V, L*V, L*V, L*V])
    lv = sl['leaves']; n = len(lv)
    LO = np.array([x[0] for x in lv], dtype=np.int64); HI = np.array([x[1] for x in lv], dtype=np.int64)
    inside = bool(np.all(LO >= np.array(lo)) and np.all(HI <= np.array(hi)) and np.all(HI > LO))
    vol = sum(math.prod(int(HI[i, k] - LO[i, k]) for k in range(5)) for i in range(n))
    volr = math.prod(hi[k] - lo[k] for k in range(5))
    disjoint = True
    for i in range(n):
        sep = np.any((HI[i][None, :] <= LO) | (HI <= LO[i][None, :]), axis=1)
        sep[i] = True
        if not bool(np.all(sep)): disjoint = False; break
    ups = [x[3] for x in lv]; maxup = max(maxup, max(ups))
    okS = table and root and inside and disjoint and vol == volr and n == T_LEAVES[s] and sl['visited'] == T_NODES[s] \
          and sl['visited'] == 2*n - 1 and max(ups) < S*UD - 1
    okA = okA and okS; tot_l += n; tot_n += sl['visited']
    print("root %d  r in [%s, %s]  V=%d  b13=%s | table %s  corners %s  inside %s  disjoint %s  volume %s | leaves %d  nodes %d | largest stored %d | %s"
          % (s+1, a, b, V, b13, table, root, inside, disjoint, vol == volr, n, sl['visited'], max(ups), word(okS)))
chain = all(d['slices'][s]['root'][1][0] >= d['slices'][s+1]['root'][0][0] for s in range(6))
first = Fr(d['slices'][0]['root'][0][0], L) <= Fr(3, 10); last = Fr(d['slices'][6]['root'][1][0], L) >= Fr(165, 100)
print("roots chained in r: %s ; first starts at or below 0.30: %s ; last ends at or above 1.65: %s" % (chain, first, last))
print("total leaves %d ; total nodes %d ; largest stored bound %d (units of 1e-12) ; target %d" % (tot_l, tot_n, maxup, S*UD))
okA = okA and chain and first and last and tot_l == 8851 and tot_n == 17695 and maxup == 665899870639
print("A:", word(okA))

print("\n== B. Replay of the splitting rule ==")
WEIGHT = (143, 100, 100, 100, 100)
okB = True
for s, sl in enumerate(d['slices']):
    lv = sl['leaves']; idx = 0; vis = 0; err = None
    stack = [(tuple(sl['root'][0]), tuple(sl['root'][1]))]
    while stack:
        lo, hi = stack.pop(); vis += 1
        if idx >= len(lv): err = "boxes left after the last leaf"; break
        flo, fhi = tuple(lv[idx][0]), tuple(lv[idx][1])
        if (lo, hi) == (flo, fhi): idx += 1; continue
        if not (all(flo[k] >= lo[k] for k in range(5)) and all(fhi[k] <= hi[k] for k in range(5))):
            err = "leaf %d is not inside the current box" % idx; break
        w = [(hi[k] - lo[k]) * WEIGHT[k] for k in range(5)]
        k = max(range(5), key=lambda j: (w[j], -j))
        if hi[k] - lo[k] < 2: err = "box cannot be split"; break
        m = (lo[k] + hi[k]) // 2
        lower = (lo, hi[:k] + (m,) + hi[k+1:]); upper = (lo[:k] + (m,) + lo[k+1:], hi)
        stack.append(lower); stack.append(upper)        # the upper child is visited first
    okS = (err is None and idx == len(lv) and vis == sl['visited'])
    okB = okB and okS
    print("root %d: leaves met in order %d of %d ; nodes %d (file %d) ; %s%s" % (s+1, idx, len(lv), vis, sl['visited'], word(okS), "" if err is None else " - " + err))
print("B:", word(okB))

print("\n== C. Tangent leaves in exact rationals ==")
K = Fr(1448, 1000) * MU * MU
okC = True; nG = 0; worst = None
for s, sl in enumerate(d['slices']):
    lam = MU - max(B02, Fr(sl['b13']))
    for lo, hi, test, up in sl['leaves']:
        if test != 'G': continue
        nG += 1
        rm, rp = Fr(lo[0], L), Fr(hi[0], L)
        C = rp*rp + MU*MU*SG*SG
        zm = zp = Fr(0)
        for k in range(1, 5):
            l, u = Fr(lo[k], L), Fr(hi[k], L)
            zm += Fr(0) if l <= 0 <= u else min(l*l, u*u)
            zp += max(l*l, u*u)
        z = min(max(K/(lam*lam) - C/K, zm), zp)
        h = Fr(math.sqrt(float(C + K*z))).limit_denominator(10**12)    # any h > 0 gives a valid bound
        val = h + C/h - rm*rm + MU*SG*SG + max((K/h - lam)*zm, (K/h - lam)*zp)
        okC = okC and val <= Fr(up, UD) and val < S
        if worst is None or val > worst[0]: worst = (val, s+1, up)
print("tangent leaves: %d ; all exact values <= stored and < S: %s" % (nG, okC))
print("largest: exact value %.12f (root %d), stored %.12f, S = %.4f" % (float(worst[0]), worst[1], worst[2]/UD, float(S)))
okC = okC and nG == 14
print("C:", word(okC))

print("\n== D. Vertex leaves in floating point (a check, not a certificate) ==")
mu, sg, b02 = float(MU), float(SG), float(B02)
x = np.arange(257)/256.0
t = 2*x/(1+x*x); z = (1-x*x)/(1+x*x); W = 8*(1-x*x)**2/(math.pi*(1+x*x)**3)
U = 8*t**3 - 4*t
R = [U, 4*z*(6*t*t-1)/math.sqrt(15), 8*t*z*z/math.sqrt(5), 8*z**3/math.sqrt(35)]
om = np.full(257, 1/256.0); om[0] = om[-1] = 1/512.0
g0 = om*W*2*t; g1 = -om*W*mu*sg*U
G = [om*W*mu*Rj for Rj in R]
ER = np.array([54152, 20977, 76279, 65919, 49068, 27482])/2.0**30     # the six error integers of the text, scale 2^30
def Jup(r, v, b13):
    P = np.abs(r[:, None]*g0[None, :] + g1[None, :])
    Lm = v[:, 0:1]*G[0][None, :] + v[:, 2:3]*G[2][None, :]
    Mm = v[:, 1:2]*G[1][None, :] + v[:, 3:4]*G[3][None, :]
    I = (np.maximum(P, np.abs(Lm + Mm)) + np.maximum(P, np.abs(Lm - Mm))).sum(axis=1)
    err = ER[0]*np.abs(r) + ER[1] + (np.abs(v)*ER[2:][None, :]).sum(axis=1)
    return I + err - r*r + mu*sg*sg - mu*(v*v).sum(axis=1) + 2*b02*v[:, 0]*v[:, 2] + 2*b13*v[:, 1]*v[:, 3]
# control: at q = 0, r = 849/1000 the trapezoid sum, without the error terms, must differ from the closed form of the text
# exactly by the end-point term of the trapezoid rule, -(h^2/12) f'(0) for each of the two integrals, f'(0) = (8/pi)(4r + 8 mu sigma);
# with the error terms added it must lie above the closed form.
ctl = Jup(np.array([0.849]), np.zeros((1, 4)), 0.0)[0] - (ER[0]*0.849 + ER[1])
closed = (16*0.849/3 + 32*mu*sg/15)/math.pi - 0.849**2 + mu*sg*sg
em = -2*(1/256.0)**2/12*(8/math.pi)*(4*0.849 + 8*mu*sg)
k1 = abs((ctl - closed) - em) < 1e-7
k2 = (ctl + ER[0]*0.849 + ER[1]) >= closed
print("control: trapezoid minus closed form %.3e, predicted end-point term %.3e: %s ; with error terms above closed form: %s" % (ctl - closed, em, k1, k2))
if not (k1 and k2):
    print("CONTROL FAILED"); sys.exit(1)
corners = np.array(list(itertools.product([0, 1], repeat=5)), dtype=np.int64)
nV = 0; gmin = 1e9; gmax = -1e9; mine_max = -1e9; above = 0
for s, sl in enumerate(d['slices']):
    b13 = float(Fr(sl['b13']))
    lv = [x for x in sl['leaves'] if x[2] == 'V']
    LO = np.array([x[0] for x in lv], dtype=np.float64)/L; HI = np.array([x[1] for x in lv], dtype=np.float64)/L
    UP = np.array([x[3] for x in lv], dtype=np.float64)/UD
    mine = np.empty(len(lv))
    for i0 in range(0, len(lv), 400):
        lo, hi = LO[i0:i0+400], HI[i0:i0+400]; m = len(lo)
        pts = np.where(corners[None, :, :] == 1, hi[:, None, :], lo[:, None, :]).reshape(m*32, 5)
        val = Jup(pts[:, 0], pts[:, 1:], b13).reshape(m, 32).max(axis=1)
        hw = (hi - lo)/2
        mine[i0:i0+400] = val + hw[:, 0]**2 + mu*(hw[:, 1:]**2).sum(axis=1)
    gap = UP - mine
    nV += len(lv); gmin = min(gmin, gap.min()); gmax = max(gmax, gap.max()); mine_max = max(mine_max, mine.max()); above += int((gap < 0).sum())
    print("root %d: vertex leaves %d ; stored minus ours: min %+.3e, max %+.3e ; our largest value %.9f" % (s+1, len(lv), gap.min(), gap.max(), mine.max()))
okD = (above == 0 and gmax <= 1e-5 and mine_max < float(S))
print("vertex leaves: %d ; leaves where our value exceeds the stored one: %d ; gap min %+.3e, max %+.3e ; our largest value %.9f < %.4f: %s"
      % (nV, above, gmin, gmax, mine_max, float(S), mine_max < float(S)))
print("D:", word(okD))
print("\nSUMMARY: A %s  B %s  C %s  D %s" % tuple(word(o) for o in (okA, okB, okC, okD)))
sys.exit(0 if (okA and okB and okC and okD) else 1)
