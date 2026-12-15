#!/usr/bin/env python3
"""Check of R1: exact solution of population LeJEPA (d=1, identity predictor) for a one-bit world.

Tests the STATEMENT:
 (i)   closed form of population SIGReg of the two-atom embedding law, against mpmath quadrature
       of the defining integral  int |psi(t)-exp(-t^2/2)|^2 exp(-t^2/2) dt;
 (ii)  collapse regime  gamma >= 1 - sqrt(2)/4 : global minimiser of the loss is (m,h)=(0,0);
 (iii) non-collapsed regime: global minimisers are (0,+-hhat) with hhat from the root of
       x^8 - 2^(-3/2) x = gamma ; pure-SIGReg case hhat^2 = (6/7) ln 2 and the minimum value;
 (iv)  hhat^2 strictly decreasing in gamma and <= (6/7) ln 2;
 by brute-force grid search + local optimisation over ALL encoders (m,h), with random (p, lambda).
"""
import sys, math, random
import numpy as np
from scipy.optimize import minimize, brentq
import mpmath as mp

random.seed(12345)
np.random.seed(12345)
ok = True
def fail(msg):
    global ok
    ok = False
    print("FAIL:", msg)

S2PI = math.sqrt(2 * math.pi)
GC = 1 - math.sqrt(2) / 4            # gamma_c
XS = 2 ** (-3 / 14)                  # x*
QS = 6 / 7 * math.log(2)             # (h*)^2

def Sig(m, h):
    return (0.5 + 1 / math.sqrt(3) + 0.5 * np.exp(-2 * h * h)
            - (np.exp(-(m + h) ** 2 / 4) + np.exp(-(m - h) ** 2 / 4)) / math.sqrt(2))

def sigreg_closed(m, h):
    return S2PI * Sig(m, h)

def sigreg_quad(m, h):
    mp.mp.dps = 30
    def integrand(t):
        psi = mp.e ** (1j * t * m) * mp.cos(t * h)       # E exp(i t z), z = m +- h w.p. 1/2
        return abs(psi - mp.e ** (-t * t / 2)) ** 2 * mp.e ** (-t * t / 2)
    pts = [-40, -20, -10, -5, -2, 0, 2, 5, 10, 20, 40]
    return float(mp.quad(integrand, pts))

def loss(p, lam, m, h):
    return (1 - lam) * 4 * p * h * h + lam * sigreg_closed(m, h)

def predicted(p, lam):
    """returns (hhat, min loss) from the theorem"""
    gamma = 4 * p * (1 - lam) / (lam * S2PI)
    if gamma >= GC:
        return 0.0, loss(p, lam, 0.0, 0.0), gamma
    xh = brentq(lambda x: x ** 8 - 2 ** (-1.5) * x - gamma, XS, 1.0, xtol=1e-15, rtol=1e-15)
    hh = 2 * math.sqrt(max(0.0, -math.log(xh)))
    return hh, loss(p, lam, 0.0, hh), gamma

# ---------- (i) closed form vs quadrature of the defining integral ----------
cases = [(0, 0), (0, math.sqrt(QS)), (0.3, 0.9), (-1.7, 2.4), (5.0, 0.0), (2.0, 2.0), (0.0, 6.0)]
cases += [(random.uniform(-4, 4), random.uniform(-4, 4)) for _ in range(12)]
for (m, h) in cases:
    a, b = sigreg_closed(m, h), sigreg_quad(m, h)
    if abs(a - b) > 1e-9:
        fail(f"closed form vs quadrature at m={m}, h={h}: {a} vs {b}")

# prediction term: E (z - z')^2 = 4 p h^2  (exact enumeration of the 4 joint states)
for _ in range(20):
    p, m, h = random.random(), random.uniform(-3, 3), random.uniform(-3, 3)
    e = {1: m + h, -1: m - h}
    val = sum(0.5 * (p if s != s2 else 1 - p) * (e[s] - e[s2]) ** 2 for s in (1, -1) for s2 in (1, -1))
    if abs(val - 4 * p * h * h) > 1e-12:
        fail("prediction term")

# ---------- pure SIGReg: h*^2 = (6/7) ln 2, min value ----------
vmin = S2PI * (0.5 + 1 / math.sqrt(3) - 7 / 8 * 2 ** (2 / 7))
if abs(sigreg_closed(0, math.sqrt(QS)) - vmin) > 1e-13:
    fail("pure SIGReg minimum value formula")
if not (0.0268 < vmin < 0.0269):
    fail("pure SIGReg minimum numeric value")

# ---------- (ii),(iii) brute force over all encoders (m,h) ----------
mg = np.linspace(-6, 6, 241)
hg = np.linspace(-6, 6, 241)
M, H = np.meshgrid(mg, hg, indexing="ij")

def brute(p, lam):
    L = (1 - lam) * 4 * p * H * H + lam * S2PI * Sig(M, H)
    best = (float("inf"), None)
    idx = np.argsort(L, axis=None)[:6]
    starts = [(M.flat[i], H.flat[i]) for i in idx] + [(0.0, 0.0), (0.0, 0.5), (1.0, 1.0), (0.0, -0.8)]
    for (m0, h0) in starts:
        r = minimize(lambda v: loss(p, lam, v[0], v[1]), [m0, h0], method="Nelder-Mead",
                     options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 4000})
        if r.fun < best[0]:
            best = (r.fun, r.x)
    return best, float(L.min())

params = [(0.0, 1.0), (0.5, 1.0), (0.3, 0.999), (0.5, 0.5), (1.0, 0.2), (0.05, 0.3), (0.01, 0.9),
          (0.2, 0.33), (1.0, 0.99)]
# exactly at the threshold and just on either side
for p in (0.1, 0.5):
    lam_c = 4 * p / (4 * p + S2PI * GC)
    params += [(p, lam_c), (p, lam_c * 0.98), (p, min(1.0, lam_c * 1.02))]
params += [(random.random(), random.uniform(0.02, 1.0)) for _ in range(25)]

for (p, lam) in params:
    hh, Lpred, gamma = predicted(p, lam)
    (Lb, xb), Lgrid = brute(p, lam)
    # no encoder beats the predicted minimum
    if Lb < Lpred - 1e-10 or Lgrid < Lpred - 1e-10:
        fail(f"found encoder below predicted minimum: p={p}, lam={lam}: {Lb} / {Lgrid} < {Lpred}")
    # and the numerical optimiser attains it
    if Lb > Lpred + 1e-8:
        fail(f"optimiser did not reach predicted minimum: p={p}, lam={lam}: {Lb} > {Lpred}")
    # location of the minimiser (skip location test when curvature is degenerate at threshold)
    if abs(gamma - GC) > 1e-3:
        if abs(xb[0]) > 2e-3 or abs(abs(xb[1]) - hh) > 2e-3:
            fail(f"minimiser location: p={p}, lam={lam}: got {xb}, predicted (0, +-{hh})")
    # collapse iff gamma >= gamma_c  <=>  lam <= 4p/(4p + sqrt(2pi) - sqrt(pi)/2)
    kappa = S2PI - math.sqrt(math.pi) / 2
    if lam < 1 or p > 0:
        thr = 4 * p / (4 * p + kappa)
        if (gamma >= GC) != (lam <= thr + 1e-15):
            fail("threshold formula in lambda")

# random encoders never beat the predicted minimum (direct test of global optimality)
for _ in range(20000):
    p, lam = random.random(), random.uniform(0.01, 1.0)
    m, h = random.gauss(0, 2), random.gauss(0, 2)
    _, Lpred, _ = predicted(p, lam)
    if loss(p, lam, m, h) < Lpred - 1e-11:
        fail(f"random encoder beats minimum p={p} lam={lam} m={m} h={h}")
        break

# ---------- (iv) monotone shrinkage ----------
gs = np.linspace(0, GC, 400)
prev = None
for g in gs[:-1]:
    xh = brentq(lambda x: x ** 8 - 2 ** (-1.5) * x - g, XS, 1.0, xtol=1e-15, rtol=1e-15)
    q = -4 * math.log(xh)
    if q > QS + 1e-12:
        fail("variance exceeds (6/7) ln 2")
    if prev is not None and not (q < prev):
        fail("variance not strictly decreasing in gamma")
    prev = q

# ---------- lemma checks used in the proof (extra, not a substitute for the above) ----------
for _ in range(20000):
    m, h = random.uniform(-8, 8), random.uniform(-8, 8)
    s = math.exp(-(m + h) ** 2 / 4) + math.exp(-(m - h) ** 2 / 4)
    if h * h <= 2 and s > 2 * math.exp(-h * h / 4) + 1e-13:
        fail("Lemma A")
    if h * h >= 2 and s > 2 * math.exp(-0.5) + 1e-13:
        fail("Lemma B")

if ok:
    print("CHECK PASS")
    sys.exit(0)
print("CHECK FAIL")
sys.exit(1)
