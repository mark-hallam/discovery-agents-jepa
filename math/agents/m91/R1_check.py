#!/usr/bin/env python3
"""Check of R1: exact phase diagram of scalar population LeJEPA on a binary latent.

Tests the STATEMENT:
  (T1) closed form of the population Epps-Pulley/SIGReg value S(p,q) against direct
       numerical integration of  int |psi(t)-exp(-t^2/2)|^2 exp(-t^2/2) dt ;
  (T2) the global minimiser of L(p,q) = (1-lam)*eps*(p-q)^2 + lam*S(p,q), found by brute-force
       grid search plus local refinement over (p,q), against the theorem:
         tau = 4(1-lam)eps/(lam sqrt(pi));
         tau >= sqrt2-1/2  -> unique minimiser (0,0);
         tau <  sqrt2-1/2  -> minimisers (a,-a),(-a,a), a^2 = x*, tau e^{2x}+e^{7x/4}/2 = sqrt2;
  (T3) pure SIGReg (lam=1) and noiseless views (eps=0): Var(z) = (6/7) ln 2, closed-form minimum;
  (T4) Var(z) <= (6/7) ln 2 < 1 on every instance, edge cases at and around the threshold;
  (T5) a Monte Carlo sanity check of S on a large sample (V-statistic with bias correction).
"""
import sys, math
import numpy as np
from scipy import integrate, optimize

_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
SQ2, SQPI = math.sqrt(2.0), math.sqrt(math.pi)
X0 = 6.0 / 7.0 * math.log(2.0)
ok = True

def fail(msg):
    global ok
    ok = False
    print("FAIL:", msg)

def S_closed(p, q):
    d = p - q
    return (math.sqrt(2 * math.pi) * 0.5 * (1 + np.exp(-d * d / 2))
            - SQPI * (np.exp(-p * p / 4) + np.exp(-q * q / 4)) + math.sqrt(2 * math.pi / 3))

def S_numeric(p, q):
    def integrand(t):
        re = 0.5 * (math.cos(t * p) + math.cos(t * q)) - math.exp(-t * t / 2)
        im = 0.5 * (math.sin(t * p) + math.sin(t * q))
        return (re * re + im * im) * math.exp(-t * t / 2)
    val, _ = integrate.quad(integrand, -12, 12, limit=400, epsabs=1e-13, epsrel=1e-13)
    return val

def L(p, q, lam, eps):
    return (1 - lam) * eps * (p - q) ** 2 + lam * S_closed(p, q)

def xstar(tau):
    if tau >= SQ2 - 0.5:
        return 0.0
    f = lambda x: tau * math.exp(2 * x) + 0.5 * math.exp(1.75 * x) - SQ2
    if tau == 0.0:
        return X0
    return optimize.brentq(f, 0.0, X0, xtol=1e-15, rtol=1e-15)

rng = np.random.default_rng(12345)

# ---- T1: closed form vs quadrature
for _ in range(60):
    p, q = rng.uniform(-6, 6, size=2)
    a, b = S_closed(p, q), S_numeric(p, q)
    if abs(a - b) > 1e-9:
        fail(f"T1 closed form mismatch p={p} q={q}: {a} vs {b}")
for (p, q) in [(0, 0), (1, 1), (3, -3), (0, 10), (math.sqrt(X0), -math.sqrt(X0))]:
    if abs(S_closed(p, q) - S_numeric(p, q)) > 1e-9:
        fail(f"T1 edge mismatch {(p, q)}")

# ---- T2/T4: global minimiser by brute force
grid = np.linspace(-8, 8, 641)
P, Q = np.meshgrid(grid, grid, indexing="ij")

def brute_min(lam, eps):
    V = (1 - lam) * eps * (P - Q) ** 2 + lam * S_closed(P, Q)
    # collect several best grid cells, refine each locally
    idx = np.argsort(V, axis=None)[:40]
    best = None
    for k in idx:
        i, j = np.unravel_index(k, V.shape)
        r = optimize.minimize(lambda v: L(v[0], v[1], lam, eps), [P[i, j], Q[i, j]],
                              method="Nelder-Mead",
                              options={"xatol": 1e-11, "fatol": 1e-15, "maxiter": 4000})
        if best is None or r.fun < best[0]:
            best = (r.fun, r.x)
    return best

cases = []
for _ in range(22):
    lam = rng.uniform(0.02, 1.0)
    eps = rng.uniform(0.0, 1.0)
    cases.append((lam, eps))
# hand-picked edge cases: pure SIGReg, noiseless views, just below/above/at the threshold
cases += [(1.0, 0.3), (0.5, 0.0), (1.0, 1.0), (0.05, 0.5), (0.05, 0.01), (0.9, 1.0)]
for eps in (0.1, 0.5):
    thr = SQ2 - 0.5
    for fac in (0.9, 1.0, 1.1):
        tau = thr * fac
        # tau = 4(1-lam)eps/(lam sqrt(pi))  ->  lam = 4 eps/(4 eps + tau sqrt(pi))
        cases.append((4 * eps / (4 * eps + tau * SQPI), eps))

for lam, eps in cases:
    tau = 4 * (1 - lam) * eps / (lam * SQPI)
    xs = xstar(tau)
    a = math.sqrt(xs)
    Lth = L(a, -a, lam, eps)
    fun, x = brute_min(lam, eps)
    if fun < Lth - 1e-10:
        fail(f"T2 brute force found a lower value: lam={lam} eps={eps} {fun} < {Lth} at {x}")
    if abs(fun - Lth) > 1e-8:
        fail(f"T2 minimum value mismatch lam={lam} eps={eps}: {fun} vs {Lth}")
    # location: (a,-a) or (-a,a); tolerance loose near the threshold where the minimum is flat
    tol = 2e-3 if abs(tau - (SQ2 - 0.5)) > 0.02 else 0.2
    dist = min(np.hypot(x[0] - a, x[1] + a), np.hypot(x[0] + a, x[1] - a))
    if dist > tol:
        fail(f"T2 minimiser location mismatch lam={lam} eps={eps}: {x} vs +-({a},{-a})")
    # T4: variance of the optimal embedding is ((p-q)/2)^2 <= (6/7) ln 2 < 1
    var = ((x[0] - x[1]) / 2) ** 2
    if var > X0 + 1e-6 or X0 >= 1:
        fail(f"T4 variance bound violated: {var}")
    # collapse iff tau >= sqrt2 - 1/2
    if tau >= SQ2 - 0.5 and xs != 0.0:
        fail("T4 threshold logic")
    # uniqueness check on a random sample of far/asymmetric points
    for _ in range(300):
        p, q = rng.uniform(-10, 10, size=2)
        if L(p, q, lam, eps) < Lth - 1e-12:
            fail(f"T2 random point beats the claimed minimum lam={lam} eps={eps} p={p} q={q}")

# ---- T3: pure SIGReg closed forms
a0 = math.sqrt(X0)
Smin_closed = (math.sqrt(2 * math.pi) * (0.5 + 2 ** (-19.0 / 7.0))
               - SQPI * 2 ** (11.0 / 14.0) + math.sqrt(2 * math.pi / 3))
if abs(S_closed(a0, -a0) - Smin_closed) > 1e-13:
    fail("T3 closed-form minimum value")
r = optimize.minimize(lambda v: S_closed(v[0], v[1]), [0.5, -0.9], method="Nelder-Mead",
                      options={"xatol": 1e-12, "fatol": 1e-16, "maxiter": 5000})
if abs(((r.x[0] - r.x[1]) / 2) ** 2 - X0) > 1e-6 or abs(r.x[0] + r.x[1]) > 1e-5:
    fail(f"T3 pure SIGReg optimum {r.x}")
if abs(S_numeric(a0, -a0) - Smin_closed) > 1e-9:
    fail("T3 numeric integral at optimum")
# unit variance (whitened) embedding and collapse are strictly worse
if not (S_closed(1, -1) > Smin_closed and S_closed(0, 0) > Smin_closed):
    fail("T3 ordering")

# ---- T5: Monte Carlo sanity check of S via samples (bias-corrected V-statistic)
def S_mc(p, q, n=4000):
    z = np.where(rng.random(n) < 0.5, p, q)
    t = np.linspace(-10, 10, 2001)
    c = np.cos(np.outer(t, z)).mean(axis=1)
    s = np.sin(np.outer(t, z)).mean(axis=1)
    w = np.exp(-t * t / 2)
    emp = _trapz(((c - w) ** 2 + s ** 2) * w, t)
    bias = _trapz((1 - (c * c + s * s)) * w, t) / (n - 1)   # unbiased correction of |phi_N|^2
    return emp - bias
for (p, q) in [(a0, -a0), (1.3, -0.4), (0.0, 0.0)]:
    est = np.mean([S_mc(p, q) for _ in range(6)])
    if abs(est - S_closed(p, q)) > 4e-3:
        fail(f"T5 Monte Carlo mismatch at {(p, q)}: {est} vs {S_closed(p, q)}")

print("x0 = (6/7) ln 2 =", X0, " S_min(pure SIGReg) =", Smin_closed,
      " S(collapse) =", S_closed(0, 0), " S(unit variance) =", S_closed(1, -1))
if ok:
    print("CHECK PASS")
    sys.exit(0)
print("CHECK FAIL")
sys.exit(1)
