#!/usr/bin/env python3
"""R1 check: scale/shape sandwich for population SIGReg of Gaussian embeddings.

Tests the STATEMENT of R1.md:
 (a) S(u) = sqrt(2 pi) g(u^T Sigma u)             -- against quadrature of the defining integral
 (b) g(v) = rho(v) (v-1)^2, rho positive, non-increasing
 (c) sqrt(2pi) rho(lmax) M <= SIGReg_pop <= sqrt(2pi) rho(0) M,  M = (tau-1)^2 + 2V/(d+2)
     -- SIGReg_pop computed from the definition (quadrature in t, quadrature / Monte Carlo in u)
 (d) trace-normalised version in terms of the participation ratio
 (e) ranking reversal: rank-r collapsed vs rescaled perfect encoder
Run: python3 -I R1_check.py   (prints CHECK PASS, exit 0)
"""
import sys
import math
import time
import numpy as np
from scipy import integrate, stats

T0 = time.time()
rng = np.random.default_rng(20261215)
S2PI = np.sqrt(2 * np.pi)
fails = []


def g(v):
    return 1 / np.sqrt(2 * v + 1) - 2 / np.sqrt(v + 2) + 1 / np.sqrt(3)


def rho(v):
    p, q, s = np.sqrt(2 * v + 1), np.sqrt(v + 2), np.sqrt(3)
    return 2 * s * (p + q + s) / (3 * p * q * (p + s) * (q + s) * (p + q))


RHO0 = 1 - np.sqrt(2) + 1 / np.sqrt(3)


def check(name, cond, info=""):
    if not cond:
        fails.append(name + " " + str(info))
        print("FAIL", name, info)


def S_def(v):
    """S(u) from the definition for a projection y ~ N(0, v): psi(t) = exp(-v t^2/2)."""
    f = lambda t: (np.exp(-v * t * t / 2) - np.exp(-t * t / 2)) ** 2 * np.exp(-t * t / 2)
    val, _ = integrate.quad(f, -np.inf, np.inf, epsabs=1e-13, epsrel=1e-13)
    return val


# ---- (a) closed form of S(u) against the defining integral ----
for v in [0.0, 1e-6, 0.01, 0.3, 1.0, 1.21, 2.0, 7.0, 50.0, 1e3] + list(rng.uniform(0, 10, 20)):
    check("(a) S(u) closed form", abs(S_def(v) - S2PI * g(v)) < 1e-9, v)

# ---- (b) factorisation, positivity and monotonicity of rho ----
vs = np.concatenate([[0.0, 1e-9, 0.5, 2.0, 1e4, 1e8], rng.uniform(0, 50, 2000)])
for v in vs:
    check("(b) factorisation", abs(g(v) - rho(v) * (v - 1) ** 2) < 1e-12 * max(1.0, (v - 1) ** 2), v)
check("(b) rho(0)", abs(rho(0.0) - RHO0) < 1e-14)
check("(b) rho(1)", abs(rho(1.0) - 1 / (12 * np.sqrt(3))) < 1e-14)
grid = np.linspace(0, 200, 400001)
r = rho(grid)
check("(b) rho positive", np.all(r > 0))
check("(b) rho non-increasing", np.all(np.diff(r) <= 0))
check("(b) g >= 0", np.all(g(grid) >= -1e-15))
check("(b) g <= rho(0)(v-1)^2", np.all(g(grid) <= RHO0 * (grid - 1) ** 2 + 1e-15))


# ---- helpers for the sphere average ----
def stats_of(lam):
    lam = np.asarray(lam, float)
    d = len(lam)
    tau = lam.mean()
    V = ((lam - tau) ** 2).mean()
    M = (tau - 1) ** 2 + 2 * V / (d + 2)
    return d, tau, V, M


def sigreg_two_level(d, r, a, b):
    """Exact E_u g(X)*sqrt(2pi) for spectrum (a x r, b x (d-r)): X = b + (a-b) Beta(r/2,(d-r)/2)."""
    if r == d:
        return S2PI * g(a)
    if r == 0:
        return S2PI * g(b)
    al, be = r / 2.0, (d - r) / 2.0
    lognorm = math.lgamma(al + be) - math.lgamma(al) - math.lgamma(be)
    # substitution x = sin(phi)^2 removes the endpoint singularities of the Beta density
    def f(phi):
        s_, c_ = math.sin(phi), math.cos(phi)
        if s_ <= 0.0 or c_ <= 0.0:
            return 0.0
        x = s_ * s_
        logw = lognorm + (2 * al - 1) * math.log(s_) + (2 * be - 1) * math.log(c_) + math.log(2.0)
        return float(g(b + (a - b) * x)) * math.exp(logw)
    m = al / (al + be)
    sd = math.sqrt(al * be / ((al + be) ** 2 * (al + be + 1)))
    pts = sorted(set(min(max(m + k * sd, 0.0), 1.0) for k in (-8, -3, 0, 3, 8)))
    pts = [math.asin(math.sqrt(x)) for x in pts if 0.0 < x < 1.0]
    val, _ = integrate.quad(f, 0.0, math.pi / 2, points=pts, limit=400, epsabs=1e-13, epsrel=1e-11)
    return S2PI * val


def sigreg_d2_from_definition(l1, l2):
    """d = 2: integrate the defining double integral over (theta, t) directly, no use of g.
    The theta-integrand is smooth and periodic, so the equispaced rule converges geometrically."""
    n = 96
    th = 2 * np.pi * np.arange(n) / n
    return float(np.mean([S_def(l1 * np.cos(x) ** 2 + l2 * np.sin(x) ** 2) for x in th]))


def sandwich(name, sig, lam, tol=0.0):
    d, tau, V, M = stats_of(lam)
    lmax = max(lam)
    lo, hi = S2PI * rho(lmax) * M, S2PI * RHO0 * M
    check(name + " lower", sig >= lo - tol - 1e-12, (sig, lo, lam if len(lam) < 6 else len(lam)))
    check(name + " upper", sig <= hi + tol + 1e-12, (sig, hi, lam if len(lam) < 6 else len(lam)))


# ---- (c) d = 2, straight from the definition ----
for (l1, l2) in [(0, 0), (1, 1), (2, 0), (0.5, 1.5), (3, 3), (4, 0.1), (1e-3, 2)] + \
        [tuple(rng.uniform(0, 4, 2)) for _ in range(8)]:
    sig = sigreg_d2_from_definition(l1, l2)
    sandwich("(c) d=2 definition", sig, [l1, l2], tol=1e-9)
    if l1 == l2:
        check("(c) d=2 isotropic exact", abs(sig - S2PI * g(l1)) < 1e-9, l1)

# ---- (c) two-level spectra in many dimensions (exact 1-D quadrature over the Beta law) ----
for d in [1, 2, 3, 5, 8, 16, 64, 257, 1024]:
    for _ in range(12):
        r = int(rng.integers(0, d + 1))
        a, b = rng.uniform(0, 5), rng.uniform(0, 5)
        if rng.random() < 0.3:
            b = 0.0
        lam = [a] * r + [b] * (d - r)
        sig = sigreg_two_level(d, r, a, b)
        sandwich("(c) two-level d=%d" % d, sig, lam, tol=1e-10)
# equality cases: Sigma = 0 (upper), Sigma = I (both), Sigma = lam*I (lower)
for d in [1, 3, 20]:
    d_, tau, V, M = stats_of([0.0] * d)
    check("(c) equality Sigma=0", abs(S2PI * g(0.0) - S2PI * RHO0 * M) < 1e-13)
    for L in [0.2, 1.0, 3.7]:
        d_, tau, V, M = stats_of([L] * d)
        check("(c) equality Sigma=L*I", abs(S2PI * g(L) - S2PI * rho(L) * M) < 1e-13)

# ---- (c) general random spectra: Monte Carlo over directions, t-integral via closed form (a) ----
for d in [3, 6, 12, 40, 200]:
    for trial in range(4):
        kind = trial % 4
        if kind == 0:
            lam = rng.uniform(0, 3, d)
        elif kind == 1:
            lam = rng.exponential(1.0, d)
        elif kind == 2:
            lam = np.where(rng.random(d) < 0.5, 0.0, rng.uniform(0.5, 4, d))
        else:
            lam = rng.uniform(0, 3, d); lam *= d / lam.sum()
        nU = 100000
        X = np.empty(nU)
        for c0 in range(0, nU, 10000):  # chunked to keep memory small
            G = rng.standard_normal((10000, d))
            G2 = G ** 2
            X[c0:c0 + 10000] = (G2 @ lam) / G2.sum(1)
        d_, tau, V, M = stats_of(lam)
        # moment identity E (X-1)^2 = M
        m2 = ((X - 1) ** 2)
        check("(c) moment identity", abs(m2.mean() - M) < 6 * m2.std() / np.sqrt(nU) + 1e-12, (d, kind))
        vals = S2PI * g(X)
        sig, se = vals.mean(), vals.std() / np.sqrt(nU)
        sandwich("(c) MC d=%d" % d, sig, lam, tol=6 * se)
        # (d) trace-normalised / participation ratio form
        if tau > 0:
            lam_n = lam / tau
            PR = lam.sum() ** 2 / (lam ** 2).sum()
            Mn = 2.0 / (d + 2) * (d / PR - 1)
            check("(d) M normalised = PR form", abs(stats_of(lam_n)[3] - Mn) < 1e-10, (d, kind))
            vals = S2PI * g(X / tau)
            sig, se = vals.mean(), vals.std() / np.sqrt(nU)
            check("(d) lower", sig >= S2PI * rho(lam_n.max()) * Mn - 6 * se)
            check("(d) upper", sig <= S2PI * RHO0 * Mn + 6 * se)

# ---- one end-to-end sample-based test: unbiased estimate of SIGReg_pop from Gaussian samples ----
# SIGReg_pop = E_u int |psi_u - phi|^2 w = sqrt(2pi) E_u [ E k(y-y') - sqrt2 E exp(-y^2/4) + 1/sqrt3 ],
# with k(x) = exp(-x^2/2); here we integrate the characteristic functions on a t-grid instead (definition).
d = 4
lam = np.array([2.5, 1.0, 0.5, 0.0])
Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
Sigma = Q @ np.diag(lam) @ Q.T
Lc = Q @ np.diag(np.sqrt(lam))
N, K = 2000, 200
Z = rng.standard_normal((N, d)) @ Lc.T
G = rng.standard_normal((K, d)); U = G / np.linalg.norm(G, axis=1, keepdims=True)
t = np.linspace(-10, 10, 401); dt = t[1] - t[0]
est = []
for k in range(K):
    y = Z @ U[k]
    c = np.cos(np.outer(t, y)); s_ = np.sin(np.outer(t, y))
    re, im = c.mean(1), s_.mean(1)
    # unbiased estimate of |psi|^2: (N |phi_N|^2 - 1)/(N-1)
    abs2 = (N * (re ** 2 + im ** 2) - 1) / (N - 1)
    integrand = (abs2 - 2 * re * np.exp(-t * t / 2) + np.exp(-t * t)) * np.exp(-t * t / 2)
    est.append(integrand.sum() * dt)
est = np.array(est)
# compare with E_u over the SAME directions of the closed form, and with the sandwich
vk = np.einsum('kd,de,ke->k', U, Sigma, U)
target = (S2PI * g(vk)).mean()
se = est.std() / np.sqrt(K)
check("end-to-end sample estimate matches closed form on same slices", abs(est.mean() - target) < 0.02, (est.mean(), target))
d_, tau, V, M = stats_of(lam)
check("end-to-end within sandwich (loose)", S2PI * rho(lam.max()) * M - 0.05 <= est.mean() <= S2PI * RHO0 * M + 0.05)

# ---- (e) ranking reversal: rank-r compensated collapse vs perfect encoder rescaled by c ----
# exact SIGReg of B_r (two-level spectrum d/r, 0) vs exact SIGReg of A_c = sqrt(2pi) g(c^2)
for d in [15, 16, 30, 64, 100, 512, 1024, 4096]:
    for r in sorted(set([14, 15, 20, d // 2, d - 1]) & set(range(14, d))):
        sigB = sigreg_two_level(d, r, d / r, 0.0)
        boundB = S2PI * RHO0 * 2 * (d - r) / (r * (d + 2))
        sigA = S2PI * g(2.0)
        check("(e) bound on B", sigB <= boundB + 1e-12, (d, r))
        check("(e) bound < A", boundB < sigA, (d, r))
        check("(e) reversal c^2=2", sigB < sigA, (d, r))
        # probe risks in the model s ~ N(0,I_d), y = s_d: A gives 0, B gives 1 (rank r < d kills coordinate d)
        if d <= 128:
            W_B = np.zeros((d, d)); W_B[:r, :r] = np.sqrt(d / r) * np.eye(r)
            cov_zy = W_B[:, d - 1]  # Cov(z, s_d) = W e_d
            risk_B = 1.0 - cov_zy @ np.linalg.pinv(W_B @ W_B.T) @ cov_zy
            W_A = np.sqrt(2.0) * np.eye(d)
            risk_A = 1.0 - W_A[:, d - 1] @ np.linalg.inv(W_A @ W_A.T) @ W_A[:, d - 1]
            check("(e) probe risks", abs(risk_B - 1.0) < 1e-12 and abs(risk_A) < 1e-12, (d, r))
# general criterion: 2 rho(0) (d-r)/(r(d+2)) < g(c^2)  =>  SIGReg(B_r) < SIGReg(A_c)
for _ in range(300):
    d = int(rng.integers(2, 400)); r = int(rng.integers(1, d)); c2 = rng.uniform(0.05, 6)
    if 2 * RHO0 * (d - r) / (r * (d + 2)) < g(c2):
        check("(e) general criterion", sigreg_two_level(d, r, d / r, 0.0) < S2PI * g(c2), (d, r, c2))

if fails:
    print("CHECK FAIL (%d failures)" % len(fails))
    sys.exit(1)
print("elapsed %.1fs" % (time.time() - T0))
print("CHECK PASS")
sys.exit(0)
