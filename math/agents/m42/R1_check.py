#!/usr/bin/env python3
"""Numerical test of the STATEMENT of R1 (floor of population SIGReg on a k-dim subspace).
Run: python3 -I R1_check.py   (prints CHECK PASS and exits 0 if all tests pass)."""
import sys
import numpy as np
from scipy import special, integrate, optimize

rng = np.random.default_rng(20261215)
FAILS = []
def check(name, ok, info=""):
    print(("ok   " if ok else "FAIL ") + name + ("  " + info if info else ""))
    if not ok:
        FAILS.append(name)

SMAX = 12.0

def M(x, k, d):
    """M(x) = E[R^{-1/2} exp(-x/R)], R ~ Beta(k/2,(d-k)/2), via the Tricomi closed form."""
    a = k / 2; b = (d - k) / 2
    return np.exp(special.gammaln(d / 2) - special.gammaln(k / 2) - x) * special.hyperu(b, 1.5 - a, x)

def M_quad(x, k, d):
    a = k / 2; b = (d - k) / 2
    f = lambda R: R ** (a - 1.5) * (1 - R) ** (b - 1) * np.exp(-x / R) / special.beta(a, b)
    return integrate.quad(f, 0, 1, limit=400, epsabs=1e-13, epsrel=1e-12)[0]

def phistar(s, k, d):
    s = np.asarray(s, dtype=float)
    out = np.ones_like(s)
    m = s != 0
    x = s[m] ** 2
    b = (d - k) / 2; c = 1.5 - k / 2
    out[m] = np.exp(-x / 2) * special.hyperu(b, c, x) / special.hyperu(b, c, x / 2)
    return out

def Lstar(k, d):
    f = lambda s: M(s * s, k, d) ** 2 / M(s * s / 2, k, d)
    v = integrate.quad(f, 0, 1, limit=400, epsabs=1e-13, epsrel=1e-12)[0] \
      + integrate.quad(f, 1, SMAX, limit=400, epsabs=1e-13, epsrel=1e-12)[0]
    return np.sqrt(2 * np.pi / 3) - 2 * v

def h(v):
    return (1 + 2 * v) ** -0.5 - 2 * (2 + v) ** -0.5 + 3 ** -0.5

def sigreg_iso_gauss(lam, k, d):
    """population SIGReg of N(0, lam * P_V): sqrt(2 pi) E h(lam R), by direct quadrature over R."""
    a = k / 2; b = (d - k) / 2
    f = lambda R: h(lam * R) * R ** (a - 1) * (1 - R) ** (b - 1) / special.beta(a, b)
    return np.sqrt(2 * np.pi) * integrate.quad(f, 0, 1, limit=400, epsabs=1e-13, epsrel=1e-12)[0]

# ---------- T1: closed form of M ----------
for (k, d, x) in [(1, 2, 0.7), (1, 3, 0.5), (2, 3, 0.3), (3, 7, 1.1), (5, 6, 2.0), (4, 9, 0.01), (8, 16, 3.0)]:
    v1, v2 = M(x, k, d), M_quad(x, k, d)
    check("T1 M closed form k=%d d=%d x=%g" % (k, d, x), abs(v1 - v2) < 1e-7 * max(1, abs(v2)), "%.10f %.10f" % (v1, v2))

# ---------- T2: decomposition (a) for isotropic Gaussians on V (fully deterministic) ----------
CASES = [(1, 2), (1, 3), (2, 3), (2, 5), (3, 4), (4, 9), (8, 16), (15, 16)]
LS = {}
for (k, d) in CASES:
    LS[(k, d)] = Lstar(k, d)
    check("T2 floor positive k=%d d=%d" % (k, d), LS[(k, d)] > 0, "L*=%.8f" % LS[(k, d)])
    for lam in [0.0, 1.0, d / k, 3.0 * d / k]:
        lhs = sigreg_iso_gauss(lam, k, d)
        g = lambda s: M(s * s / 2, k, d) * (np.exp(-lam * s * s / 2) - phistar(np.array([s]), k, d)[0]) ** 2
        exc = 2 * (integrate.quad(g, 0, 1, limit=400, epsabs=1e-12, epsrel=1e-11)[0]
                   + integrate.quad(g, 1, SMAX, limit=400, epsabs=1e-12, epsrel=1e-11)[0])
        rhs = LS[(k, d)] + exc
        check("T2 decomposition k=%d d=%d lam=%.3g" % (k, d, lam), abs(lhs - rhs) < 2e-6, "%.8f %.8f" % (lhs, rhs))
        check("T2 floor k=%d d=%d lam=%.3g" % (k, d, lam), lhs > LS[(k, d)] + 1e-7)

# ---------- T3: decomposition (a) for random non-Gaussian laws on a random subspace, Monte Carlo in R^d ----------
def cf_mixture(X, w, mu, Ls):
    """cf of sum_j w_j N(mu_j, L_j L_j^T) at the rows of X (points of R^k)."""
    out = np.zeros(X.shape[:-1], dtype=complex)
    for wj, mj, Lj in zip(w, mu, Ls):
        q = np.sum((X @ Lj) ** 2, axis=-1)
        out += wj * np.exp(1j * (X @ mj) - q / 2)
    return out

tg = np.linspace(-9, 9, 721); dt = tg[1] - tg[0]
sg = np.linspace(-SMAX, SMAX, 2400); ds = sg[1] - sg[0]          # even count: avoids s = 0
for (k, d) in [(1, 3), (2, 5), (3, 4), (4, 9)]:
    J = 3
    w = rng.dirichlet(np.ones(J))
    mu = rng.normal(size=(J, k)) * 0.8
    Ls = [rng.normal(size=(k, k)) * 0.7 for _ in range(J)]
    Q = np.linalg.qr(rng.normal(size=(d, k)))[0]                    # orthonormal basis of V in R^d
    N = 3000
    u = rng.normal(size=(N, d)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    pu = u @ Q                                                       # coordinates of P_V u
    # left side: E_u int |psi(t u) - e^{-t^2/2}|^2 e^{-t^2/2} dt
    X = pu[:, None, :] * tg[None, :, None]
    psi = cf_mixture(X, w, mu, Ls)
    Su = np.sum(np.abs(psi - np.exp(-tg ** 2 / 2)) ** 2 * np.exp(-tg ** 2 / 2), axis=1) * dt
    lhs, se_l = Su.mean(), Su.std() / np.sqrt(N)
    # right side: L* + E_utilde int M(s^2/2) |psi(s utilde) - phistar(s)|^2 ds
    ut = pu[:800] / np.linalg.norm(pu[:800], axis=1, keepdims=True)
    X = ut[:, None, :] * sg[None, :, None]
    psi = cf_mixture(X, w, mu, Ls)
    Ex = np.sum(M(sg ** 2 / 2, k, d) * np.abs(psi - phistar(sg, k, d)) ** 2, axis=1) * ds
    rhs, se_r = LS[(k, d)] + Ex.mean(), Ex.std() / np.sqrt(len(Ex))
    tol = 5 * (se_l + se_r) + 2e-4
    check("T3 decomposition, Gaussian-mixture law, k=%d d=%d" % (k, d), abs(lhs - rhs) < tol,
          "MC lhs=%.5f rhs=%.5f tol=%.5f" % (lhs, rhs, tol))
    check("T3 floor, mixture law, k=%d d=%d" % (k, d), lhs - 5 * se_l > LS[(k, d)])

# ---------- T4: (b) best Gaussian is strictly above the floor; (c) scale mixtures reach the floor ----------
sq = np.linspace(SMAX / 4000, SMAX, 2000); dq = sq[1] - sq[0]
for (k, d) in [(2, 3), (2, 5), (3, 4), (4, 9), (8, 16), (15, 16)]:
    res = optimize.minimize_scalar(lambda l: sigreg_iso_gauss(l, k, d), bounds=(1e-3, 60.0 * d / k), method="bounded")
    gap_gauss = res.fun - LS[(k, d)]
    check("T4 best isotropic Gaussian above floor k=%d d=%d" % (k, d), gap_gauss > 1e-6,
          "L*=%.6f best Gaussian=%.6f at lam=%.4f" % (LS[(k, d)], res.fun, res.x))
    # nonnegative least squares over scale mixtures sum_j p_j N(0, tau_j P_V), tau_j >= 1
    taus = np.concatenate([[1.0], 1.0 + np.geomspace(1e-3, 1e5, 160)])
    Aw = np.sqrt(2 * M(sq ** 2 / 2, k, d) * dq)
    E = np.exp(-np.outer(sq ** 2 / 2, taus))
    ps = phistar(sq, k, d)
    big = 1e3
    p, _ = optimize.nnls(np.vstack([E * Aw[:, None], big * np.ones((1, len(taus)))]),
                         np.concatenate([ps * Aw, [big]]), maxiter=20000)
    p = p / p.sum()
    exc = np.sum(Aw ** 2 * (E @ p - ps) ** 2)
    check("T4 scale mixture reaches floor k=%d d=%d" % (k, d), exc < 2e-3 * gap_gauss and np.max(np.abs(E @ p - ps)) < 2e-3,
          "excess=%.2e (Gaussian excess %.2e), sup|cf-phi*|=%.1e, weight near tau=1: %.3f vs 2^(-b)=%.3f"
          % (exc, gap_gauss, np.max(np.abs(E @ p - ps)), p[taus < 1.02].sum(), 2 ** (-(d - k) / 2)))
    check("T4 atom at tau=1 k=%d d=%d" % (k, d), abs(p[taus < 1.02].sum() - 2 ** (-(d - k) / 2)) < 0.06)

# ---------- T5: atom P(tau=1)=2^{-b} from the Laplace transform, and E tau = (d-3)/(k-3) ----------
for (k, d) in [(2, 3), (2, 5), (4, 9), (8, 16), (3, 12)]:
    b = (d - k) / 2; c = 1.5 - k / 2; y = 2e4
    val = special.hyperu(b, c, 2 * y) / special.hyperu(b, c, y)      # = E exp(-y (tau - 1))
    check("T5 atom limit k=%d d=%d" % (k, d), abs(val - 2 ** (-b)) < 2e-3, "%.5f vs %.5f" % (val, 2 ** (-b)))
for (k, d) in [(8, 16), (10, 12), (9, 30)]:
    s = 0.02
    est = 2 * (1 - phistar(np.array([s]), k, d)[0]) / s ** 2
    check("T5 E tau k=%d d=%d" % (k, d), abs(est - (d - 3) / (k - 3)) < 2e-2, "%.4f vs %.4f" % (est, (d - 3) / (k - 3)))
for (k, d) in [(2, 5), (3, 7), (3, 4)]:
    # phi* by direct quadrature here (the Tricomi routine loses accuracy for tiny arguments)
    ests = [2 * (1 - M_quad(s * s, k, d) / M_quad(s * s / 2, k, d)) / s ** 2 for s in (1e-1, 1e-2, 1e-3)]
    check("T5 infinite second moment k=%d d=%d" % (k, d), ests[0] < ests[1] < ests[2] and ests[2] > ests[0] + 1.0,
          "2(1-phi*)/s^2 = %.2f, %.2f, %.2f as s -> 0" % tuple(ests))

if FAILS:
    print("CHECK FAIL", FAILS)
    sys.exit(1)
print("CHECK PASS")
sys.exit(0)
