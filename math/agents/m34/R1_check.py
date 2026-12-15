#!/usr/bin/env python3
"""Numerical test of the STATEMENT of R1 (agent m34).
Run: python3 -I R1_check.py   (prints CHECK PASS and exits 0 iff all tests pass)."""
import sys
import numpy as np
from scipy import integrate, optimize, linalg

rng = np.random.default_rng(20261215)
SQ2PI = np.sqrt(2 * np.pi)
C0 = SQ2PI * (1 - 2 ** -1.5)                     # slope constant c0
S0 = SQ2PI * (1 - np.sqrt(2) + 1 / np.sqrt(3))   # S(delta_0)
fails = []


def check(cond, msg):
    if not cond:
        fails.append(msg)
        print("FAIL:", msg)


# ---------- population SIGReg S(P), straight from the definition (quadrature in t) ----------
def S_quad_discrete(p, z):
    def integrand(t):
        psi = np.sum(p * np.exp(1j * t * z))
        return abs(psi - np.exp(-t * t / 2)) ** 2 * np.exp(-t * t / 2)
    val, _ = integrate.quad(integrand, -12, 12, limit=400, epsabs=1e-12, epsrel=1e-12)
    return val


def S_kernel_discrete(p, z):
    D = z[:, None] - z[None, :]
    return SQ2PI * (p @ np.exp(-D ** 2 / 2) @ p - np.sqrt(2) * p @ np.exp(-z ** 2 / 4) + 1 / np.sqrt(3))


def S_gauss(v):   # closed form for N(0, v)
    return SQ2PI * (1 / np.sqrt(2 * v + 1) - 2 / np.sqrt(v + 2) + 1 / np.sqrt(3))


def S_quad_gauss(v):
    f = lambda t: (np.exp(-v * t * t / 2) - np.exp(-t * t / 2)) ** 2 * np.exp(-t * t / 2)
    return integrate.quad(f, -12, 12, epsabs=1e-13, epsrel=1e-13)[0]


def S_gmm(pi, m, s2):   # Gaussian mixture sum_i pi_i N(m_i, s2_i), closed form
    dm = m[:, None] - m[None, :]
    sv = s2[:, None] + s2[None, :]
    a = (pi[:, None] * pi[None, :] * np.exp(-dm ** 2 / (2 * (1 + sv))) / np.sqrt(1 + sv)).sum()
    b = (pi * np.exp(-m ** 2 / (4 + 2 * s2)) / np.sqrt(1 + s2 / 2)).sum()
    return SQ2PI * (a - np.sqrt(2) * b + 1 / np.sqrt(3))


def random_law(k, scale):
    p = rng.dirichlet(np.ones(k) * rng.choice([0.2, 1.0, 5.0]))
    z = rng.standard_normal(k) * scale
    if rng.random() < 0.3:
        z = z ** 3           # heavy tails / outliers
    z = z - p @ z            # zero mean
    return p, z


# T0: definition (quadrature) agrees with the formulas used below
check(abs(S_quad_discrete(np.array([1.0]), np.array([0.0])) - S0) < 1e-9, "S(delta0) constant")
for _ in range(25):
    p, z = random_law(int(rng.integers(2, 7)), 10 ** rng.uniform(-1.5, 0.6))
    a, b = S_quad_discrete(p, z), S_kernel_discrete(p, z)
    check(abs(a - b) < 1e-7, f"kernel formula vs quadrature {a} {b}")
for v in [0.0, 1e-3, 0.3, 1.0, 2.5, 40.0]:
    check(abs(S_gauss(v) - S_quad_gauss(v)) < 1e-9, f"Gaussian closed form v={v}")
    check(abs(S_gmm(np.array([1.0]), np.array([0.0]), np.array([v])) - S_gauss(v)) < 1e-12, "gmm=gauss")
check(abs(S_gauss(1.0)) < 1e-12, "S(N(0,1)) = 0")

# T1: tangent inequality  S(P) >= S0 - C0 * Var(P)  for zero-mean laws
min_gap = np.inf
for _ in range(20000):
    k = int(rng.integers(1, 9))
    p, z = random_law(k, 10 ** rng.uniform(-3, 1.5))
    gap = S_kernel_discrete(p, z) - (S0 - C0 * (p @ z ** 2))
    min_gap = min(min_gap, gap)
    check(gap >= -1e-12, f"tangent inequality violated (discrete) gap={gap}")
for b in np.concatenate([10 ** np.linspace(-4, 2, 400), [0.0]]):   # two equally likely futures +-b
    p, z = np.array([0.5, 0.5]), np.array([b, -b])
    gap = S_kernel_discrete(p, z) - (S0 - C0 * b * b)
    check(gap >= -1e-12, f"tangent inequality violated (two-point b={b}) gap={gap}")
for v in np.concatenate([10 ** np.linspace(-6, 4, 600), [0.0]]):
    gap = S_gauss(v) - (S0 - C0 * v)
    check(gap >= -1e-12, f"tangent inequality violated (Gaussian v={v}) gap={gap}")
for _ in range(5000):   # zero-mean Gaussian mixtures
    k = int(rng.integers(1, 5))
    pi = rng.dirichlet(np.ones(k)); m = rng.standard_normal(k) * 10 ** rng.uniform(-2, 1)
    m = m - pi @ m; s2 = rng.random(k) * 10 ** rng.uniform(-2, 1)
    var = pi @ (s2 + m ** 2)
    gap = S_gmm(pi, m, s2) - (S0 - C0 * var)
    check(gap >= -1e-12, f"tangent inequality violated (mixture) gap={gap}")
# sharpness of the slope: (S(eps Z) - S0)/(eps^2 Var) -> -C0
p, z = random_law(5, 1.0)
r = (S_kernel_discrete(p, 1e-3 * z) - S0) / (1e-6 * (p @ z ** 2))
check(abs(r + C0) < 1e-4, f"slope at collapse {r} vs {-C0}")


# ---------- worlds ----------
def two_future_world(n, m):
    """x uniform on m atoms of R^n; x' = atom sigma1(i) or sigma2(i), prob 1/2 each (two
    equally likely futures).  Both marginals are uniform, mean zero."""
    A = rng.standard_normal((m, n)) * rng.uniform(0.3, 2.0, size=n)
    A = A - A.mean(0)
    s1, s2 = rng.permutation(m), rng.permutation(m)
    X = np.vstack([A, A]); Xp = np.vstack([A[s1], A[s2]])
    P = np.full(2 * m, 1 / (2 * m))
    return A, s1, s2, X, Xp, P


def kappas(A, s1, s2, X, Xp, P):
    Sig = (X * P[:, None]).T @ X
    K = (Xp * P[:, None]).T @ X
    M = (K + K.T) / 2
    ev = linalg.eigh(M, Sig, eigvals_only=True)          # values of rho_w
    k_lin = 1 - max(ev.max() ** 2, ev.min() ** 2)
    k_id = 2 * (1 - ev.max())
    Dl = (A[s1] - A[s2]) / 2
    Q = Dl.T @ Dl / len(A)
    k_meas = linalg.eigh(Q, Sig, eigvals_only=True).min()
    return Sig, K, k_lin, k_id, k_meas


def make_L(A, s1, s2, X, Xp, P, lam, cls):
    m = len(A); pa = np.full(m, 1 / m)

    def L(w):
        z = A @ w
        S = S_kernel_discrete(pa, z)
        zc, zp = X @ w, Xp @ w
        v = P @ zc ** 2
        if cls == "id":
            pred = P @ (zc - zp) ** 2
        elif cls == "lin":
            pred = v if v == 0 else P @ zp ** 2 - (P @ (zc * zp)) ** 2 / v
        else:   # all measurable predictors: E Var(z' | z); group equal projections
            pred = 0.0
            zr = np.round(z, 12)
            for val in np.unique(zr):
                idx = np.where(zr == val)[0]
                fut = np.concatenate([z[s1[idx]], z[s2[idx]]])
                pred += len(idx) / m * fut.var()
        return (1 - lam) * pred + lam * S, v, pred
    return L


def min_over_w(L, n, tries=12):
    best = np.inf
    for _ in range(tries):
        w0 = rng.standard_normal(n) * 10 ** rng.uniform(-2, 0.5)
        r = optimize.minimize(lambda w: L(w)[0], w0, method="Nelder-Mead",
                              options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 4000})
        best = min(best, r.fun)
    return best


# T2: collapse threshold, distribution-free, in worlds with two equally likely futures
for trial in range(6):
    n = int(rng.integers(1, 4)); m = int(rng.integers(n + 2, n + 8))   # m >= n+2 so Sigma is positive definite
    world = two_future_world(n, m)
    Sig, K, k_lin, k_id, k_meas = kappas(*world)
    check(k_meas <= k_lin + 1e-10 and k_lin <= 1 + 1e-12, "kappa ordering meas<=lin<=1")
    for cls, kap in (("lin", k_lin), ("id", k_id), ("meas", k_meas)):
        thr = kap / (kap + C0)
        for lam in (0.5 * thr, thr):                 # at or below threshold: collapse optimal
            L = make_L(*world, lam, cls)
            check(abs(L(np.zeros(n))[0] - lam * S0) < 1e-12, "L(0) = lam*S0")
            for _ in range(300):                     # quantitative margin at random w
                w = rng.standard_normal(n) * 10 ** rng.uniform(-3, 1)
                val, v, pred = L(w)
                check(pred >= kap * v * (1 - 1e-9) - 1e-13, f"kappa is a lower bound ({cls})")
                check(val - lam * S0 >= ((1 - lam) * kap - lam * C0) * v - 1e-11,
                      f"margin inequality ({cls}) trial {trial}")
            if cls != "meas":                        # direct numerical minimisation
                best = min_over_w(L, n, tries=6)
                check(best >= lam * S0 - 1e-10, f"found w beating collapse below threshold ({cls})")
        if kap < 1e-9:
            continue
        lam = min(1.15 * thr, 0.999)                 # above threshold: collapse NOT optimal
        L = make_L(*world, lam, cls)
        found = False
        for _ in range(4000):
            w = rng.standard_normal(n); w *= 10 ** rng.uniform(-3, -0.5) / np.linalg.norm(w)
            if L(w)[0] < lam * S0 - 1e-15:
                found = True; break
        check(found, f"no w beats collapse above threshold ({cls}) trial {trial}, kap={kap}")

# edge cases: fully unpredictable world (x' independent of x) and deterministic world
n = 2
Sig = np.array([[1.3, 0.4], [0.4, 0.7]])
kap = 1.0; thr = 1 / (1 + C0)                       # Gaussian iid world, kappa = 1
for lam, sign in ((thr * 0.999, +1), (thr * 1.001, -1)):
    F = lambda v: (1 - lam) * kap * v + lam * S_gauss(v)
    vs = np.concatenate([10 ** np.linspace(-9, 3, 4000)])
    d = np.min(F(vs) - lam * S0)
    check((d >= -1e-15) if sign > 0 else (d < 0), f"iid Gaussian world threshold lam={lam}")


# T3: Gaussian world, part (c): exact optimum
def gauss_world(n):
    B = rng.standard_normal((n, n)); Sig = B @ B.T + 0.2 * np.eye(n)
    Lc = np.linalg.cholesky(Sig)
    C = rng.standard_normal((n, n)); C /= np.linalg.norm(C, 2) * rng.uniform(1.02, 3.0)  # contraction
    K = Lc @ C @ Lc.T                               # Cov(x', x); joint covariance is PSD
    return Sig, K


for trial in range(8):
    n = int(rng.integers(1, 4))
    Sig, K = gauss_world(n)
    if trial == 0:
        K = Sig.copy()                              # deterministic world x' = x: kappa = 0
    M = (K + K.T) / 2
    ev = linalg.eigh(M, Sig, eigvals_only=True)
    for cls in ("lin", "id"):
        kap = 1 - max(ev.max() ** 2, ev.min() ** 2) if cls == "lin" else 2 * (1 - ev.max())
        kap = max(kap, 0.0)
        thr = kap / (kap + C0)
        lam = thr + (1 - thr) * rng.uniform(0.05, 0.9)     # above the threshold

        def L(w):
            v = w @ Sig @ w
            if v == 0:
                return lam * S0
            rho = (w @ M @ w) / v
            k = 1 - rho ** 2 if cls == "lin" else 2 * (1 - rho)
            return (1 - lam) * v * k + lam * S_gauss(v)
        tgt = (1 - lam) * kap / (lam * SQ2PI)
        g = lambda v: (2 * v + 1) ** -1.5 - (v + 2) ** -1.5 - tgt
        check(g(0) > 0 and g(1) <= 1e-15, "root bracket")
        vstar = 1.0 if kap < 1e-13 else optimize.brentq(g, 0, 1, xtol=1e-15)
        Fstar = (1 - lam) * kap * vstar + lam * S_gauss(vstar)
        check(Fstar < lam * S0, "non-collapsed optimum beats collapse")
        best, wbest = np.inf, None
        for _ in range(10):
            r = optimize.minimize(L, rng.standard_normal(n) * 10 ** rng.uniform(-1, 0.5), method="Nelder-Mead",
                                  options={"xatol": 1e-11, "fatol": 1e-15, "maxiter": 6000})
            if r.fun < best:
                best, wbest = r.fun, r.x
        check(abs(best - Fstar) < 1e-8, f"Gaussian optimum value {best} vs {Fstar} ({cls})")
        check(best >= Fstar - 1e-11, "numerical min below claimed min")
        vb = wbest @ Sig @ wbest
        check(abs(vb - vstar) < 2e-4, f"optimal variance {vb} vs v*={vstar} ({cls})")
        check(vstar <= 1 and (vstar < 1 or kap < 1e-13), "v* < 1 iff kappa > 0")
        # uniqueness of the stationary point of F and global minimality on a grid
        vs = 10 ** np.linspace(-8, 3, 20001)
        check(np.all((1 - lam) * kap * vs + lam * S_gauss(vs) >= Fstar - 1e-13), "F(v) >= F(v*)")
    # just below threshold the Gaussian world collapses (consistency with (a))
    kap = max(1 - max(ev.max() ** 2, ev.min() ** 2), 0.0)
    if kap > 1e-9:
        lam = 0.97 * kap / (kap + C0)
        for _ in range(300):
            w = rng.standard_normal(n) * 10 ** rng.uniform(-3, 1)
            v = w @ Sig @ w; rho = (w @ M @ w) / v
            check((1 - lam) * v * (1 - rho ** 2) + lam * S_gauss(v) >= lam * S0 - 1e-13, "Gaussian collapse regime")

print("min tangent gap over random discrete laws:", min_gap)
print("c0 =", C0, " S0 =", S0, " iid-world threshold 1/(1+c0) =", 1 / (1 + C0))
if fails:
    print("CHECK FAIL:", len(fails), "failures")
    sys.exit(1)
print("CHECK PASS")
sys.exit(0)
