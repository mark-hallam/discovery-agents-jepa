#!/usr/bin/env python3
"""R1_check.py -- numerical test of the STATEMENT of R1 (collapse dichotomy for linear LeJEPA
with population SIGReg, arbitrary centred data).

Loss:  L(W) = a * E||W x - W x'||^2 + b * E_u S_W(u),
       S_W(u) = int_R |psi_u(t) - exp(-t^2/2)|^2 exp(-t^2/2) dt,  psi_u(t) = E exp(i t <u, W x>).
Claim: with kappa = sqrt(2 pi) (1 - 2^(-3/2)) and mu_min = lambda_min(Sigma^-1/2 Delta Sigma^-1/2):
  (a) a*mu_min >= b*kappa/d  =>  L(W) > L(0) for every W != 0;
  (b) a*mu_min <  b*kappa/d  =>  L(t W1) < L(0) for small t, W1 = e_1 q^T, q the bottom
      generalised eigenvector; and (L(tW1)-L(0))/t^2 -> (a*mu_min - b*kappa/d) q^T Sigma q.
S is evaluated straight from its definition (trapezoid rule in t on [-10,10], which is
spectrally accurate for these Gaussian-windowed integrands), NOT from the kernel formula used in
the proof; the kernel formula is cross-checked separately and only used inside the optimiser.
The average over u is exact for d=1, a periodic trapezoid rule for d=2 and a Gauss-Legendre x
trapezoid product rule on the sphere for d=3.
"""
import sys, math
import numpy as np
from scipy import integrate, optimize

rng = np.random.default_rng(51)
SQ2PI = math.sqrt(2 * math.pi)
KAPPA = SQ2PI * (1 - 2 ** (-1.5))
S0 = SQ2PI * (1 - math.sqrt(2) + 1 / math.sqrt(3))
TGRID = np.linspace(-10, 10, 401)
HT = TGRID[1] - TGRID[0]
ok = True


def fail(msg):
    global ok
    ok = False
    print("FAIL:", msg)


def directions(d):
    """Quadrature nodes/weights for the uniform probability measure on the unit sphere of R^d."""
    if d == 1:
        return np.array([[1.0], [-1.0]]), np.array([0.5, 0.5])
    if d == 2:
        K = 96
        th = 2 * np.pi * np.arange(K) / K
        return np.stack([np.cos(th), np.sin(th)], 1), np.full(K, 1.0 / K)
    if d == 3:
        zs, wz = np.polynomial.legendre.leggauss(20)
        K = 40
        ph = 2 * np.pi * np.arange(K) / K
        U, wt = [], []
        for z, w in zip(zs, wz):
            r = math.sqrt(1 - z * z)
            for p in ph:
                U.append([r * math.cos(p), r * math.sin(p), z])
                wt.append(w / 2 / K)
        return np.array(U), np.array(wt)
    raise ValueError


def S_def(Y, p):
    """S from its definition. Y: (K, m) atoms of the projected law for K directions, p: (m,)."""
    psi = np.einsum('kmg,m->kg', np.exp(1j * Y[:, :, None] * TGRID[None, None, :]), p)
    g = np.exp(-TGRID ** 2 / 2)
    integrand = np.abs(psi - g[None, :]) ** 2 * g[None, :]
    return HT * (integrand.sum(1) - 0.5 * (integrand[:, 0] + integrand[:, -1]))


def S_ker(Y, p):
    """S from the kernel (V-statistic) formula of Lemma 1."""
    D = Y[:, :, None] - Y[:, None, :]
    t1 = np.einsum('kij,i,j->k', np.exp(-D ** 2 / 2), p, p)
    t2 = np.exp(-Y ** 2 / 4) @ p
    return SQ2PI * t1 - 2 * math.sqrt(math.pi) * t2 + SQ2PI / math.sqrt(3)


class Instance:
    def __init__(self, n, d, m, identical_views=False, skew=False):
        self.n, self.d, self.m = n, d, m
        p = rng.dirichlet(np.ones(m) * (0.3 if skew else 2.0)) + 1e-3
        self.p = p / p.sum()
        X = rng.normal(size=(m, n)) * rng.uniform(0.3, 2.0, size=(1, n))
        if skew:
            X[0] *= 6.0
        X = X - self.p @ X                       # E x = 0
        Xp = X.copy() if identical_views else rng.uniform(0.2, 1.0) * X + rng.normal(size=(m, n)) * rng.uniform(0.2, 1.5)
        self.X, self.Xp = X, Xp
        self.Sigma = (X * self.p[:, None]).T @ X
        Dv = X - Xp
        self.Delta = (Dv * self.p[:, None]).T @ Dv
        w, V = np.linalg.eigh(self.Sigma)
        self.Sih = V @ np.diag(w ** -0.5) @ V.T
        mu, Q = np.linalg.eigh(self.Sih @ self.Delta @ self.Sih)
        self.mu_min = max(mu[0], 0.0)
        self.q = self.Sih @ Q[:, 0]              # q^T Sigma q = 1, q^T Delta q = mu_min
        self.U, self.wu = directions(d)

    def loss(self, W, a, b, S=S_def):
        W = np.asarray(W).reshape(self.d, self.n)
        lp = np.trace(W @ self.Delta @ W.T)
        Y = self.U @ W @ self.X.T                # (K, m)
        return a * lp + b * float(self.wu @ S(Y, self.p))


# ---- T1: definition of S vs adaptive quadrature vs kernel formula, 1-D laws -------------------
for _ in range(20):
    m = rng.integers(1, 7)
    p = rng.dirichlet(np.ones(m))
    y = rng.normal(size=m) * rng.uniform(0.1, 5)
    f = lambda t: abs(np.sum(p * np.exp(1j * t * y)) - math.exp(-t * t / 2)) ** 2 * math.exp(-t * t / 2)
    q_val = integrate.quad(f, -12, 12, limit=400, epsabs=1e-12, epsrel=1e-12)[0]
    s_d = S_def(y[None, :], p)[0]
    s_k = S_ker(y[None, :], p)[0]
    if abs(q_val - s_d) > 1e-8 or abs(s_d - s_k) > 1e-10:
        fail(f"T1 S evaluations disagree: quad={q_val}, trapezoid={s_d}, kernel={s_k}")
# value at complete collapse
if abs(S_def(np.zeros((1, 1)), np.ones(1))[0] - S0) > 1e-12:
    fail("T1 value of S at collapse")

# ---- T2: part (a), collapse is the unique global minimiser at and above the threshold ----------
nA = 0
for trial in range(36):
    n = int(rng.integers(1, 5)); d = int(rng.integers(1, 4)); m = n + int(rng.integers(1, 5))
    inst = Instance(n, d, m, skew=(trial % 4 == 3))
    if inst.mu_min < 1e-6:
        continue
    a = rng.uniform(0.2, 3.0)
    c = [1.0, 1.0, 1.3, 4.0][trial % 4]          # a*mu_min = c * b*kappa/d ; c = 1 is the exact threshold
    b = a * inst.mu_min * d / (KAPPA * c)
    L0 = inst.loss(np.zeros((d, n)), a, b)
    if abs(L0 - b * S0) > 1e-11:
        fail("T2 L(0) != b*s0")
    for scale in [1e-3, 1e-2, 0.1, 0.3, 1.0, 3.0, 8.0]:
        for _ in range(3):
            W = rng.normal(size=(d, n)) * scale
            if rng.random() < 0.3:               # rank-one W along the most dangerous direction
                W = np.outer(rng.normal(size=d), inst.q) * scale
            ymax = np.abs(W @ inst.X.T).max()
            if ymax > 20.0:                      # keep the t-quadrature of S well resolved
                W = W * (20.0 / ymax)
            gap = inst.loss(W, a, b) - L0
            if gap < -1e-11 or (scale >= 0.1 and gap <= 0):
                fail(f"T2 (a) violated: trial {trial} n={n} d={d} c={c} scale={scale} gap={gap}")
            nA += 1
    # direct numerical minimisation (kernel formula inside the optimiser, definition for the verdict)
    for _ in range(2):
        W0 = rng.normal(size=d * n) * rng.choice([0.05, 0.7, 2.0])
        res = optimize.minimize(lambda w: inst.loss(w, a, b, S_ker), W0, method="BFGS", options={"maxiter": 40})
        gap = inst.loss(res.x, a, b) - L0
        if gap < -1e-10:
            fail(f"T2 optimiser went below L(0): trial {trial} gap={gap}")

# ---- T3: part (b), below the threshold collapse is not a local minimum -------------------------
nB = 0
for trial in range(30):
    n = int(rng.integers(1, 5)); d = int(rng.integers(1, 4)); m = n + int(rng.integers(1, 5))
    ident = (trial % 6 == 5)                     # identical views: Delta = 0, mu_min = 0
    inst = Instance(n, d, m, identical_views=ident, skew=(trial % 5 == 4))
    a = rng.uniform(0.2, 3.0)
    c = [0.3, 0.9, 0.99][trial % 3]
    b = rng.uniform(0.2, 2.0) if inst.mu_min < 1e-9 else a * inst.mu_min * d / (KAPPA * c)
    coef = a * inst.mu_min - b * KAPPA / d       # predicted limit of (L(tW1)-L(0))/t^2  (q^T Sigma q = 1)
    W1 = np.zeros((d, n)); W1[0] = inst.q
    L0 = inst.loss(np.zeros((d, n)), a, b)
    for t in [3e-2, 1e-2, 3e-3, 1e-3]:
        gap = inst.loss(t * W1, a, b) - L0
        if not gap < 0:
            fail(f"T3 (b) no descent: trial {trial} c={c} t={t} gap={gap}")
        nB += 1
    ratio = (inst.loss(1e-3 * W1, a, b) - L0) / 1e-6
    if abs(ratio - coef) > 0.02 * abs(coef) + 1e-7:
        fail(f"T3 second-order coefficient: trial {trial} got {ratio}, predicted {coef}")
    # and the optimiser indeed finds a strictly better, non-collapsed point
    res = optimize.minimize(lambda w: inst.loss(w, a, b, S_ker), (0.5 * W1).ravel(), method="BFGS", options={"maxiter": 40})
    if not inst.loss(res.x, a, b) < L0:
        fail(f"T3 optimiser found nothing below L(0): trial {trial}")

# ---- T4: Gaussian data, d = 1: S = sqrt(2pi) * s(v) and the scalar problem ---------------------
s_t = lambda v: (1 + 2 * v) ** -0.5 - 2 * (2 + v) ** -0.5 + 3 ** -0.5
for v in [0.0, 1e-3, 0.3, 1.0, 2.5, 40.0]:
    f = lambda t: (math.exp(-v * t * t / 2) - math.exp(-t * t / 2)) ** 2 * math.exp(-t * t / 2)
    if abs(integrate.quad(f, -12, 12, epsabs=1e-13, epsrel=1e-13)[0] - SQ2PI * s_t(v)) > 1e-10:
        fail(f"T4 Gaussian closed form v={v}")
vs = np.concatenate([np.linspace(0, 5, 200001), np.linspace(5, 500, 20001)])
for mu in [0.05, 0.4, 1.3]:
    for c in [1.0, 1.2, 3.0, 0.999, 0.7, 0.2]:
        a = 1.0; b = a * mu / (KAPPA * c)
        F = a * mu * vs + b * SQ2PI * s_t(vs)
        k = int(np.argmin(F))
        if c >= 1.0 and k != 0:
            fail(f"T4 Gaussian d=1: collapse should be the global min (mu={mu}, c={c})")
        if c < 1.0 and not (k > 0 and F[k] < F[0]):
            fail(f"T4 Gaussian d=1: collapse should not be a minimum (mu={mu}, c={c})")

print(f"tests run: (a) random-W checks {nA}, (b) descent checks {nB}")
if ok:
    print("CHECK PASS")
    sys.exit(0)
print("CHECK FAIL")
sys.exit(1)
