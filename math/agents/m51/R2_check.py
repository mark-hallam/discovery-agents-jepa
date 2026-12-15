#!/usr/bin/env python3
"""R2_check.py -- numerical test of the STATEMENT of R2 (Gaussian data, linear LeJEPA, population
SIGReg): removing any generalised eigen-direction p (Delta p = mu Sigma p, p^T Sigma p = 1) from W,
W_t = W - t (W Sigma p) p^T, changes the loss by at least
    L(W) - L(W_t) >= (2t - t^2) (a mu - b kappa / d) |W Sigma p|^2,   strictly if W Sigma p != 0,
so directions with a mu >= b kappa / d are absent from every local minimiser, and the rank of a
local minimiser is at most k = #{i : a mu_i < b kappa / d}.
S_W(u) is computed from its definition with the exact Gaussian characteristic function
psi(t) = exp(-v t^2/2), v = u^T W Sigma W^T u, by a trapezoid rule in t (cross-checked against
adaptive quadrature and the closed form); the average over u is exact (d=1) or by quadrature.
"""
import sys, math
import numpy as np
from scipy import integrate, optimize

rng = np.random.default_rng(512)
SQ2PI = math.sqrt(2 * math.pi)
KAPPA = SQ2PI * (1 - 2 ** (-1.5))
TG = np.linspace(-10, 10, 401)
HT = TG[1] - TG[0]
GW = np.exp(-TG ** 2 / 2)
ok = True


def fail(msg):
    global ok
    ok = False
    print("FAIL:", msg)


def directions(d):
    if d == 1:
        return np.array([[1.0], [-1.0]]), np.array([0.5, 0.5])
    if d == 2:
        K = 128
        th = 2 * np.pi * np.arange(K) / K
        return np.stack([np.cos(th), np.sin(th)], 1), np.full(K, 1.0 / K)
    zs, wz = np.polynomial.legendre.leggauss(20)
    K = 40
    ph = 2 * np.pi * np.arange(K) / K
    U = np.array([[math.sqrt(1 - z * z) * math.cos(p), math.sqrt(1 - z * z) * math.sin(p), z] for z in zs for p in ph])
    wt = np.repeat(wz / 2 / K, K)
    return U, wt


def S_def(v):
    """S for a centred Gaussian projection of variance v (array), from the definition."""
    v = np.atleast_1d(v)
    f = (np.exp(-v[:, None] * TG[None, :] ** 2 / 2) - GW[None, :]) ** 2 * GW[None, :]
    return HT * (f.sum(1) - 0.5 * (f[:, 0] + f[:, -1]))


def S_closed(v):
    return SQ2PI * ((1 + 2 * v) ** -0.5 - 2 * (2 + v) ** -0.5 + 3 ** -0.5)


# T0: closed form vs definition vs adaptive quadrature
for v in [0.0, 1e-4, 0.2, 1.0, 3.7, 60.0]:
    f = lambda t: (math.exp(-v * t * t / 2) - math.exp(-t * t / 2)) ** 2 * math.exp(-t * t / 2)
    qv = integrate.quad(f, -12, 12, epsabs=1e-13, epsrel=1e-13)[0]
    if abs(qv - S_def(v)[0]) > 1e-10 or abs(qv - S_closed(v)) > 1e-10:
        fail(f"T0 closed form v={v}")


class Inst:
    def __init__(self, n, d):
        self.n, self.d = n, d
        A = rng.normal(size=(n, n)); self.Sigma = A @ A.T + 0.2 * np.eye(n)
        B = rng.normal(size=(n, n)) * rng.uniform(0.3, 1.5)
        if rng.random() < 0.3:                   # rank-deficient Delta (some mu = 0)
            B[:, 0] = 0
        self.Delta = B @ B.T
        w, V = np.linalg.eigh(self.Sigma)
        Sih = V @ np.diag(w ** -0.5) @ V.T
        self.mu, Q = np.linalg.eigh(Sih @ self.Delta @ Sih)
        self.mu = np.clip(self.mu, 0, None)
        self.P = Sih @ Q                         # columns p_i: Delta p = mu Sigma p, p^T Sigma p = 1
        self.U, self.wu = directions(d)

    def loss(self, W, a, b, S=S_def):
        W = np.asarray(W).reshape(self.d, self.n)
        v = np.einsum('ki,ij,kj->k', self.U, W @ self.Sigma @ W.T, self.U)
        return a * np.trace(W @ self.Delta @ W.T) + b * float(self.wu @ S(np.clip(v, 0, None)))


nI = 0
for trial in range(40):
    n = int(rng.integers(1, 6)); d = int(rng.integers(1, 4))
    inst = Inst(n, d)
    # sanity of the eigen-pairs
    if np.abs(inst.Delta @ inst.P - inst.Sigma @ inst.P * inst.mu).max() > 1e-8 or \
       np.abs(inst.P.T @ inst.Sigma @ inst.P - np.eye(n)).max() > 1e-8:
        fail("eigen-pairs"); continue
    a = rng.uniform(0.2, 3.0); b = rng.uniform(0.05, 5.0)
    if trial % 3 == 0 and inst.mu[-1] > 1e-6:    # put one direction exactly at the threshold
        j = int(rng.integers(0, n))
        if inst.mu[j] > 1e-6:
            b = a * inst.mu[j] * d / KAPPA
    thr = b * KAPPA / d
    # T1: the loss-decrease inequality, every eigen-direction, several W and t
    for scale in [1e-2, 0.2, 1.0, 4.0]:
        W = rng.normal(size=(d, n)) * scale
        LW = inst.loss(W, a, b)
        for i in range(n):
            p = inst.P[:, i]; c = W @ inst.Sigma @ p
            for t in [1.0, 0.5, 0.05]:
                Wt = W - t * np.outer(c, p)
                lhs = LW - inst.loss(Wt, a, b)
                rhs = (2 * t - t * t) * (a * inst.mu[i] - thr) * (c @ c)
                tol = 1e-11 * (1 + abs(LW))
                if lhs < rhs - tol:
                    fail(f"T1 inequality: trial {trial} i={i} t={t} lhs={lhs} rhs={rhs}")
                if scale >= 0.2 and not lhs > rhs:
                    fail(f"T1 strictness: trial {trial} i={i} t={t} lhs-rhs={lhs - rhs}")
                nI += 1
            if abs(np.linalg.norm((W - np.outer(c, p)) @ inst.Sigma @ p)) > 1e-9 * (1 + scale):
                fail("T1 projection does not remove the direction")
    # T2: numerical minimisers drop every super-threshold direction and obey the rank bound
    k = int(np.sum(a * inst.mu < thr - 1e-9))
    sup = [i for i in range(n) if a * inst.mu[i] >= thr + 1e-3 * thr]
    best = None
    for _ in range(3):
        W0 = rng.normal(size=d * n) * rng.choice([0.3, 1.0])
        res = optimize.minimize(lambda w: inst.loss(w, a, b, S_closed), W0, method="BFGS",
                                options={"maxiter": 150, "gtol": 1e-9})
        if best is None or res.fun < best.fun:
            best = res
    Wm = best.x.reshape(d, n)
    scale_m = 1 + np.linalg.norm(Wm)
    for i in sup:
        if np.linalg.norm(Wm @ inst.Sigma @ inst.P[:, i]) > 2e-3 * scale_m:
            fail(f"T2 minimiser keeps a super-threshold direction: trial {trial} i={i} "
                 f"norm={np.linalg.norm(Wm @ inst.Sigma @ inst.P[:, i])}")
    sv = np.linalg.svd(Wm, compute_uv=False)
    if int(np.sum(sv > 2e-3 * scale_m)) > min(d, n - len(sup)):
        fail(f"T2 rank bound: trial {trial} sv={sv} allowed={min(d, n - len(sup))}")
    if k == 0 and best.fun < inst.loss(np.zeros((d, n)), a, b, S_closed) - 1e-9:
        fail(f"T2 all directions super-threshold but optimiser beat collapse: trial {trial}")

# T3: scalar lemma s(v) - s(w) > -(1 - 2^-1.5)(v - w) for 0 <= w < v, 50-digit arithmetic
import mpmath as mp
mp.mp.dps = 50
st = lambda v: (1 + 2 * v) ** mp.mpf(-0.5) - 2 * (2 + v) ** mp.mpf(-0.5) + mp.mpf(3) ** mp.mpf(-0.5)
kt = 1 - mp.mpf(2) ** mp.mpf(-1.5)
grid = [mp.mpf(0)] + [mp.mpf(10) ** mp.mpf(e) for e in np.linspace(-8, 6, 57)]
for iv, v in enumerate(grid):
    for w in grid[:iv]:
        if not st(v) - st(w) + kt * (v - w) > 0:
            fail(f"T3 scalar lemma at v={v}, w={w}")

print(f"inequality instances checked: {nI}")
if ok:
    print("CHECK PASS")
    sys.exit(0)
print("CHECK FAIL")
sys.exit(1)
