#!/usr/bin/env python3
"""Numerical test of the STATEMENT of R1 (innovation trade-off for shared-encoder whitened linear JEPA).
Run: python3 -I R1_check.py   -> prints CHECK PASS and exits 0 iff all tests pass."""
import sys
import numpy as np
from scipy.optimize import minimize

rng = np.random.default_rng(20261215)
fails = []

def check(name, cond, info=""):
    if not cond:
        fails.append(name + " " + str(info))
        print("FAIL", name, info)

def joint_cov(K):
    n = K.shape[0]
    return np.block([[np.eye(n), K.T], [K, np.eye(n)]])   # Cov of (x, x'), K = E[x' x^T]

def pop_loss(W, P, K):
    """E||P W x - W x'||^2 computed generically from the joint covariance (no use of the theorem)."""
    M = np.hstack([P @ W, -W])
    return float(np.trace(M @ joint_cov(K) @ M.T))

def rand_K(n):
    A = rng.standard_normal((n, n))
    return A / np.linalg.norm(A, 2) * rng.uniform(0.2, 1.0)   # ||K||_op <= 1 so joint cov is PSD

def rand_stiefel(d, n):
    Q, _ = np.linalg.qr(rng.standard_normal((n, d)))
    return Q.T                                                # W with W W^T = I_d

def shift(n):
    return np.diag(np.ones(n - 1), 1) if n > 1 else np.zeros((1, 1))

# ---------- (A) reduction: min_P L(W,P) = d - ||W K W^T||_F^2, attained at P = W K W^T ----------
for trial in range(12):
    n = int(rng.integers(2, 7)); d = int(rng.integers(1, n + 1))
    K = rand_K(n); W = rand_stiefel(d, n)
    closed = d - np.sum((W @ K @ W.T) ** 2)
    r = minimize(lambda v: pop_loss(W, v.reshape(d, d), K), rng.standard_normal(d * d), method="BFGS",
                 options={"gtol": 1e-10})
    check("A numeric min over P", abs(r.fun - closed) < 1e-6, (r.fun, closed))
    check("A argmin", np.allclose(r.x.reshape(d, d), W @ K @ W.T, atol=1e-4))
    check("A value at P*", abs(pop_loss(W, W @ K @ W.T, K) - closed) < 1e-10)
    # Monte Carlo with actual samples (Gaussian world)
    if trial < 3:
        L = np.linalg.cholesky(joint_cov(K) + 1e-12 * np.eye(2 * n))
        Z = rng.standard_normal((400000, 2 * n)) @ L.T
        x, xp = Z[:, :n], Z[:, n:]
        P = W @ K @ W.T
        mc = np.mean(np.sum((x @ W.T @ P.T - xp @ W.T) ** 2, axis=1))
        check("A Monte Carlo", abs(mc - closed) < 0.02 * max(1, d), (mc, closed))

# ---------- (B) d = 1, general K: min loss = 1 - rho(S)^2, S = (K+K^T)/2 ----------
def min_d1(K, constraint_last_zero=False, starts=20):
    n = K.shape[0]
    best = (np.inf, None, None)
    for _ in range(starts):
        v0 = rng.standard_normal(n + 1)
        def f(v):
            w = v[:n].copy()
            if constraint_last_zero:
                w[-1] = 0.0
            nw = np.linalg.norm(w)
            if nw < 1e-12:
                return 10.0
            w = w / nw
            return pop_loss(w[None, :], np.array([[v[n]]]), K)
        r = minimize(f, v0, method="BFGS", options={"gtol": 1e-11})
        if r.fun < best[0]:
            w = r.x[:n].copy()
            if constraint_last_zero:
                w[-1] = 0.0
            best = (r.fun, w / np.linalg.norm(w), r.x[n])
    return best

for trial in range(10):
    n = int(rng.integers(2, 7)); K = rand_K(n)
    S = (K + K.T) / 2
    ev, V = np.linalg.eigh(S)
    rho = np.max(np.abs(ev))
    val, w, p = min_d1(K)
    check("B value", abs(val - (1 - rho ** 2)) < 1e-7, (val, 1 - rho ** 2))
    q = w @ S @ w
    check("B optimiser is eigenvector with |eig|=rho", np.linalg.norm(S @ w - q * w) < 1e-3 and abs(abs(q) - rho) < 1e-5)
    check("B optimal p = w^T S w", abs(p - q) < 1e-4)
    # no unit w and p do better (random search)
    for _ in range(200):
        ww = rng.standard_normal(n); ww /= np.linalg.norm(ww)
        pp = rng.standard_normal()
        check("B lower bound random", pop_loss(ww[None, :], np.array([[pp]]), K) >= 1 - rho ** 2 - 1e-12)
# antisymmetric K (pure rotation part): every 1-d encoder has loss >= 1
G = rng.standard_normal((4, 4)); G = G - G.T; G /= np.linalg.norm(G, 2)
check("B antisymmetric K", abs(min_d1(G)[0] - 1.0) < 1e-8)

# ---------- (C) delay line ----------
for n in range(2, 13):
    J = shift(n); th = np.pi / (n + 1)
    closed = np.sin(th) ** 2
    starts = 16 if n <= 8 else 8
    val, w, p = min_d1(J, starts=starts)
    check("C min loss sin^2(pi/(n+1))", abs(val - closed) < 1e-7, (n, val, closed))
    i = np.arange(1, n + 1)
    v1 = np.sqrt(2 / (n + 1)) * np.sin(i * th)
    vn = v1 * (-1.0) ** (i + 1)
    check("C half-sine has unit norm", abs(v1 @ v1 - 1) < 1e-12)
    d1 = min(np.linalg.norm(w - v1), np.linalg.norm(w + v1))
    dn = min(np.linalg.norm(w - vn), np.linalg.norm(w + vn))
    check("C optimiser is +-half-sine or +-alternating half-sine", min(d1, dn) < 1e-3, (n, d1, dn))
    check("C optimal p = +-cos", abs(abs(p) - np.cos(th)) < 1e-4)
    check("C loss at claimed optimum 1", abs(pop_loss(v1[None, :], np.array([[np.cos(th)]]), J) - closed) < 1e-12)
    check("C loss at claimed optimum 2", abs(pop_loss(vn[None, :], np.array([[-np.cos(th)]]), J) - closed) < 1e-12)
    check("C weight on unpredictable coordinate", abs(w[-1] ** 2 - 2 / (n + 1) * np.sin(th) ** 2) < 1e-4)
    # erased class: w_n = 0
    vale, we, pe = min_d1(J, constraint_last_zero=True, starts=starts)
    check("C erased min loss sin^2(pi/n)", abs(vale - np.sin(np.pi / n) ** 2) < 1e-7, (n, vale))
    gap = np.sin(np.pi / (n * (n + 1))) * np.sin((2 * n + 1) * np.pi / (n * (n + 1)))
    check("C price of erasing", abs((vale - val) - gap) < 1e-6 and gap > 0)
    # two separate encoders: context e_2, target e_1, p = 1 -> loss 0
    M = np.zeros((1, 2 * n)); M[0, 1] = 1.0; M[0, n] = -1.0
    check("C two-encoder zero loss", abs((M @ joint_cov(J) @ M.T).item()) < 1e-12)
    # eigenvalue check of the symmetric part (independent linear algebra)
    ev = np.linalg.eigvalsh((J + J.T) / 2)
    check("C spectrum", np.allclose(np.sort(ev), np.sort(np.cos(np.arange(1, n + 1) * th)), atol=1e-12))

# exact value n = 2: 3/4, optimiser (1,1)/sqrt2 puts weight 1/2 on pure noise; erasing gives loss 1
val, w, p = min_d1(shift(2))
check("C n=2 value 3/4", abs(val - 0.75) < 1e-8)
check("C n=2 weight 1/2", abs(w[1] ** 2 - 0.5) < 1e-4)

# large n via eigen-solver
for n in (50, 300):
    J = shift(n); ev = np.linalg.eigvalsh((J + J.T) / 2)
    check("C large n", abs((1 - np.max(np.abs(ev)) ** 2) - np.sin(np.pi / (n + 1)) ** 2) < 1e-10)

# Monte Carlo on the actual two-futures world: fair-coin innovations s_t = +-1
for n in (2, 3, 5):
    N = 600000
    s = rng.integers(0, 2, size=(N, n + 1)) * 2.0 - 1.0
    x, xp = s[:, :n], s[:, 1:]
    th = np.pi / (n + 1); i = np.arange(1, n + 1)
    v1 = np.sqrt(2 / (n + 1)) * np.sin(i * th)
    mc = np.mean((np.cos(th) * (x @ v1) - xp @ v1) ** 2)
    check("C Monte Carlo fair coin at optimum", abs(mc - np.sin(th) ** 2) < 0.01, (n, mc))
    # random encoders/predictors never beat the bound (empirical loss, tolerance for MC error)
    for _ in range(20):
        ww = rng.standard_normal(n); ww /= np.linalg.norm(ww); pp = rng.uniform(-1.5, 1.5)
        mc = np.mean((pp * (x @ ww) - xp @ ww) ** 2)
        check("C Monte Carlo lower bound", mc >= np.sin(th) ** 2 - 0.01, (n, mc))
    # x'_n is independent of x (empirical correlation ~ 0), x'_i = x_{i+1} exactly
    check("C structure", np.array_equal(xp[:, :-1], x[:, 1:]) and np.max(np.abs(xp[:, -1] @ x / N)) < 0.01)

if fails:
    print("CHECK FAIL", len(fails))
    sys.exit(1)
print("CHECK PASS")
sys.exit(0)
