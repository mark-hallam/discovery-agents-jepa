#!/usr/bin/env python3
"""R1_check.py -- numerical test of the STATEMENT of R1 (reverse water-filling law for
linear JEPA with a coding-rate regulariser).  Run: python3 -I R1_check.py"""
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import sqrtm, eigh

rng = np.random.default_rng(20261215)
FAIL = []

def check(cond, msg):
    if not cond:
        FAIL.append(msg)
        print("FAIL:", msg)

def loss(W, D, Sig, mu, al):
    d = W.shape[0]
    s, ld = np.linalg.slogdet(np.eye(d) + al * W @ Sig @ W.T)
    return np.trace(W @ D @ W.T) - 0.5 * mu * ld

def grad(W, D, Sig, mu, al):
    d = W.shape[0]
    K = W @ Sig @ W.T
    return 2 * W @ D - mu * al * np.linalg.solve(np.eye(d) + al * K, W @ Sig)

def closed_form(D, Sig, mu, al, d):
    """returns (min value, W*, v, m, Q, Sig^{-1/2})"""
    lam, E = eigh(Sig)
    Sih = E @ np.diag(lam ** -0.5) @ E.T
    M = Sih @ D @ Sih
    M = 0.5 * (M + M.T)
    m, Q = eigh(M)                      # ascending
    tau = mu * al / 2
    md = m[:d]
    v = np.maximum(mu / (2 * md) - 1 / al, 0.0)
    h = np.where(md < tau, mu / 2 - md / al - 0.5 * mu * np.log(tau / md), 0.0)
    W = np.diag(np.sqrt(v)) @ Q[:, :d].T @ Sih
    return h.sum(), W, v, m, Q, Sih

def rand_spd(n, lo=0.2, hi=3.0):
    A = rng.standard_normal((n, n))
    Qm, _ = np.linalg.qr(A)
    return Qm @ np.diag(rng.uniform(lo, hi, n)) @ Qm.T

def numeric_min(D, Sig, mu, al, d, n, restarts=3):
    best = np.inf
    f = lambda w: loss(w.reshape(d, n), D, Sig, mu, al)
    g = lambda w: grad(w.reshape(d, n), D, Sig, mu, al).ravel()
    for _ in range(restarts):
        w0 = rng.standard_normal(d * n) * rng.choice([0.1, 1.0, 3.0])
        r = minimize(f, w0, jac=g, method="L-BFGS-B", options={"maxiter": 5000, "ftol": 1e-15, "gtol": 1e-10})
        best = min(best, r.fun)
    return best

# ---------- Test 1: random instances, closed form vs direct numerical optimisation ----------
ncase = 0
for trial in range(8):
    n = int(rng.integers(2, 7)); d = int(rng.integers(1, n + 1))
    Sig = rand_spd(n)
    D = rand_spd(n, 0.05, 2.0)
    mu = float(rng.uniform(0.3, 3.0)); al = float(rng.uniform(0.3, 6.0))
    val, W, v, m, Q, Sih = closed_form(D, Sig, mu, al, d)
    tau = mu * al / 2
    # (a) value attained by W*
    check(abs(loss(W, D, Sig, mu, al) - val) < 1e-9, f"t1 value at W* trial {trial}")
    # W* is a critical point
    check(np.linalg.norm(grad(W, D, Sig, mu, al)) < 1e-8, f"t1 grad at W* trial {trial}")
    # direct optimisation agrees with the closed-form minimum
    nm = numeric_min(D, Sig, mu, al, d, n)
    check(abs(nm - val) < 1e-6 * (1 + abs(val)), f"t1 numeric min {nm} vs closed form {val} trial {trial}")
    # nothing goes below: random W
    for _ in range(100):
        Wr = rng.standard_normal((d, n)) * rng.choice([0.01, 0.3, 1.0, 5.0])
        check(loss(Wr, D, Sig, mu, al) >= val - 1e-9, f"t1 random W below min trial {trial}")
    # rank law
    r = int(np.sum(m[:d] < tau))
    check(np.linalg.matrix_rank(W, tol=1e-9) == r, f"t1 rank law trial {trial}")
    # spectrum of K at W* and error-whitening identity (e)
    K = W @ Sig @ W.T
    check(np.allclose(np.sort(np.linalg.eigvalsh(K)), np.sort(v), atol=1e-9), f"t1 spectrum trial {trial}")
    Eerr = W @ D @ W.T
    tgt = np.where(m[:d] < tau, mu / 2 - m[:d] / al, 0.0)
    check(np.allclose(np.sort(np.linalg.eigvalsh(Eerr)), np.sort(tgt), atol=1e-9), f"t1 error spectrum trial {trial}")
    ncase += 1

# ---------- Test 2: converse -- numerically found minimisers have the predicted spectrum and row space ----------
for trial in range(4):
    n = int(rng.integers(3, 6)); d = int(rng.integers(1, n))
    Sig = rand_spd(n); D = rand_spd(n, 0.05, 2.0)
    mu = float(rng.uniform(0.5, 3.0)); al = float(rng.uniform(1.0, 6.0))
    val, Ws, v, m, Q, Sih = closed_form(D, Sig, mu, al, d)
    tau = mu * al / 2
    r = int(np.sum(m[:d] < tau))
    f = lambda w: loss(w.reshape(d, n), D, Sig, mu, al)
    g = lambda w: grad(w.reshape(d, n), D, Sig, mu, al).ravel()
    best = None
    for _ in range(3):
        res = minimize(f, rng.standard_normal(d * n), jac=g, method="BFGS", options={"gtol": 1e-11, "maxiter": 20000})
        if best is None or res.fun < best.fun:
            best = res
    W = best.x.reshape(d, n)
    check(abs(best.fun - val) < 1e-7, f"t2 min value trial {trial}")
    K = W @ Sig @ W.T
    check(np.allclose(np.sort(np.linalg.eigvalsh(K)), np.sort(v), atol=1e-4), f"t2 spectrum of numeric minimiser trial {trial}")
    # row space of W Sig^{1/2} equals span(q_1..q_r)
    Sh = np.linalg.inv(Sih)
    V = W @ Sh
    if r > 0:
        Qr = Q[:, :r]
        resid = np.linalg.norm(V - V @ Qr @ Qr.T)
        check(resid < 1e-3 * (1 + np.linalg.norm(V)), f"t2 row space trial {trial} resid {resid}")
        check(np.linalg.matrix_rank(V, tol=1e-3) == r, f"t2 rank trial {trial}")
    else:
        check(np.linalg.norm(W) < 1e-3, f"t2 collapse trial {trial}")

# ---------- Test 3: complete-collapse threshold (c) ----------
for trial in range(4):
    n = int(rng.integers(2, 6)); d = int(rng.integers(1, n + 1))
    Sig = rand_spd(n); D = rand_spd(n, 0.5, 2.0)
    _, _, _, m, _, _ = closed_form(D, Sig, 1.0, 1.0, d)
    al = 1.3
    for factor, collapsed in [(0.5, True), (0.999, True), (1.02, False)]:
        mu = factor * 2 * m[0] / al          # tau = factor * m_1
        val, W, v, mm, Q, Sih = closed_form(D, Sig, mu, al, d)
        nm = numeric_min(D, Sig, mu, al, d, n, restarts=2)
        if collapsed:
            check(abs(val) < 1e-14 and np.linalg.norm(W) == 0, f"t3 closed form should be collapse trial {trial}")
            check(nm > -1e-9, f"t3 numeric min should be >= 0, got {nm}")
            for _ in range(200):
                Wr = rng.standard_normal((d, n)) * rng.choice([1e-3, 0.05, 0.5, 3.0])
                check(loss(Wr, D, Sig, mu, al) > 0, "t3 W=0 must be the unique minimiser")
        else:
            check(val < -1e-9 and nm < -1e-9 and abs(nm - val) < 1e-7, f"t3 just above threshold must not collapse {val} {nm}")

# exact threshold tau = m_1 (exact arithmetic instance): still complete collapse
Sig = np.eye(3); D = np.diag([1.0, 2.0, 5.0]); mu, al = 1.0, 2.0      # tau = 1 = m_1
val, W, v, m, Q, Sih = closed_form(D, Sig, mu, al, 2)
check(val == 0 and np.linalg.norm(W) == 0, "t3 exact threshold closed form")
for _ in range(2000):
    Wr = rng.standard_normal((2, 3)) * rng.choice([1e-3, 0.05, 0.5, 3.0])
    check(loss(Wr, D, Sig, mu, al) > 0, "t3 exact threshold: W=0 unique minimiser")

# ---------- Test 4: m_1 = 0 gives inf L = -infinity (d) ----------
n, d = 4, 2
Sig = rand_spd(n)
u = rng.standard_normal(n); u /= np.linalg.norm(u)
B = rng.standard_normal((n, n - 1))
B = B - np.outer(u, u @ B)
D = B @ B.T                               # D u = 0
vals = []
for t in [1e1, 1e3, 1e5, 1e7]:
    W = np.zeros((d, n)); W[0] = t * u
    vals.append(loss(W, D, Sig, 1.0, 1.0))
check(all(vals[i + 1] < vals[i] - 1 for i in range(3)) and vals[-1] < -10, f"t4 unbounded below {vals}")

# ---------- Test 5: exchangeable additive-noise model, canonical correlations, isotropic noise = PCA (f) ----------
for trial in range(5):
    n = int(rng.integers(3, 7)); d = int(rng.integers(1, n))
    S = rand_spd(n, 0.1, 4.0)
    sig2 = float(rng.uniform(0.3, 1.5))
    Sig = S + sig2 * np.eye(n); D = 2 * sig2 * np.eye(n)
    mu = float(rng.uniform(1.0, 3.0)); al = float(rng.uniform(2.0, 8.0))
    val, W, v, m, Q, Sih = closed_form(D, Sig, mu, al, d)
    tvar = np.sort(np.linalg.eigvalsh(Sig))[::-1]           # PCA eigenvalues, descending
    v_pred = np.maximum(mu * tvar[:d] / (4 * sig2) - 1 / al, 0.0)
    check(np.allclose(v, v_pred, atol=1e-9), f"t5 affine-in-PCA-eigenvalue variances trial {trial}")
    r = int(np.sum(v_pred > 0))
    if r > 0:
        lam, E = eigh(Sig)
        Ptop = E[:, ::-1][:, :r]
        check(np.linalg.norm(W - W @ Ptop @ Ptop.T) < 1e-8, f"t5 row space = PCA-r subspace trial {trial}")
    # canonical-correlation form m_i = 2(1-rho_i)
    rho = np.sort(np.linalg.eigvalsh(Sih @ S @ Sih))[::-1]
    check(np.allclose(m, 2 * (1 - rho), atol=1e-9), f"t5 m=2(1-rho) trial {trial}")

# ---------- Test 6: explicit example (g): selected direction orthogonal to PCA's ----------
S = np.diag([0.01, 1.0]); N = np.diag([1e-4, 1.0])
Sig = S + N; D = 2 * N
mu, al = 1.0, 4.0
val, W, v, m, Q, Sih = closed_form(D, Sig, mu, al, 1)
check(abs(W[0, 1]) < 1e-12 and abs(W[0, 0]) > 1, "t6 JEPA picks e1")
lam, E = eigh(Sig)
check(abs(E[0, -1]) < 1e-12, "t6 PCA picks e2")
nm = numeric_min(D, Sig, mu, al, 1, 2, restarts=6)
check(abs(nm - val) < 1e-7 * (1 + abs(val)), f"t6 numeric min {nm} vs {val}")

# ---------- Test 7: Monte-Carlo sanity: sample-based loss from actual paired views matches the population formula ----------
n, d = 4, 2
S = rand_spd(n, 0.2, 3.0); N = rand_spd(n, 0.1, 1.0)
Ls = np.linalg.cholesky(S); Ln = np.linalg.cholesky(N)
T = 200000
s = rng.standard_normal((T, n)) @ Ls.T
x = s + rng.standard_normal((T, n)) @ Ln.T
xp = s + rng.standard_normal((T, n)) @ Ln.T
mu, al = 1.5, 3.0
val, W, v, m, Q, Sih = closed_form(2 * N, S + N, mu, al, d)
z, zp = x @ W.T, xp @ W.T
Lmc = np.mean(np.sum((z - zp) ** 2, axis=1)) - 0.5 * mu * np.linalg.slogdet(np.eye(d) + al * (z.T @ z) / T)[1]
check(abs(Lmc - val) < 0.03 * (1 + abs(val)), f"t7 Monte Carlo {Lmc} vs closed form {val}")

if FAIL:
    print(f"CHECK FAIL ({len(FAIL)} failures)")
    sys.exit(1)
print(f"random instances tested: {ncase}; all tests passed")
print("CHECK PASS")
sys.exit(0)
