#!/usr/bin/env python3
"""Numerical test of the STATEMENT of R1 (linear JEPA + coding-rate regulariser).

Part A (g = identity, general cross-moment), Part B (learned linear predictor, symmetric
cross-moment), Part C (rotation world counterexample), plus the corollaries (rank formulas,
rank_B >= rank_A, PCA-vs-JEPA example).  Closed forms are compared against direct
numerical minimisation of the objectives written from their definitions.
"""
import sys, time
import numpy as np
from scipy.optimize import minimize

T0 = time.time()
rng = np.random.default_rng(20261215)
FAIL = []

def check(cond, msg):
    if not cond:
        FAIL.append(msg)
        print("FAIL:", msg)

def sym_sqrt(S):
    w, U = np.linalg.eigh(S)
    return (U * np.sqrt(w)) @ U.T, (U / np.sqrt(w)) @ U.T

def tstar(c, mu, al):
    return max(0.0, mu / (2 * c) - 1 / al)

def h(c, mu, al):
    t = tstar(c, mu, al)
    return c * t - mu / 2 * np.log1p(al * t)

# ---------- objectives, straight from the definitions (second moments) ----------
def FA(W, Sig, C, mu, al):
    # E||Wx - Wx'||^2 = tr W (Sig + Sig - C - C^T) W^T ,  C = E[x x'^T]
    d = W.shape[0]
    pred = np.trace(W @ (2 * Sig - C - C.T) @ W.T)
    return pred - mu / 2 * np.linalg.slogdet(np.eye(d) + al * W @ Sig @ W.T)[1]

def FA_grad(W, Sig, C, mu, al):
    d = W.shape[0]
    return 2 * W @ (2 * Sig - C - C.T) - mu * al * np.linalg.solve(np.eye(d) + al * W @ Sig @ W.T, W @ Sig)

def FB(W, P, Sig, C, mu, al):
    # E||PWx - Wx'||^2 = tr(P W Sig W^T P^T) - 2 tr(P^T W C^T W^T) + tr(W Sig W^T)
    d = W.shape[0]
    G = W @ Sig @ W.T
    pred = np.trace(P @ G @ P.T) - 2 * np.trace(P.T @ W @ C.T @ W.T) + np.trace(G)
    return pred - mu / 2 * np.linalg.slogdet(np.eye(d) + al * G)[1]

def FB_grad(W, P, Sig, C, mu, al):
    d = W.shape[0]
    G = W @ Sig @ W.T
    gP = 2 * P @ G - 2 * W @ C.T @ W.T
    gW = 2 * P.T @ P @ W @ Sig - 2 * (P @ W @ C + P.T @ W @ C.T) + 2 * W @ Sig \
         - mu * al * np.linalg.solve(np.eye(d) + al * G, W @ Sig)
    return gW, gP

def minimise_A(Sig, C, mu, al, d, restarts=6):
    n = Sig.shape[0]
    best, bestW = np.inf, None
    f = lambda v: FA(v.reshape(d, n), Sig, C, mu, al)
    g = lambda v: FA_grad(v.reshape(d, n), Sig, C, mu, al).ravel()
    for _ in range(restarts):
        r = minimize(f, rng.normal(size=d * n), jac=g, method="BFGS", options=dict(maxiter=4000, gtol=1e-10))
        if r.fun < best:
            best, bestW = r.fun, r.x.reshape(d, n)
    return best, bestW

def minimise_B(Sig, C, mu, al, d, restarts=6):
    """Two direct minimisations of F_B.
    (1) joint BFGS over (W, P) from random starts.  NOTE: F_B has non-global local minima
        (collapsed coordinates with a bad predictor entry, see R2), so single runs may stop above
        the global minimum; every run is only required to stay >= the closed form.
    (2) BFGS over W of the profile F_B(W, P*(W)), where P*(W) is the exact least-squares predictor
        (F_B is a convex quadratic in P for fixed W), so min_W of the profile = min_{W,P} F_B.
    Returns (best value found, its W, list of joint-run values)."""
    n = Sig.shape[0]
    def fg(v):
        W = v[:d * n].reshape(d, n); P = v[d * n:].reshape(d, d)
        gW, gP = FB_grad(W, P, Sig, C, mu, al)
        return FB(W, P, Sig, C, mu, al), np.concatenate([gW.ravel(), gP.ravel()])
    joint = []
    best, bW = np.inf, None
    for _ in range(restarts):
        r = minimize(fg, rng.normal(size=d * n + d * d), jac=True, method="BFGS", options=dict(maxiter=4000, gtol=1e-10))
        joint.append(r.fun)
        if r.fun < best:
            best, bW = r.fun, r.x[:d * n].reshape(d, n)
    def prof(v):
        W = v.reshape(d, n)
        P = W @ C.T @ W.T @ np.linalg.pinv(W @ Sig @ W.T, rcond=1e-12)
        return FB(W, P, Sig, C, mu, al)
    for _ in range(3):
        r = minimize(prof, rng.normal(size=d * n), method="BFGS", options=dict(maxiter=4000, gtol=1e-9))
        if r.fun < best:
            best, bW = r.fun, r.x.reshape(d, n)
    return best, bW, joint

def random_instance(n, symmetric, rho_max=0.93):
    A = rng.normal(size=(n, n)); Sig = A @ A.T + 0.3 * np.eye(n)
    S12, Sm12 = sym_sqrt(Sig)
    K0 = rng.normal(size=(n, n))
    if symmetric:
        K0 = (K0 + K0.T) / 2
    K0 *= rng.uniform(0.5, rho_max) / np.linalg.norm(K0, 2)   # operator norm < 1: valid joint covariance
    C = S12 @ K0 @ S12                                          # C = E[x x'^T]
    return Sig, C, S12, Sm12

def closed_form_A(Sig, C, Sm12, mu, al, d):
    n = Sig.shape[0]
    K = Sm12 @ ((C + C.T) / 2) @ Sm12
    rho, Q = np.linalg.eigh(K); rho, Q = rho[::-1], Q[:, ::-1]      # descending
    m = min(d, n)
    c = 2 * (1 - rho)
    ts = np.array([tstar(ci, mu, al) for ci in c[:m]])
    val = sum(h(ci, mu, al) for ci in c[:m])
    Gstar = (Q[:, :m] * ts) @ Q[:, :m].T
    Wstar = np.zeros((d, n)); Wstar[:m] = (np.sqrt(ts)[:, None] * Q[:, :m].T) @ Sm12
    rank = min(d, n, int(np.sum(rho > 1 - mu * al / 4)))
    return val, ts, Gstar, Wstar, rank, rho

def closed_form_B(Sig, C, Sm12, mu, al, d):
    n = Sig.shape[0]
    K = Sm12 @ C @ Sm12
    rho, Q = np.linalg.eigh(K)
    o = np.argsort(-np.abs(rho)); rho, Q = rho[o], Q[:, o]          # by |rho| descending
    m = min(d, n)
    c = 1 - rho ** 2
    ts = np.array([tstar(ci, mu, al) for ci in c[:m]])
    val = sum(h(ci, mu, al) for ci in c[:m])
    Wstar = np.zeros((d, n)); Wstar[:m] = (np.sqrt(ts)[:, None] * Q[:, :m].T) @ Sm12
    Pstar = np.zeros((d, d)); Pstar[:m, :m] = np.diag(rho[:m])
    rank = min(d, n, int(np.sum(rho ** 2 > 1 - mu * al / 2)))
    return val, ts, Wstar, Pstar, rank, rho

# ============================ Part A ============================
nA = 0
for trial in range(14):
    n = int(rng.integers(2, 6)); d = int(rng.integers(1, n + 3))
    Sig, C, S12, Sm12 = random_instance(n, symmetric=(trial % 2 == 0))
    mu = rng.uniform(0.2, 2.0); al = rng.uniform(0.5, 8.0)
    val, ts, Gstar, Wstar, rank, rho = closed_form_A(Sig, C, Sm12, mu, al, d)
    # explicit minimiser attains the closed-form value
    check(abs(FA(Wstar, Sig, C, mu, al) - val) < 1e-9, f"A{trial}: explicit W* does not attain value")
    # lower bound at random points of several scales
    for s in (0.01, 0.3, 1.0, 3.0):
        for _ in range(40):
            W = s * rng.normal(size=(d, n))
            check(FA(W, Sig, C, mu, al) >= val - 1e-9, f"A{trial}: random W below closed-form minimum")
    # direct numerical minimisation
    num, Wn = minimise_A(Sig, C, mu, al, d)
    check(abs(num - val) < 1e-6 * (1 + abs(val)), f"A{trial}: numeric min {num} vs closed form {val}")
    # embedding covariance spectrum, rank, Gram matrix (generic instance: simple eigenvalues)
    ev = np.sort(np.linalg.eigvalsh(Wn @ Sig @ Wn.T))[::-1]
    tfull = np.zeros(d); tfull[:len(ts)] = ts
    check(np.max(np.abs(ev - tfull)) < 2e-3 * (1 + tfull.max()), f"A{trial}: spectrum mismatch {ev} vs {tfull}")
    check(int(np.sum(ev > 1e-3)) == rank, f"A{trial}: rank {int(np.sum(ev > 1e-3))} vs formula {rank}")
    Gn = S12 @ Wn.T @ Wn @ S12
    check(np.max(np.abs(Gn - Gstar)) < 5e-3 * (1 + tfull.max()), f"A{trial}: Gram matrix mismatch")
    nA += 1

# ============================ Part B ============================
nB = 0; n_joint_runs = 0; n_joint_global = 0
for trial in range(10):
    n = int(rng.integers(2, 5)); d = int(rng.integers(1, n + 2))
    Sig, C, S12, Sm12 = random_instance(n, symmetric=True)
    mu = rng.uniform(0.2, 2.0); al = rng.uniform(0.5, 8.0)
    val, ts, Wstar, Pstar, rank, rho = closed_form_B(Sig, C, Sm12, mu, al, d)
    check(abs(FB(Wstar, Pstar, Sig, C, mu, al) - val) < 1e-9, f"B{trial}: explicit (W*,P*) does not attain value")
    for s in (0.01, 0.3, 1.0, 3.0):
        for _ in range(40):
            W = s * rng.normal(size=(d, n)); P = rng.normal(size=(d, d))
            check(FB(W, P, Sig, C, mu, al) >= val - 1e-9, f"B{trial}: random (W,P) below closed-form minimum")
    num, Wn, joint = minimise_B(Sig, C, mu, al, d)
    check(abs(num - val) < 1e-6 * (1 + abs(val)), f"B{trial}: numeric min {num} vs closed form {val}")
    check(min(joint) >= val - 1e-8, f"B{trial}: a joint (W,P) run went below the closed form")
    n_joint_runs += len(joint); n_joint_global += sum(abs(v - val) < 1e-6 * (1 + abs(val)) for v in joint)
    ev = np.sort(np.linalg.eigvalsh(Wn @ Sig @ Wn.T))[::-1]
    tfull = np.zeros(d); tfull[:len(ts)] = ts
    check(np.max(np.abs(ev - tfull)) < 3e-3 * (1 + tfull.max()), f"B{trial}: spectrum mismatch {ev} vs {tfull}")
    check(int(np.sum(ev > 1e-3)) == rank, f"B{trial}: rank mismatch")
    # corollary: predictor never lowers the rank, and never raises the minimum
    valA, _, _, _, rankA, _ = closed_form_A(Sig, C, Sm12, mu, al, d)
    check(rank >= rankA, f"B{trial}: rank_B < rank_A")
    check(val <= valA + 1e-12, f"B{trial}: min F_B > min F_A")
    nB += 1

# ============================ edge cases ============================
# (i) all modes inactive: unique minimiser W = 0, value 0
n, d = 4, 3
Sig, C, S12, Sm12 = random_instance(n, symmetric=True, rho_max=0.6)
mu, al = 0.3, 1.0            # mu*al/4 = 0.075 < 1 - rho_1 ; mu*al/2 = 0.15 < 1 - rho^2
val, ts, Gstar, Wstar, rank, rho = closed_form_A(Sig, C, Sm12, mu, al, d)
check(val == 0 and rank == 0 and np.all(Wstar == 0), "edge(i): expected total collapse in A")
num, Wn = minimise_A(Sig, C, mu, al, d)
check(abs(num) < 1e-9 and np.linalg.norm(Wn) < 1e-3, "edge(i): numeric optimum is not W=0 (A)")
valB, tsB, WB, PB, rankB, _ = closed_form_B(Sig, C, Sm12, mu, al, d)
num, Wn, _ = minimise_B(Sig, C, mu, al, d)
check(valB == 0 and abs(num) < 1e-9 and np.linalg.norm(Wn) < 1e-3, "edge(i): numeric optimum is not W=0 (B)")
# (ii) ties: K = rho I  (C = rho Sig): every d-dim subspace optimal, value d*h
n, d, r0 = 4, 2, 0.8
A_ = rng.normal(size=(n, n)); Sig = A_ @ A_.T + np.eye(n); S12, Sm12 = sym_sqrt(Sig); C = r0 * Sig
mu, al = 1.0, 3.0
val, ts, Gstar, Wstar, rank, rho = closed_form_A(Sig, C, Sm12, mu, al, d)
check(abs(val - d * h(2 * (1 - r0), mu, al)) < 1e-12, "edge(ii): tie value")
num, Wn = minimise_A(Sig, C, mu, al, d)
check(abs(num - val) < 1e-7, "edge(ii): tie numeric min")
ev = np.linalg.eigvalsh(Wn @ Sig @ Wn.T)
check(np.max(np.abs(ev - ts[0])) < 1e-3, "edge(ii): tie spectrum")
# (iii) negative correlation: A ignores it, B uses it.  n = 2, Sig = I, K = diag(0.3, -0.9), d = 1
Sig = np.eye(2); C = np.diag([0.3, -0.9]); S12 = Sm12 = np.eye(2); mu, al = 1.0, 4.0
vA, tA, GA, WA, rA, _ = closed_form_A(Sig, C, Sm12, mu, al, 1)
vB, tB, WB, PB, rB, _ = closed_form_B(Sig, C, Sm12, mu, al, 1)
check(rA == 1 and abs(WA[0, 1]) < 1e-12 and abs(WA[0, 0]) > 0.1, "edge(iii): A should select e1 (rho = 0.3)")
check(rB == 1 and abs(WB[0, 0]) < 1e-12 and abs(WB[0, 1]) > 0.1 and PB[0, 0] < 0,
      "edge(iii): B should select the anti-correlated direction e2 with a negative predictor")
numA, WnA = minimise_A(Sig, C, mu, al, 1); numB, WnB, _ = minimise_B(Sig, C, mu, al, 1)
check(abs(numA - vA) < 1e-8 and abs(numB - vB) < 1e-8, "edge(iii): numeric minima")
check(abs(WnA[0, 1]) < 1e-3 * abs(WnA[0, 0]), "edge(iii): numeric optimum direction (A)")
check(abs(WnB[0, 0]) < 1e-3 * abs(WnB[0, 1]), "edge(iii): numeric optimum direction (B)")
# with mu*al/4 < 1 - 0.3 nothing is active in A (total collapse) while B keeps rank 1
mu2, al2 = 1.0, 2.0
check(closed_form_A(Sig, C, Sm12, mu2, al2, 1)[4] == 0 and closed_form_B(Sig, C, Sm12, mu2, al2, 1)[4] == 1,
      "edge(iii): rank_A = 0 < rank_B = 1 expected")
numA, WnA = minimise_A(Sig, C, mu2, al2, 1)
check(abs(numA) < 1e-10 and np.linalg.norm(WnA) < 1e-3, "edge(iii): A collapses numerically")

# ============================ sample-level test ============================
# Population = empirical distribution of a symmetrised sample; the loss is an actual average.
N, n, d = 400, 3, 2
s = rng.normal(size=(N, n)) @ np.diag([1.0, 0.7, 0.4])
x = s + rng.normal(size=(N, n)) * np.array([0.2, 0.9, 0.1]); xp = s + rng.normal(size=(N, n)) * np.array([0.2, 0.9, 0.1])
X = np.vstack([x, xp]); Xp = np.vstack([xp, x])           # exchangeable pair => equal marginals, symmetric C
Sig = X.T @ X / (2 * N); C = X.T @ Xp / (2 * N)
S12, Sm12 = sym_sqrt(Sig); mu, al = 0.8, 5.0
def FA_samples(W):
    Z, Zp = X @ W.T, Xp @ W.T
    return np.mean(np.sum((Z - Zp) ** 2, 1)) - mu / 2 * np.linalg.slogdet(np.eye(d) + al * (Z.T @ Z) / (2 * N))[1]
def FB_samples(W, P):
    Z, Zp = X @ W.T, Xp @ W.T
    return np.mean(np.sum((Z @ P.T - Zp) ** 2, 1)) - mu / 2 * np.linalg.slogdet(np.eye(d) + al * (Z.T @ Z) / (2 * N))[1]
vA, _, _, WA, _, _ = closed_form_A(Sig, C, Sm12, mu, al, d)
vB, _, WB, PB, _, _ = closed_form_B(Sig, C, Sm12, mu, al, d)
check(abs(FA_samples(WA) - vA) < 1e-9, "samples: A value at W*")
check(abs(FB_samples(WB, PB) - vB) < 1e-9, "samples: B value at (W*,P*)")
rA_ = minimize(lambda v: FA_samples(v.reshape(d, n)), rng.normal(size=d * n), method="BFGS", options=dict(gtol=1e-9))
check(abs(rA_.fun - vA) < 1e-6, f"samples: A numeric min {rA_.fun} vs {vA}")
rB_ = minimize(lambda v: FB_samples(v[:d * n].reshape(d, n), v[d * n:].reshape(d, d)), rng.normal(size=d * n + d * d),
               method="BFGS", options=dict(gtol=1e-9))
check(abs(rB_.fun - vB) < 1e-6, f"samples: B numeric min {rB_.fun} vs {vB}")

# ============================ Part C: rotation world ============================
for (r0, th, mu, al) in [(0.9, 0.7, 1.0, 5.0), (1.0, np.pi / 2, 1.0, 1.5), (0.95, np.pi / 2, 0.5, 4.0),
                         (1.0, np.pi / 2, 1.0, 6.0), (0.8, 2.5, 1.3, 3.0), (0.99, 1.2, 0.7, 2.0)]:
    Sig = np.eye(2); Rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    C = (r0 * Rot).T                                   # E[x' x^T] = r0 Rot  =>  C = E[x x'^T] = r0 Rot^T
    cC = 1 - (r0 * np.cos(th)) ** 2
    pred = h(cC, mu, al)
    num, Wn, _ = minimise_B(Sig, C, mu, al, 1, restarts=8)
    check(abs(num - pred) < 1e-7, f"C: numeric min {num} vs h(1-rho^2 cos^2) = {pred} (rho={r0}, th={th})")
    check(abs(np.sum(Wn ** 2) - tstar(cC, mu, al)) < 1e-3, "C: |w|^2 mismatch")
    # singular values of the whitened cross-moment are both r0, so the symmetric-case formula would give h(1-r0^2)
    sv = np.linalg.svd(C, compute_uv=False)
    check(np.allclose(sv, r0), "C: singular values")
    if r0 < 1 and abs(np.cos(th)) < 1 and 1 - r0 ** 2 < mu * al / 2:
        check(pred > h(1 - r0 ** 2, mu, al) + 1e-9, "C: value should be strictly above the CCA value")
    if abs(np.cos(th)) < 1e-12 and mu * al <= 2:
        check(pred == 0 and np.linalg.norm(Wn) < 1e-3, "C: quarter turn should collapse when mu*alpha <= 2")
    # Monte Carlo sanity of the moment model x' = r0 Rot x + sqrt(1-r0^2) eps
    xs = rng.normal(size=(200000, 2)); xps = r0 * xs @ Rot.T + np.sqrt(max(0, 1 - r0 ** 2)) * rng.normal(size=(200000, 2))
    check(np.max(np.abs(xps.T @ xps / 200000 - np.eye(2))) < 0.02 and np.max(np.abs(xps.T @ xs / 200000 - r0 * Rot)) < 0.02,
          "C: Monte Carlo moments")

# ============================ PCA vs JEPA example (Corollary 3) ============================
a = np.array([1.0, 0.5]); b = np.array([0.1, 2.0])     # signal / noise variances on e1, e2
Sig = np.diag(a + b); C = np.diag(a); S12, Sm12 = sym_sqrt(Sig); mu, al = 1.0, 4.0
vA, tA, GA, WA, rA, rho = closed_form_A(Sig, C, Sm12, mu, al, 1)
check(np.allclose(sorted(rho), sorted(a / (a + b))), "PCA example: rho = a/(a+b)")
check(abs(WA[0, 1]) < 1e-12 and abs(WA[0, 0]) > 0.1, "PCA example: JEPA should select e1")
check(np.argmax(np.diag(Sig)) == 1, "PCA example: PCA should select e2")
num, Wn = minimise_A(Sig, C, mu, al, 1)
check(abs(num - vA) < 1e-8 and abs(Wn[0, 1]) < 1e-3 * abs(Wn[0, 0]), "PCA example: numeric optimum direction")

print(f"joint (W,P) BFGS runs reaching the global minimum of F_B: {n_joint_global}/{n_joint_runs} (others stop at non-global local minima, never below)")
print(f"Part A instances: {nA}, Part B instances: {nB}, time {time.time() - T0:.1f}s")
if FAIL:
    print(f"CHECK FAIL ({len(FAIL)} failures)")
    sys.exit(1)
print("CHECK PASS")
sys.exit(0)
