#!/usr/bin/env python3
"""Numerical test of the STATEMENT of R2: with a learned linear predictor, complete collapse
(W = 0, P0) is a non-global local minimiser of linear JEPA + coding-rate (and + VICReg-type)
objectives whenever kappa(P0) exceeds the threshold; without predictor it never is unless global."""
import sys, time
import numpy as np
from scipy.optimize import minimize

T0 = time.time()
rng = np.random.default_rng(1215)
FAIL = []
def check(cond, msg):
    if not cond:
        FAIL.append(msg); print("FAIL:", msg)

def sym_sqrt(S):
    w, U = np.linalg.eigh(S)
    return (U * np.sqrt(w)) @ U.T, (U / np.sqrt(w)) @ U.T

def instance(n, symmetric, kap):
    A = rng.normal(size=(n, n)); Sig = A @ A.T + 0.3 * np.eye(n)
    S12, Sm12 = sym_sqrt(Sig)
    K = rng.normal(size=(n, n))
    if symmetric: K = (K + K.T) / 2
    K *= kap / np.linalg.norm(K, 2)
    return Sig, S12 @ K @ S12, K, S12, Sm12            # C = E[x x'^T], K = Sig^-1/2 C Sig^-1/2

def Lpred(W, P, Sig, C):                               # E||P W x - W x'||^2 from second moments
    G = W @ Sig @ W.T
    return np.trace(P @ G @ P.T) - 2 * np.trace(P.T @ W @ C.T @ W.T) + np.trace(G)
def FB(W, P, Sig, C, mu, al):
    d = W.shape[0]
    return Lpred(W, P, Sig, C) - mu / 2 * np.linalg.slogdet(np.eye(d) + al * W @ Sig @ W.T)[1]
def FV(W, P, Sig, C, lam):
    d = W.shape[0]
    return Lpred(W, P, Sig, C) + lam * np.linalg.norm(W @ Sig @ W.T - np.eye(d), 'fro') ** 2
def kappa(P, K):
    """smallest eigenvalue of the quadratic form V -> E||P V xi - V xi'||^2 on R^{d x n} (Frobenius-unit V),
    and a minimising V.  vec is column-major: tr(V^T A V B) = vec(V)^T (B^T kron A) vec(V)."""
    d, n = P.shape[0], K.shape[0]
    H = np.kron(np.eye(n), P.T @ P) - (np.kron(K, P.T) + np.kron(K.T, P)) + np.eye(n * d)
    w, U = np.linalg.eigh((H + H.T) / 2)
    return w[0], U[:, 0].reshape(n, d).T, H

for trial in range(24):
    n = int(rng.integers(1, 5)); d = int(rng.integers(1, 5))
    symmetric = (trial % 2 == 0)
    kap = rng.uniform(0.3, 0.95)
    Sig, C, K, S12, Sm12 = instance(n, symmetric, kap)
    gam = 1 - kap
    mu = rng.uniform(0.2, 2.0); al = rng.uniform(0.5, 6.0); lam = rng.uniform(0.1, 1.5)
    thrB, thrV = mu * al / 2, 2 * lam

    # --- (a) the two global inequalities, and kappa(P) >= gamma (1 + sigma_min(P)^2) ---
    for _ in range(60):
        P = rng.normal(size=(d, d)) * rng.choice([0.2, 1.0, 3.0]); W = rng.normal(size=(d, n)) * rng.choice([0.05, 0.5, 2.0])
        smin2 = np.linalg.svd(P, compute_uv=False)[-1] ** 2
        tau = np.trace(W @ Sig @ W.T)
        check(FB(W, P, Sig, C, mu, al) >= (gam * (1 + smin2) - thrB) * tau - 1e-9 * (1 + tau), f"{trial}: (a) coding-rate inequality")
        check(FV(W, P, Sig, C, lam) >= lam * d + (gam * (1 + smin2) - thrV) * tau - 1e-9 * (1 + tau), f"{trial}: (a) VICReg inequality")
        kp, Vmin, H = kappa(P, K)
        check(kp >= gam * (1 + smin2) - 1e-9, f"{trial}: kappa >= gamma(1+smin^2)")
        V = W @ S12
        check(abs(V.T.reshape(-1) @ H @ V.T.reshape(-1) - Lpred(W, P, Sig, C)) < 1e-8 * (1 + tau * (1 + np.linalg.norm(P) ** 2)), f"{trial}: quadratic form H")
        check(Lpred(W, P, Sig, C) >= kp * tau - 1e-8 * (1 + tau), f"{trial}: Lpred >= kappa tau")

    for (name, thr) in (("B", thrB), ("V", thrV)):
        F = (lambda W, P: FB(W, P, Sig, C, mu, al)) if name == "B" else (lambda W, P: FV(W, P, Sig, C, lam) - lam * d)
        # --- (b)(i) trap: P0 = s * orthogonal with gamma (1 + s^2) > thr  =>  (0, P0) local minimiser ---
        s = np.sqrt(max(thr / gam - 1, 0) + rng.uniform(0.05, 1.0))
        O = np.linalg.qr(rng.normal(size=(d, d)))[0]; P0 = s * O
        kp0 = kappa(P0, K)[0]
        check(kp0 > thr, f"{trial}{name}: P0 should satisfy kappa > threshold")
        check(abs(F(np.zeros((d, n)), P0)) < 1e-12, f"{trial}{name}: value at collapse")
        # explicit radius on which kappa stays above the threshold:
        # |kappa(P) - kappa(P0)| <= ||H_P - H_P0||_op <= (2||P0|| + ||D|| + 2||K||) ||D||,  D = P - P0
        margin = kp0 - thr
        rad = min(1.0, 0.5 * margin / (2 * np.linalg.norm(P0, 2) + 3)) / d      # entrywise box => ||D||_op <= d*rad
        for _ in range(80):
            P = P0 + rad * rng.uniform(-1, 1, size=(d, d))
            check(kappa(P, K)[0] > thr, f"{trial}{name}: kappa left the trap inside the box")
            W = rng.normal(size=(d, n)) * rng.choice([1e-4, 1e-2, 0.3, 3.0])
            check(F(W, P) >= -1e-12, f"{trial}{name}: point near (0,P0) below collapse value")
        # minimise F over {W arbitrary, P in the box around P0}: the minimum must be the collapse value 0
        f = lambda v: F(v[:d * n].reshape(d, n), v[d * n:].reshape(d, d))
        bounds = [(None, None)] * (d * n) + [(x - rad, x + rad) for x in P0.ravel()]
        for w_scale in (0.5, 1e-2):
            v0 = np.concatenate([w_scale * rng.normal(size=d * n), (P0 + rad * rng.uniform(-1, 1, size=(d, d))).ravel()])
            r = minimize(f, v0, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=3000, ftol=1e-16, gtol=1e-12))
            check(-1e-12 <= r.fun <= 1e-7, f"{trial}{name}: minimum over W x box(P0) is {r.fun}, expected 0")
            check(np.linalg.norm(r.x[:d * n]) < 1e-2, f"{trial}{name}: minimiser over W x box(P0) should have W = 0")
        # --- (b)(ii) sharpness: kappa(P1) < thr  =>  (0, P1) is not a local minimiser ---
        P1 = rng.normal(size=(d, d)) * 0.3
        kp1, Vmin, _ = kappa(P1, K)
        if kp1 < thr - 1e-3:
            found = False
            for eps in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3):
                if F(eps * Vmin @ Sm12, P1) < 0: found = True
            check(found, f"{trial}{name}: no descent direction although kappa < threshold")
            eps = 1e-3
            check(F(eps * Vmin @ Sm12, P1) < 0, f"{trial}{name}: arbitrarily small escape expected")

    # --- (c) non-global: symmetric K, some rho_i^2 > 1 - thr  =>  inf F < value at collapse ---
    if symmetric:
        rho, Q = np.linalg.eigh(K); i = int(np.argmax(np.abs(rho))); c = 1 - rho[i] ** 2
        e1 = np.zeros((d, 1)); e1[0] = 1
        if c < thrB:
            t = mu / (2 * c) - 1 / al
            W = np.sqrt(t) * e1 @ Q[:, [i]].T @ Sm12; P = rho[i] * e1 @ e1.T
            val = FB(W, P, Sig, C, mu, al)
            check(val < 0 and abs(val - (c * t - mu / 2 * np.log1p(al * t))) < 1e-9, f"{trial}: (c) coding-rate global value should be < 0")
        if c < thrV:
            t = (2 * lam - c) / (2 * lam)
            W = np.sqrt(t) * e1 @ Q[:, [i]].T @ Sm12; P = rho[i] * e1 @ e1.T
            check(FV(W, P, Sig, C, lam) < lam * d - 1e-12, f"{trial}: (c) VICReg value should be < lam*d")

    # --- (d) no predictor (P = I): collapse is a local minimiser iff it is global iff 2(1-rho_1) >= threshold ---
    rho1_all, Qs = np.linalg.eigh((K + K.T) / 2); rho1 = rho1_all[-1]; q1 = Qs[:, [-1]]
    e1 = np.zeros((d, 1)); e1[0] = 1
    for (name, thr) in (("B", thrB), ("V", thrV)):
        FA = (lambda W: FB(W, np.eye(d), Sig, C, mu, al)) if name == "B" else (lambda W: FV(W, np.eye(d), Sig, C, lam) - lam * d)
        if 2 * (1 - rho1) < thr - 1e-6:
            check(all(FA(eps * e1 @ q1.T @ Sm12) < 0 for eps in (1e-2, 1e-3, 1e-4)), f"{trial}{name}: (d) escape from collapse without predictor")
        elif 2 * (1 - rho1) > thr + 1e-6:
            check(all(FA(rng.normal(size=(d, n)) * sc) >= -1e-12 for sc in (1e-3, 1e-1, 1, 5) for _ in range(40)), f"{trial}{name}: (d) collapse should be global without predictor")
            r = minimize(lambda v: FA(v.reshape(d, n)), rng.normal(size=d * n), method="BFGS", options=dict(gtol=1e-10))
            check(abs(r.fun) < 1e-8, f"{trial}{name}: (d) numeric min without predictor should be 0")

# --- explicit scalar example quoted in R2.md: n = d = 1, s = 1, rho = 0.9, mu = 1, alpha = 4 ---
rho, mu, al = 0.9, 1.0, 4.0
Fs = lambda w, p: w * w * (p * p - 2 * p * rho + 1) - mu / 2 * np.log1p(al * w * w)
c = 1 - rho ** 2; t = mu / (2 * c) - 1 / al
gmin = c * t - mu / 2 * np.log1p(al * t)
check(abs(gmin - Fs(np.sqrt(t), rho)) < 1e-12 and gmin < -0.5, "scalar example: global minimum")
p0 = 3.0                                             # q(p0) = 4.6 > mu*alpha/2 = 2
check(p0 * p0 - 2 * p0 * rho + 1 > mu * al / 2, "scalar example: q(p0) > threshold")
check(all(Fs(w, p0 + dp) >= 0 for w in np.linspace(-5, 5, 2001) for dp in np.linspace(-0.3, 0.3, 61)), "scalar example: trap")
# plain gradient descent from (w, p) = (0.5, 3): w -> 0, p stays in the trap
w, p, lr = 0.5, 3.0, 0.01
for _ in range(20000):
    gw = 2 * w * (p * p - 2 * p * rho + 1) - mu * al * w / (1 + al * w * w); gp = w * w * (2 * p - 2 * rho)
    w, p = w - lr * gw, p - lr * gp
check(abs(w) < 1e-8 and p * p - 2 * p * rho + 1 > mu * al / 2, f"scalar example: gradient descent should collapse (w={w}, p={p})")
# identity predictor (p = 1): q = 0.2 < 2, gradient descent from the same w escapes collapse
w = 1e-3
for _ in range(20000):
    w = w - lr * (2 * w * 2 * (1 - rho) - mu * al * w / (1 + al * w * w))
check(abs(w * w - (mu / (4 * (1 - rho)) - 1 / al)) < 1e-8, "scalar example: without predictor GD reaches the global minimiser")

print(f"time {time.time() - T0:.1f}s")
if FAIL:
    print(f"CHECK FAIL ({len(FAIL)} failures)"); sys.exit(1)
print("CHECK PASS"); sys.exit(0)
