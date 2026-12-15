#!/usr/bin/env python3
"""refF extra tests for m88/R1: the uncited/unproved facts used in the written proof, and gaps in Coq coverage."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[k] = "1"
import numpy as np, mpmath as mp
rng = np.random.default_rng(7)
T = 0; F = []
def rec(ok, name, detail=""):
    global T; T += 1
    if not ok: F.append((name, detail)); print("FAIL", name, detail)

# (a) Step 7: sigma_j(Q R Q^T) <= sigma_j(R), Q with orthonormal rows (used without proof)
worst = -1
for _ in range(3000):
    n = int(rng.integers(1, 9)); d = int(rng.integers(1, n + 1))
    R = rng.standard_normal((n, n)) * rng.choice([1, 1e-3, 1e3])
    if rng.random() < 0.2: R = np.triu(R, 1)                    # nilpotent
    Q = np.linalg.qr(rng.standard_normal((n, n)))[0][:d]
    s = np.linalg.svd(Q @ R @ Q.T, compute_uv=False); S = np.linalg.svd(R, compute_uv=False)[:d]
    worst = max(worst, np.max((s - S) / (1 + S)))
    rec(np.all(s <= S * (1 + 1e-10) + 1e-12), "sv contraction")
print("(a) worst (sigma_j(QRQ^T)-sigma_j(R))/(1+sigma_j(R)) =", worst)

# (b) SETTING 2: [[Sig,C],[C^T,Sig]] > 0  <=>  ||R||_op < 1   (stated without proof)
for _ in range(2000):
    n = int(rng.integers(1, 6))
    A = rng.standard_normal((n, n)); Sig = A @ A.T + 0.1 * np.eye(n)
    w, U = np.linalg.eigh(Sig); H = (U * np.sqrt(w)) @ U.T
    R = rng.standard_normal((n, n)); R *= rng.choice([0.5, 0.99, 0.999999, 1.000001, 1.01, 2.0]) / np.linalg.norm(R, 2)
    C = H @ R @ H
    J = np.block([[Sig, C], [C.T, Sig]])
    pd = np.linalg.eigvalsh((J + J.T) / 2).min() > 0
    rec(pd == (np.linalg.norm(R, 2) < 1), "joint PD iff ||R||<1", f"{pd} {np.linalg.norm(R,2)}")

# (c) per-mode uniqueness NOT covered by Coq: coding rate with c >= tau (g=0 unique) and moments-only (both regimes)
mp.mp.dps = 40
for _ in range(300):
    mu = mp.mpf(str(np.exp(rng.uniform(-2, 2)))); al = mp.mpf(str(np.exp(rng.uniform(-2, 3)))); nu = mp.mpf(str(np.exp(rng.uniform(-2, 2))))
    tau = mu * al / 2
    for c in (tau, tau * (1 + mp.mpf("1e-12")), tau * 3):
        for g in (mp.mpf("1e-15"), mp.mpf("1e-6"), mp.mpf(1), mp.mpf(100)):
            rec(c * g - (mu / 2) * mp.log(1 + al * g) > 0, "cr inactive strict uniqueness", f"{c} {g}")
    for c in (2 * nu, 2 * nu * (1 + mp.mpf("1e-12")), 5 * nu, nu, nu / 7):
        gs = max(1 - c / (2 * nu), 0); v = c * gs + nu * (gs - 1) ** 2
        for e in (mp.mpf("1e-12"), mp.mpf("1e-4"), mp.mpf(2)):
            for g in (gs + e, gs - e):
                if g >= 0: rec(c * g + nu * (g - 1) ** 2 > v, "mo strict uniqueness", f"{c} {g}")

# (d) Step 3 trace inequality in dimension n (Coq has only the 2-mode toy): tr(AG) >= sum a_i^up g_i^down
for _ in range(3000):
    n = int(rng.integers(1, 9))
    A = rng.standard_normal((n, n)); A = (A + A.T) / 2
    B = rng.standard_normal((int(rng.integers(1, n + 1)), n)); G = B.T @ B
    a = np.sort(np.linalg.eigvalsh(A)); g = np.sort(np.linalg.eigvalsh(G))[::-1]
    rec(np.trace(A @ G) >= a @ g - 1e-9 * (1 + abs(a @ g)), "trace ineq")

# (e) "WHY IT MATTERS" side claim (not in STATEMENT): trained predictor never keeps fewer modes, i.e. 1-sigma_j^2 <= 2(1-rho_j)
for _ in range(3000):
    n = int(rng.integers(1, 8)); R = rng.standard_normal((n, n)); R *= rng.uniform(0.05, 0.999) / np.linalg.norm(R, 2)
    rho = np.sort(np.linalg.eigvalsh((R + R.T) / 2))[::-1]; s = np.linalg.svd(R, compute_uv=False)
    rec(np.all(1 - s ** 2 <= 2 * (1 - rho) + 1e-12), "c^B_j <= c^A_j")
print("extra tests", T, "fails", len(F))
