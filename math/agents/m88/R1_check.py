#!/usr/bin/env python3
"""Numerical test of the STATEMENT of R1 (linear JEPA + spectral regulariser:
exact global minimum with identity predictor (A) and trained predictor (B)).
Run: python3 -I R1_check.py   -> prints CHECK PASS and exits 0 on success."""
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import sqrtm

rng = np.random.default_rng(20261215)
FAIL = []

def check(cond, msg):
    if not cond:
        FAIL.append(msg)
        print("FAIL:", msg)

# ---------- per-mode closed forms -------------------------------------------
def gam_cr(c, mu, al):          # coding rate
    return max(mu / (2 * c) - 1 / al, 0.0)
def phi_cr(c, mu, al):
    if c < mu * al / 2:
        return mu / 2 - c / al - (mu / 2) * np.log(mu * al / (2 * c))
    return 0.0
def gam_mo(c, nu):              # moments-only  nu*||Cov(z)-I||_F^2
    return max(1 - c / (2 * nu), 0.0)
def phi_mo(c, nu):
    return c - c * c / (4 * nu) if c < 2 * nu else nu

# ---------- objectives, written directly from the definitions ----------------
def reg_cr(K, mu, al):
    d = K.shape[0]
    return -(mu / 2) * np.linalg.slogdet(np.eye(d) + al * K)[1]
def reg_mo(K, nu):
    d = K.shape[0]
    return nu * np.sum((K - np.eye(d)) ** 2)

def Lpred(P, W, Sig, C):
    # E||P W x - W x'||^2 with E xx^T = E x'x'^T = Sig, E x x'^T = C
    return (np.trace(P @ W @ Sig @ W.T @ P.T) - 2 * np.trace(P @ W @ C @ W.T)
            + np.trace(W @ Sig @ W.T))

def J(P, W, Sig, C, reg):
    return Lpred(P, W, Sig, C) + reg(W @ Sig @ W.T)

def random_instance(n, symmetric, rho_max=0.95, neg=True):
    A = rng.normal(size=(n, n))
    Sig = A @ A.T + 0.3 * np.eye(n)
    S12 = np.real(sqrtm(Sig)); S12 = (S12 + S12.T) / 2
    Sm12 = np.linalg.inv(S12)
    if symmetric:
        Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
        lo = -rho_max if neg else 0.0
        rho = rng.uniform(lo, rho_max, size=n)
        R = Q @ np.diag(rho) @ Q.T
    else:
        R = rng.normal(size=(n, n))
        R *= rng.uniform(0.3, rho_max) / np.linalg.norm(R, 2)
    C = S12 @ R @ S12
    return Sig, C, R, S12, Sm12

def costs_A(R):
    rho = np.sort(np.linalg.eigvalsh((R + R.T) / 2))[::-1]
    return 2 * (1 - rho)
def costs_B(R):
    s = np.linalg.svd(R, compute_uv=False)
    return 1 - s ** 2

def opt_A(Sig, C, d, reg, starts):
    n = Sig.shape[0]; I = np.eye(d); best = np.inf; bestW = None; allv = []
    for W0 in starts:
        f = lambda w: J(I, w.reshape(d, n), Sig, C, reg)
        r = minimize(f, W0.ravel(), method="BFGS", options={"gtol": 1e-9, "maxiter": 3000})
        allv.append(r.fun)
        if r.fun < best: best, bestW = r.fun, r.x.reshape(d, n)
    return best, bestW, allv

def opt_B(Sig, C, d, reg, starts):
    n = Sig.shape[0]; best = np.inf; bestW = None; allv = []
    for (P0, W0) in starts:
        def f(th):
            return J(th[:d * d].reshape(d, d), th[d * d:].reshape(d, n), Sig, C, reg)
        r = minimize(f, np.concatenate([P0.ravel(), W0.ravel()]), method="BFGS",
                     options={"gtol": 1e-9, "maxiter": 5000})
        allv.append(r.fun)
        if r.fun < best: best, bestW = r.fun, r.x[d * d:].reshape(d, n)
    return best, bestW, allv

TOL = 2e-6

def run_case(n, d, symmetric, kind, par, neg=True, nstart=4, R_override=None, tag=""):
    Sig, C, R, S12, Sm12 = random_instance(n, symmetric, neg=neg)
    if R_override is not None:
        R = R_override; C = S12 @ R @ S12
    if kind == "cr":
        mu, al = par
        reg = lambda K: reg_cr(K, mu, al); gam = lambda c: gam_cr(c, mu, al); phi = lambda c: phi_cr(c, mu, al)
    else:
        nu, = par
        reg = lambda K: reg_mo(K, nu); gam = lambda c: gam_mo(c, nu); phi = lambda c: phi_mo(c, nu)
    Rs = (R + R.T) / 2
    # ---------------- Part A (identity predictor) ----------------
    cA = costs_A(R)[:d]
    JA = sum(phi(c) for c in cA)
    gA = np.array([gam(c) for c in cA])
    ev, U = np.linalg.eigh(Rs); order = np.argsort(ev)[::-1]
    WA = np.diag(np.sqrt(gA)) @ U[:, order[:d]].T @ Sm12
    check(abs(J(np.eye(d), WA, Sig, C, reg) - JA) < 1e-8, f"{tag} A: closed-form W value")
    starts = [rng.normal(size=(d, n)) * s for s in (0.1, 0.5, 1.0, 2.0)][:nstart]
    starts.append(WA + 0.05 * rng.normal(size=(d, n)))
    best, bW, allv = opt_A(Sig, C, d, reg, starts)
    check(min(allv) > JA - TOL, f"{tag} A: optimiser went below claimed minimum {min(allv)} < {JA}")
    check(abs(best - JA) < TOL * 10, f"{tag} A: optimiser did not reach claimed minimum {best} vs {JA}")
    sp = np.sort(np.linalg.eigvalsh(bW @ Sig @ bW.T))[::-1]
    check(np.allclose(sp, np.sort(gA)[::-1], atol=2e-3), f"{tag} A: spectrum of Cov(z) {sp} vs {gA}")
    # row space of every minimiser = span{Sigma^{-1/2} u_j, j<=r} when r<d, d=n or rho_d>rho_{d+1}
    rA = int(np.sum(gA > 0)); rho_sorted = ev[order]
    gap_ok = (rA < d) or (d == n) or (rho_sorted[d - 1] - rho_sorted[d] > 0.05)
    if rA >= 1 and gap_ok and not tag.startswith("edge"):
        Ur = U[:, order[:rA]]
        leak = np.linalg.norm(bW @ S12 @ (np.eye(n) - Ur @ Ur.T))
        check(leak < 2e-2, f"{tag} A: minimiser row space leaks out of top-r canonical span: {leak}")
    for _ in range(20):   # random W never beat it
        Wr = rng.normal(size=(d, n)) * rng.uniform(0.01, 3)
        check(J(np.eye(d), Wr, Sig, C, reg) > JA - 1e-9, f"{tag} A: random W below minimum")
    # ---------------- Part B (trained predictor) ----------------
    cB = costs_B(R)[:d]
    JB = sum(phi(c) for c in cB)
    gB = np.array([gam(c) for c in cB])
    startsB = [(rng.normal(size=(d, d)) * 0.5, rng.normal(size=(d, n)) * s) for s in (0.1, 0.5, 1.0, 2.0)][:nstart]
    if symmetric or R_override is not None and np.allclose(R, R.T):
        orderB = np.argsort(-np.abs(ev))
        WB = np.diag(np.sqrt(gB)) @ U[:, orderB[:d]].T @ Sm12
        PB = np.diag(ev[orderB[:d]])
        check(abs(J(PB, WB, Sig, C, reg) - JB) < 1e-8, f"{tag} B: closed-form (P,W) value")
        startsB.append((PB + 0.05 * rng.normal(size=(d, d)), WB + 0.05 * rng.normal(size=(d, n))))
        best, bW, allv = opt_B(Sig, C, d, reg, startsB)
        check(min(allv) > JB - TOL, f"{tag} B: optimiser went below claimed minimum {min(allv)} < {JB}")
        check(abs(best - JB) < TOL * 10, f"{tag} B: optimiser did not reach claimed minimum {best} vs {JB}")
        sp = np.sort(np.linalg.eigvalsh(bW @ Sig @ bW.T))[::-1]
        check(np.allclose(sp, np.sort(gB)[::-1], atol=2e-3), f"{tag} B: spectrum of Cov(z) {sp} vs {gB}")
    else:
        best, bW, allv = opt_B(Sig, C, d, reg, startsB)
        check(min(allv) > JB - TOL, f"{tag} B(nonsym): optimiser went below the lower bound {min(allv)} < {JB}")
    for _ in range(20):
        Wr = rng.normal(size=(d, n)) * rng.uniform(0.01, 3); Pr = rng.normal(size=(d, d))
        check(J(Pr, Wr, Sig, C, reg) > JB - 1e-9, f"{tag} B: random (P,W) below bound")
    # B never worse than A, and cost inequality 1-s_j^2 <= 2(1-rho_j) for symmetric R
    check(JB <= JA + 1e-10, f"{tag}: J_B* <= J_A*")

# ---- random instances -------------------------------------------------------
cases = 0
for trial in range(5):
    n = int(rng.integers(3, 6)); d = int(rng.integers(1, n + 1))
    mu = rng.uniform(0.3, 3); al = rng.uniform(0.5, 6)
    run_case(n, d, True, "cr", (mu, al), tag=f"cr-sym-{trial}"); cases += 1
for trial in range(4):
    n = int(rng.integers(3, 6)); d = int(rng.integers(1, n + 1))
    run_case(n, d, True, "mo", (rng.uniform(0.2, 3),), tag=f"mo-sym-{trial}"); cases += 1
for trial in range(3):
    n = int(rng.integers(3, 6)); d = int(rng.integers(1, n))
    run_case(n, d, False, "cr", (rng.uniform(0.3, 3), rng.uniform(0.5, 6)), tag=f"cr-nonsym-{trial}"); cases += 1
for trial in range(2):
    n = 4; d = 2
    run_case(n, d, False, "mo", (rng.uniform(0.2, 3),), tag=f"mo-nonsym-{trial}"); cases += 1

# ---- edge cases -------------------------------------------------------------
def Rdiag(rho):
    n = len(rho); Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    return Q @ np.diag(rho) @ Q.T
# ties in rho; rank collapse (few active modes, d large); d = n; all modes inactive; a mode exactly at threshold
run_case(4, 2, True, "cr", (1.0, 2.0), R_override=Rdiag([0.6, 0.6, 0.6, -0.2]), tag="edge-ties")
run_case(4, 4, True, "cr", (1.0, 1.0), R_override=Rdiag([0.9, 0.2, -0.85, 0.0]), tag="edge-collapse")
run_case(3, 3, True, "cr", (0.1, 0.5), R_override=Rdiag([0.5, 0.1, -0.3]), tag="edge-allinactive")
run_case(3, 2, True, "cr", (1.0, 2.0), R_override=Rdiag([0.5, 0.2, -0.1]), tag="edge-threshold")  # 2(1-0.5)=1=mu*al/2
run_case(4, 3, True, "mo", (0.4,), R_override=Rdiag([0.9, -0.95, 0.3, 0.0]), tag="edge-mo-collapse")
cases += 5

# ---- rank law  rank Cov(z) = #{j<=d : c_j < mu*al/2} at the closed-form minimiser
for _ in range(200):
    n = 6; d = int(rng.integers(1, 7)); mu = rng.uniform(0.1, 2); al = rng.uniform(0.2, 3)
    rho = rng.uniform(-0.99, 0.99, size=n)
    cA = np.sort(2 * (1 - rho))[:d]; cB = np.sort(1 - rho ** 2)[:d]
    for c in (cA, cB):
        g = np.array([gam_cr(x, mu, al) for x in c])
        check(np.sum(g > 0) == np.sum(c < mu * al / 2), "rank law")
    # predictor cost never larger: 1 - rho^2 <= 2(1-rho)
    check(np.all(1 - rho ** 2 <= 2 * (1 - rho) + 1e-15), "cost comparison")

# ---- part (C): explicit three-way separation, d = 1 -------------------------
Sig = np.diag([4.0, 1.0, 1.0]); C = np.diag([0.4, 0.5, -0.9]); mu, al = 1.0, 4.0
reg = lambda K: reg_cr(K, mu, al)
pca_dir = np.linalg.eigh(Sig)[1][:, -1]
check(abs(abs(pca_dir[0]) - 1) < 1e-12, "example: PCA picks e1")
bA, WA_, _ = opt_A(Sig, C, 1, reg, [rng.normal(size=(1, 3)) for _ in range(6)])
bB, WB_, _ = opt_B(Sig, C, 1, reg, [(rng.normal(size=(1, 1)), rng.normal(size=(1, 3))) for _ in range(6)])
check(abs(bA - phi_cr(1.0, mu, al)) < TOL, "example: A value")
check(abs(bB - phi_cr(0.19, mu, al)) < TOL, "example: B value")
wa = WA_[0] / np.linalg.norm(WA_[0]); wb = WB_[0] / np.linalg.norm(WB_[0])
check(abs(abs(wa[1]) - 1) < 1e-3, f"example: identity-predictor JEPA picks e2, got {wa}")
check(abs(abs(wb[2]) - 1) < 1e-3, f"example: trained-predictor JEPA picks e3, got {wb}")
check(abs(WA_ @ Sig @ WA_.T - 0.25) < 1e-3, "example: A variance 1/4")
check(abs(WB_ @ Sig @ WB_.T - (1 / 0.38 - 0.25)) < 1e-3, "example: B variance")

# ---- part (D): critical coupling mu*al = 2 with trained predictor ----------
for _ in range(3):
    n = 4; d = 4; al = rng.uniform(0.5, 4); mu = 2 / al
    Sig, C, R, S12, Sm12 = random_instance(n, True)
    rho = np.linalg.eigvalsh(R)
    reg = lambda K: reg_cr(K, mu, al)
    starts = [(rng.normal(size=(d, d)) * 0.5, rng.normal(size=(d, n)) * s) for s in (0.3, 1.0)]
    U = np.linalg.eigh(R)[1]
    g = rho ** 2 / ((1 - rho ** 2) * al)
    starts.append((np.diag(rho) + 0.05 * rng.normal(size=(d, d)), np.diag(np.sqrt(g)) @ U.T @ Sm12 + 0.05 * rng.normal(size=(d, n))))
    best, bW, allv = opt_B(Sig, C, d, reg, starts)
    K = bW @ Sig @ bW.T
    rate = 0.5 * np.linalg.slogdet(np.eye(d) + al * K)[1]
    MI = -0.5 * np.sum(np.log(1 - rho ** 2))
    check(abs(rate - MI) < 1e-3, f"critical coupling: coding rate {rate} vs Gaussian MI {MI}")
    check(abs((best + mu * rate) - np.sum(rho ** 2) / al) < 1e-3, "critical coupling: L_pred = ||R||_F^2/alpha")

print("cases:", cases)
if FAIL:
    print("CHECK FAIL", len(FAIL)); sys.exit(1)
print("CHECK PASS"); sys.exit(0)
