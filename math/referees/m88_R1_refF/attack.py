#!/usr/bin/env python3
"""Referee refF attack on m88/R1, written from SETTING+STATEMENT only (before reading proof/check script).
Objectives are coded directly in (P, W, Sigma, C); nothing from the author's reduction is reused.
Run: python3 -I attack.py"""
import os, sys, itertools, json
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"   # shared machine: avoid BLAS thread contention
import numpy as np
from scipy.optimize import minimize, differential_evolution
import mpmath as mp

rng = np.random.default_rng(20261215)
TESTS = 0
FAILS = []
NOTES = []

def rec(ok, name, detail=""):
    global TESTS
    TESTS += 1
    if not ok:
        FAILS.append((name, detail))
        print("FAIL", name, detail)

# ---------- helpers ----------
def sym_sqrt(S, inv=False):
    w, U = np.linalg.eigh(S)
    return (U * (w ** (-0.5 if inv else 0.5))) @ U.T

def omega(G, reg):
    d = G.shape[0]
    if reg[0] == "cr":
        _, mu, al = reg
        s, ld = np.linalg.slogdet(np.eye(d) + al * G)
        return -(mu / 2) * ld
    _, nu = reg
    return nu * np.sum((G - np.eye(d)) ** 2)

def domega(W, Sig, reg):
    d = W.shape[0]
    G = W @ Sig @ W.T
    if reg[0] == "cr":
        _, mu, al = reg
        return -mu * al * np.linalg.solve(np.eye(d) + al * G, W @ Sig)
    _, nu = reg
    return 4 * nu * (G - np.eye(d)) @ W @ Sig

def JA(W, Sig, C, reg):
    M = 2 * Sig - C - C.T
    return np.trace(W @ M @ W.T) + omega(W @ Sig @ W.T, reg)

def gJA(W, Sig, C, reg):
    M = 2 * Sig - C - C.T
    return 2 * W @ M + domega(W, Sig, reg)

def JB(P, W, Sig, C, reg):
    S = W @ Sig @ W.T
    return np.trace(P @ S @ P.T) - 2 * np.trace(P @ W @ C @ W.T) + np.trace(S) + omega(S, reg)

def gJB(P, W, Sig, C, reg):
    S = W @ Sig @ W.T
    gP = 2 * P @ S - 2 * W @ C.T @ W.T
    gW = 2 * P.T @ P @ W @ Sig - 2 * (P.T @ W @ C.T + P @ W @ C) + 2 * W @ Sig + domega(W, Sig, reg)
    return gP, gW

def tau_gamma_phi(reg):
    if reg[0] == "cr":
        _, mu, al = reg
        tau = mu * al / 2
        gam = lambda c: max(mu / (2 * c) - 1 / al, 0.0)
        phi = lambda c: (mu / 2 - c / al - (mu / 2) * np.log(mu * al / (2 * c))) if c < tau else 0.0
    else:
        _, nu = reg
        tau = 2 * nu
        gam = lambda c: max(1 - c / (2 * nu), 0.0)
        phi = lambda c: (c - c * c / (4 * nu)) if c < tau else nu
    return tau, gam, phi

def instance(n, symmetric, cond=1.0, rho=None, opn=None):
    A = rng.standard_normal((n, n))
    Q, _ = np.linalg.qr(A)
    ev = np.exp(rng.uniform(-np.log(cond + 1e-12) if cond > 1 else -0.7, 0.7 if cond <= 1 else np.log(cond), n))
    Sig = (Q * ev) @ Q.T
    Sig = (Sig + Sig.T) / 2
    if symmetric:
        U, _ = np.linalg.qr(rng.standard_normal((n, n)))
        r = rng.uniform(-0.98, 0.98, n) if rho is None else np.asarray(rho, float)
        R = (U * r) @ U.T
        R = (R + R.T) / 2
    else:
        R = rng.standard_normal((n, n))
        R *= (rng.uniform(0.2, 0.98) if opn is None else opn) / np.linalg.norm(R, 2)
    H = sym_sqrt(Sig)
    C = H @ R @ H
    if symmetric:
        C = (C + C.T) / 2
    return Sig, C, R

def claimed_A(Sig, C, d, reg):
    n = Sig.shape[0]
    Hi = sym_sqrt(Sig, inv=True)
    R = Hi @ C @ Hi
    Rs = (R + R.T) / 2
    rho, U = np.linalg.eigh(Rs)
    idx = np.argsort(-rho)
    rho, U = rho[idx], U[:, idx]
    tau, gam, phi = tau_gamma_phi(reg)
    c = 2 * (1 - rho[:d])
    g = np.array([gam(x) for x in c])
    WA = np.diag(np.sqrt(g)) @ U[:, :d].T @ Hi
    return sum(phi(x) for x in c), WA, g, rho, U, Hi, tau

def claimed_B(Sig, C, d, reg):
    Hi = sym_sqrt(Sig, inv=True)
    R = Hi @ C @ Hi
    sv = np.linalg.svd(R, compute_uv=False)
    tau, gam, phi = tau_gamma_phi(reg)
    c = 1 - sv[:d] ** 2
    val = sum(phi(x) for x in c)
    g = np.array([gam(x) for x in c])
    out = dict(val=val, g=g, c=c, tau=tau, Hi=Hi, R=R)
    if np.allclose(C, C.T, atol=1e-13):
        rho, U = np.linalg.eigh((R + R.T) / 2)
        idx = np.argsort(-np.abs(rho))
        rho, U = rho[idx], U[:, idx]
        out["WB"] = np.diag(np.sqrt(g)) @ U[:, :d].T @ Hi
        out["PB"] = np.diag(rho[:d])
        out["rho_pi"] = rho
        out["U"] = U
    return out

def optA(Sig, C, d, reg, starts, extra=()):
    n = Sig.shape[0]
    res = []
    f = lambda v: (JA(v.reshape(d, n), Sig, C, reg), gJA(v.reshape(d, n), Sig, C, reg).ravel())
    inits = [rng.standard_normal(d * n) * s for s in rng.choice([0.05, 0.5, 2.0], starts)] + [np.ravel(e) for e in extra]
    for x0 in inits:
        r = minimize(f, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=5000, ftol=1e-15, gtol=1e-10))
        res.append((r.fun, r.x.reshape(d, n)))
    return res

def optB(Sig, C, d, reg, starts, extra=()):
    n = Sig.shape[0]
    def f(v):
        P = v[:d * d].reshape(d, d); W = v[d * d:].reshape(d, n)
        gP, gW = gJB(P, W, Sig, C, reg)
        return JB(P, W, Sig, C, reg), np.concatenate([gP.ravel(), gW.ravel()])
    res = []
    inits = [rng.standard_normal(d * d + d * n) * s for s in rng.choice([0.05, 0.5, 2.0], starts)] + list(extra)
    for x0 in inits:
        r = minimize(f, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=8000, ftol=1e-15, gtol=1e-10))
        res.append((r.fun, r.x[:d * d].reshape(d, d), r.x[d * d:].reshape(d, n)))
    return res

def rand_reg(kind):
    if kind == "cr":
        return ("cr", float(np.exp(rng.uniform(-1.5, 1.5))), float(np.exp(rng.uniform(-1.0, 2.5))))
    return ("mo", float(np.exp(rng.uniform(-2.0, 1.5))))

def subspace_dist(A, B):
    # A, B: matrices whose ROWS span subspaces; return sin of largest principal angle (1 if dims differ)
    qa = np.linalg.svd(A, full_matrices=False)
    qb = np.linalg.svd(B, full_matrices=False)
    ra = int(np.sum(qa[1] > 1e-4 * max(qa[1].max(), 1e-300))); rb = int(np.sum(qb[1] > 1e-9 * max(qb[1].max(), 1e-300)))
    if ra != rb:
        return 1.0
    Va, Vb = qa[2][:ra], qb[2][:rb]
    s = np.linalg.svd(Va @ Vb.T, compute_uv=False)
    return float(np.sqrt(max(0.0, 1 - s.min() ** 2)))

# ---------- T0: gradient sanity (so that optimiser failures are not my own bug) ----------
def t0():
    for kind in ("cr", "mo"):
        Sig, C, _ = instance(4, False); reg = rand_reg(kind); d = 2
        W = rng.standard_normal((d, 4)); P = rng.standard_normal((d, d)); E = rng.standard_normal((d, 4)); F = rng.standard_normal((d, d)); h = 1e-6
        fd = (JA(W + h * E, Sig, C, reg) - JA(W - h * E, Sig, C, reg)) / (2 * h)
        rec(abs(fd - np.sum(gJA(W, Sig, C, reg) * E)) < 1e-5 * (1 + abs(fd)), "grad JA " + kind)
        gP, gW = gJB(P, W, Sig, C, reg)
        fd = (JB(P + h * F, W + h * E, Sig, C, reg) - JB(P - h * F, W - h * E, Sig, C, reg)) / (2 * h)
        rec(abs(fd - np.sum(gP * F) - np.sum(gW * E)) < 1e-5 * (1 + abs(fd)), "grad JB " + kind)

# ---------- T1: loss formula really is the population loss (exact finite-support non-Gaussian law) ----------
def t1():
    for _ in range(6):
        n, d, K = 3, 2, 7
        a = rng.standard_normal((K, n)) ** 3; b = 0.6 * a + rng.standard_normal((K, n)) ** 3
        a = np.vstack([a, -a]); b = np.vstack([b, -b])           # zero mean
        p = rng.dirichlet(np.ones(K)); p = np.concatenate([p, p]) / 2
        Sa = (a.T * p) @ a; Sb = (b.T * p) @ b
        T = sym_sqrt(Sa) @ sym_sqrt(Sb, inv=True)                 # make E[x'x'^T] = Sigma
        b = b @ T.T
        Sig = (a.T * p) @ a; C = (a.T * p) @ b
        rec(np.allclose((b.T * p) @ b, Sig, atol=1e-10), "marginal match")
        W = rng.standard_normal((d, n)); P = rng.standard_normal((d, d))
        direct_A = np.sum(p * np.sum((a @ W.T - b @ W.T) ** 2, axis=1))
        direct_B = np.sum(p * np.sum((a @ W.T @ P.T - b @ W.T) ** 2, axis=1))
        reg = ("cr", 1.0, 1.0)
        rec(abs(direct_A + omega(W @ Sig @ W.T, reg) - JA(W, Sig, C, reg)) < 1e-9, "JA=direct expectation")
        rec(abs(direct_B + omega(W @ Sig @ W.T, reg) - JB(P, W, Sig, C, reg)) < 1e-9, "JB=direct expectation")

# ---------- T2: (A1)(A2)(A3) random + edge instances ----------
def check_A(Sig, C, d, reg, tag, starts=6, thr=False):
    n = Sig.shape[0]
    val, WA, g, rho, U, Hi, tau = claimed_A(Sig, C, d, reg)
    rec(abs(JA(WA, Sig, C, reg) - val) < 1e-9 * (1 + abs(val)), "A1 value at W_A " + tag, f"{JA(WA, Sig, C, reg)} vs {val}")
    rec(np.linalg.norm(gJA(WA, Sig, C, reg)) < 1e-7 * (1 + np.linalg.norm(Sig)) * 10, "A1 W_A stationary " + tag, str(np.linalg.norm(gJA(WA, Sig, C, reg))))
    res = optA(Sig, C, d, reg, starts, extra=[WA + 1e-2 * rng.standard_normal(WA.shape), -WA + 1e-1 * rng.standard_normal(WA.shape)])
    best = min(r[0] for r in res)
    rec(best > val - 1e-8 * (1 + abs(val)), "A1 no lower value " + tag, f"found {best} < claimed {val}")
    rec(best < val + 1e-6 * (1 + abs(val)), "A1 optimiser reaches claimed min " + tag, f"best {best} claimed {val}")
    c = 2 * (1 - rho[:d]); rA = int(np.sum(c < tau))
    near_thr = np.min(np.abs(c - tau)) < 1e-6
    cond3 = rA >= 1 and (rA < d or d == n or rho[d - 1] > rho[d] + 1e-9)
    for fv, W in res:
        if fv < val + 1e-10 * (1 + abs(val)):
            ev = np.sort(np.linalg.eigvalsh(W @ Sig @ W.T))[::-1]
            tol = 3e-3 if near_thr else 2e-4
            rec(np.max(np.abs(ev - g)) < tol * (1 + g.max()), "A2 spectrum at found minimiser " + tag, f"{ev} vs {g}")
            if not near_thr:
                rk = int(np.sum(ev > 1e-4 * (1 + g.max())))
                rec(rk == rA, "A2 rank " + tag, f"{rk} vs {rA}")
                if cond3:
                    target = (Hi @ U[:, :rA]).T
                    # eigenvector claim: Sigma^{-1}(C+C^T)/2 * (Sigma^{-1/2}u_j) = rho_j * same
                    Mx = np.linalg.solve(Sig, (C + C.T) / 2)
                    rec(np.allclose(Mx @ target.T, target.T * rho[:rA], atol=1e-8 * (1 + np.abs(target).max())), "A3 eigvec identity " + tag)
                    gap = (rho[rA - 1] - rho[rA]) if rA < n else 1.0
                    sd = subspace_dist(W, target)
                    rec(sd < 2e-3 / max(gap, 1e-3) ** 0.5 if gap > 1e-3 else True, "A3 row space " + tag, f"sin angle {sd} gap {gap}")

def t2():
    for kind in ("cr", "mo"):
        for n in (1, 2, 3, 4, 6):
            for d in sorted({1, max(1, n // 2), n}):
                for symmetric in (True, False):
                    for rep in range(2):
                        Sig, C, _ = instance(n, symmetric)
                        check_A(Sig, C, d, rand_reg(kind), f"{kind} n{n} d{d} sym{symmetric} #{rep}")
    # edge: exact threshold c_j = tau, ties, rho near +-1, ill-conditioned Sigma, large n
    # threshold: cr tau = mu*al/2 ; choose rho_2 with 2(1-rho_2) = tau
    Sig, C, _ = instance(4, True, rho=[0.9, 0.5, 0.2, -0.7])
    check_A(Sig, C, 3, ("cr", 1.0, 2.0), "cr threshold c2=tau", starts=12)       # tau=1 = 2(1-0.5)
    check_A(Sig, C, 3, ("mo", 0.5), "mo threshold c2=tau", starts=12)            # tau=1
    Sig, C, _ = instance(4, True, rho=[0.6, 0.6, 0.6, -0.2])
    check_A(Sig, C, 2, ("cr", 2.0, 3.0), "cr tie rho_d=rho_{d+1}")
    check_A(Sig, C, 2, ("mo", 1.0), "mo tie rho_d=rho_{d+1}")
    Sig, C, _ = instance(5, True, rho=[0.999, 0.0, -0.5, -0.999, -0.9999])
    check_A(Sig, C, 5, ("cr", 3.0, 5.0), "cr rho near +-1 d=n")
    check_A(Sig, C, 5, ("mo", 3.0), "mo rho near +-1 d=n")
    Sig, C, _ = instance(4, False, cond=300.0)
    check_A(Sig, C, 2, ("cr", 1.0, 4.0), "cr illcond", starts=14)
    check_A(Sig, C, 2, ("mo", 1.0), "mo illcond", starts=14)
    Sig, C, _ = instance(20, False)
    check_A(Sig, C, 7, ("cr", 1.0, 6.0), "cr n20 d7", starts=6)
    check_A(Sig, C, 7, ("mo", 0.8), "mo n20 d7", starts=6)
    # all modes collapsed (every c >= tau)
    Sig, C, _ = instance(3, True, rho=[-0.2, -0.5, -0.9])
    check_A(Sig, C, 2, ("cr", 1.0, 1.0), "cr all collapsed")                      # tau=0.5 < 2.4
    check_A(Sig, C, 2, ("mo", 0.3), "mo all collapsed")                           # tau=0.6

# ---------- T3: (B1)(B2)(B3) ----------
def check_B(Sig, C, d, reg, tag, starts=7):
    n = Sig.shape[0]
    cb = claimed_B(Sig, C, d, reg)
    val = cb["val"]; extra = []
    sym = "WB" in cb
    if sym:
        v = JB(cb["PB"], cb["WB"], Sig, C, reg)
        rec(abs(v - val) < 1e-9 * (1 + abs(val)), "B2 value at (P_B,W_B) " + tag, f"{v} vs {val}")
        extra = [np.concatenate([cb["PB"].ravel(), cb["WB"].ravel()]) + 1e-2 * rng.standard_normal(d * d + d * n)]
    res = optB(Sig, C, d, reg, starts, extra=extra)
    best = min(r[0] for r in res)
    rec(best > val - 1e-8 * (1 + abs(val)), "B1 lower bound " + tag, f"found {best} < bound {val}")
    if sym:
        rec(best < val + 1e-6 * (1 + abs(val)), "B2 optimiser reaches claimed min " + tag, f"best {best} claimed {val}")
        near_thr = np.min(np.abs(cb["c"] - cb["tau"])) < 1e-6
        rB = int(np.sum(cb["c"] < cb["tau"]))
        for fv, P, W in res:
            if fv < val + 1e-10 * (1 + abs(val)):
                ev = np.sort(np.linalg.eigvalsh(W @ Sig @ W.T))[::-1]
                tol = 3e-3 if near_thr else 3e-4
                rec(np.max(np.abs(ev - cb["g"])) < tol * (1 + cb["g"].max()), "B3 spectrum " + tag, f"{ev} vs {cb['g']}")
                if not near_thr:
                    rec(int(np.sum(ev > 1e-4 * (1 + cb["g"].max()))) == rB, "B3 rank " + tag)
    else:
        NOTES.append(f"B nonsym {tag}: best found - bound = {best - val:.3e}")
    return best - val

def t3():
    for kind in ("cr", "mo"):
        for n in (1, 2, 3, 4, 6):
            for d in sorted({1, max(1, n // 2), n}):
                for symmetric in (True, False):
                    for rep in range(2):
                        Sig, C, _ = instance(n, symmetric)
                        check_B(Sig, C, d, rand_reg(kind), f"{kind} n{n} d{d} sym{symmetric} #{rep}")
    Sig, C, _ = instance(4, True, rho=[0.5, -0.5, 0.5, 0.1])        # ties in |rho| with mixed signs
    check_B(Sig, C, 2, ("cr", 1.0, 4.0), "cr |rho| ties mixed sign")
    check_B(Sig, C, 2, ("mo", 1.0), "mo |rho| ties mixed sign")
    Sig, C, _ = instance(4, True, rho=[0.8, -0.6, 0.0, 0.0])        # zero correlations; threshold for cr mu*al=2 at rho=0
    check_B(Sig, C, 3, ("cr", 1.0, 2.0), "cr crit coupling with rho=0 (c=tau)")
    check_B(Sig, C, 3, ("mo", 0.5), "mo tau=1 with rho=0 (c=tau)")
    Sig, C, _ = instance(4, True, rho=[0.999, -0.9999, 0.3, 0.0])
    check_B(Sig, C, 4, ("cr", 2.0, 3.0), "cr rho near +-1 d=n")
    Sig, C, _ = instance(4, True, cond=300.0)
    check_B(Sig, C, 2, ("cr", 1.0, 4.0), "cr illcond", starts=16)
    Sig, C, _ = instance(15, True)
    check_B(Sig, C, 5, ("cr", 1.0, 6.0), "cr n15 d5", starts=6)
    check_B(Sig, C, 5, ("mo", 0.8), "mo n15 d5", starts=6)
    # adversarial non-symmetric: nilpotent / rotation-like R (R_s = 0 but sigma large)
    for nm, R in (("nilpotent", np.array([[0, 0.95, 0], [0, 0, 0.9], [0, 0, 0]])),
                  ("rotation", 0.97 * np.array([[0, -1, 0], [1, 0, 0], [0, 0, 0.1]])),
                  ("cyclic", 0.97 * np.roll(np.eye(3), 1, axis=0))):
        Sig = np.diag([3.0, 1.0, 0.5]); H = sym_sqrt(Sig); C = H @ R @ H
        for d in (1, 2, 3):
            for reg in (("cr", 1.0, 4.0), ("mo", 1.0)):
                check_B(Sig, C, d, reg, f"{reg[0]} nonsym {nm} d{d}", starts=16)
                check_A(Sig, C, d, reg, f"{reg[0]} nonsym {nm} d{d} (A)")

# ---------- T4: example (C), exact + global search ----------
def t4():
    Sig = np.diag([4.0, 1.0, 1.0]); C = np.diag([0.4, 0.5, -0.9]); reg = ("cr", 1.0, 4.0)
    # exact rational check of the claimed numbers with mpmath (50 digits)
    mp.mp.dps = 50
    rho = [mp.mpf(4) / 10 / 4, mp.mpf(1) / 2, -mp.mpf(9) / 10]      # R = diag(0.1, 0.5, -0.9)
    rec(max(abs(r) for r in rho) < 1, "C joint PD")
    mu, al = mp.mpf(1), mp.mpf(4)
    cA = 2 * (1 - max(rho)); gA = mu / (2 * cA) - 1 / al
    rec(gA == mp.mpf(1) / 4, "C gamma_A = 1/4", str(gA))
    cB = 1 - max(abs(r) for r in rho) ** 2; gB = mu / (2 * cB) - 1 / al
    rec(abs(gB - (mp.mpf(100) / 38 - mp.mpf(1) / 4)) < mp.mpf(10) ** -45, "C gamma_B = 100/38-1/4", str(gB))
    # global search for J_A over w in R^3 (d=1)
    fA = lambda w: JA(np.asarray(w).reshape(1, 3), Sig, C, reg)
    valA, WA, *_ = claimed_A(Sig, C, 1, reg)
    rec(np.allclose(np.abs(WA), [[0, 0.5, 0]], atol=1e-12), "C W_A = +-e2/2", str(WA))
    mins = []
    for seed in range(3):
        r = differential_evolution(fA, [(-4, 4)] * 3, seed=seed, tol=1e-14, atol=1e-14, polish=True, maxiter=3000)
        mins.append((r.fun, r.x))
        rec(r.fun > valA - 1e-9, "C J_A no lower", f"{r.fun} < {valA}")
        rec(np.allclose(np.abs(r.x), [0, 0.5, 0], atol=1e-4), "C J_A argmin = +-e2/2", str(r.x))
    cb = claimed_B(Sig, C, 1, reg)
    fB = lambda v: JB(np.array([[v[0]]]), np.asarray(v[1:]).reshape(1, 3), Sig, C, reg)
    sB = float(mp.sqrt(gB))
    for seed in range(3):
        r = differential_evolution(fB, [(-3, 3)] + [(-4, 4)] * 3, seed=seed, tol=1e-14, atol=1e-14, polish=True, maxiter=4000)
        rec(r.fun > cb["val"] - 1e-9, "C J_B no lower", f"{r.fun} < {cb['val']}")
        rec(abs(r.x[0] + 0.9) < 1e-4 and np.allclose(np.abs(r.x[1:]), [0, 0, sB], atol=1e-4), "C J_B argmin = (-0.9, +-sqrt(.)e3)", str(r.x))
    # local multi-start: every converged global minimiser must be of the claimed form
    for fv, W in optA(Sig, C, 1, reg, 25):
        if fv < valA + 1e-11:
            rec(np.allclose(np.abs(W), [[0, 0.5, 0]], atol=1e-4), "C J_A every found minimiser", str(W))
    for fv, P, W in optB(Sig, C, 1, reg, 25):
        if fv < cb["val"] + 1e-11:
            rec(abs(P[0, 0] + 0.9) < 1e-4 and np.allclose(np.abs(W), [[0, 0, sB]], atol=1e-4), "C J_B every found minimiser", f"{P} {W}")
    # orthogonality / three different subspaces
    rec(np.argmax(np.diag(Sig)) == 0, "C PCA top = e1")

# ---------- T5: (D) critical coupling ----------
def t5():
    for rep in range(12):
        n = int(rng.integers(2, 6)); d = int(rng.integers(1, n + 1))
        al = float(np.exp(rng.uniform(-1, 2))); mu = 2 / al; reg = ("cr", mu, al)
        rho = rng.uniform(-0.97, 0.97, n)
        if rep % 4 == 0:
            rho[0] = 0.0
        Sig, C, _ = instance(n, True, rho=rho)
        cb = claimed_B(Sig, C, d, reg)
        rp = cb["rho_pi"][:d]
        res = optB(Sig, C, d, reg, 10, extra=[np.concatenate([cb["PB"].ravel(), cb["WB"].ravel()])])
        for fv, P, W in res:
            if fv < cb["val"] + 1e-10 * (1 + abs(cb["val"])):
                S = W @ Sig @ W.T
                ev = np.sort(np.linalg.eigvalsh(S))[::-1]
                tgt = np.sort(rp ** 2 / ((1 - rp ** 2) * al))[::-1]
                hasz = np.min(np.abs(rp)) < 1e-9
                rec(np.max(np.abs(ev - tgt)) < (3e-3 if hasz else 3e-4) * (1 + tgt.max()), f"D spectrum #{rep}", f"{ev} vs {tgt}")
                cr = 0.5 * np.linalg.slogdet(np.eye(d) + al * S)[1]
                rec(abs(cr + 0.5 * np.sum(np.log(1 - rp ** 2))) < 1e-4 * (1 + abs(cr)), f"D coding rate #{rep}", f"{cr}")
                lp = JB(P, W, Sig, C, reg) - omega(S, reg)
                rec(abs(lp - np.sum(rp ** 2) / al) < 1e-4 * (1 + abs(lp)), f"D L_pred #{rep}", f"{lp} vs {np.sum(rp**2)/al}")

# ---------- T6: high precision closed forms (phi = per-mode min; SETTING item 7 claims) ----------
def t6():
    mp.mp.dps = 40
    for _ in range(40):
        mu = mp.mpf(str(np.exp(rng.uniform(-2, 2)))); al = mp.mpf(str(np.exp(rng.uniform(-2, 3)))); nu = mp.mpf(str(np.exp(rng.uniform(-2, 2))))
        c = mp.mpf(str(rng.uniform(1e-3, 4.0)))
        # coding rate per-mode: min_{g>=0} c g - (mu/2) log(1+al g)
        tau = mu * al / 2
        g = max(mu / (2 * c) - 1 / al, 0)
        v = c * g - (mu / 2) * mp.log(1 + al * g)
        phi = (mu / 2 - c / al - (mu / 2) * mp.log(mu * al / (2 * c))) if c < tau else mp.mpf(0)
        rec(abs(v - phi) < mp.mpf(10) ** -30, "phi cr = per-mode value")
        h = lambda x: c * x - (mu / 2) * mp.log(1 + al * x)
        rec(all(h(g + e) >= v - mp.mpf(10) ** -35 for e in (mp.mpf("1e-6"), mp.mpf("0.1"), mp.mpf(3))) and (g == 0 or h(g * (1 - mp.mpf("1e-6"))) >= v), "cr per-mode min")
        tau = 2 * nu
        g = max(1 - c / (2 * nu), 0)
        v = c * g + nu * (g - 1) ** 2
        phi = (c - c * c / (4 * nu)) if c < tau else nu
        rec(abs(v - phi) < mp.mpf(10) ** -30, "phi mo = per-mode value")

if __name__ == "__main__":
    for t in (t0, t1, t2, t3, t4, t5, t6):
        before = (TESTS, len(FAILS))
        t()
        print(f"{t.__name__}: tests {TESTS - before[0]}, fails {len(FAILS) - before[1]}", flush=True)
    gaps = [float(s.split("= ")[-1]) for s in NOTES]
    print("nonsymmetric B: min (best found - bound) =", min(gaps) if gaps else None, " max =", max(gaps) if gaps else None)
    print("TOTAL tests", TESTS, "fails", len(FAILS))
    for f in FAILS[:60]:
        print("  FAIL:", f)
    json.dump(dict(tests=TESTS, fails=[list(f) for f in FAILS], nonsym_gap_min=min(gaps) if gaps else None, nonsym_gap_max=max(gaps) if gaps else None),
              open("./math/referees/m88_R1_refF/attack_result.json", "w"), indent=1)
