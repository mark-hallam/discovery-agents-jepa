#!/usr/bin/env python3
"""R2_check.py -- numerical test of the STATEMENT of R2 (drop rule, competition inequality and the explicit
counterexample for Gaussian linear LeJEPA with population SIGReg).  Run: python3 -I R2_check.py"""
import sys, time
import numpy as np
from scipy import integrate, optimize

t0 = time.time()
S2P, SP = np.sqrt(2 * np.pi), np.sqrt(np.pi)
C0 = S2P - SP / 2; S0 = S2P - 2 * SP + S2P / np.sqrt(3)
SG = lambda s: S2P * ((1 + 2 * s) ** -0.5 - 2 * (2 + s) ** -0.5 + 3 ** -0.5)
dSG = lambda s: S2P * (-(1 + 2 * s) ** -1.5 + (2 + s) ** -1.5)
fails = []
def check(name, cond, info=""):
    if not cond:
        fails.append(name); print("FAIL", name, info)

def nodes(d):
    if d == 2:
        th = 2 * np.pi * np.arange(400) / 400
        return np.stack([np.cos(th), np.sin(th)], 1), np.full(400, 1 / 400)
    x, w = np.polynomial.legendre.leggauss(40); ph = 2 * np.pi * np.arange(80) / 80
    X, PH = np.meshgrid(x, ph, indexing='ij'); s = np.sqrt(1 - X ** 2)
    return np.stack([s * np.cos(PH), s * np.sin(PH), X], -1).reshape(-1, 3), (np.repeat(w[:, None], 80, 1) / 160).ravel()
NODES = {d: nodes(d) for d in (2, 3)}
def F(C):                                   # E_u S_G(u^T C u)
    U, w = NODES[C.shape[0]]
    return w @ SG(np.einsum('ki,ij,kj->k', U, C, U))

rng = np.random.default_rng(63)
# ---- S_G is S(N(0,s)) (definition by characteristic functions), S_G(0)=S0, S_G(1)=0, S_G' >= -c0
for s in [0.0, 0.3, 1.0, 4.0]:
    f = lambda t: (np.exp(-s * t * t / 2) - np.exp(-t * t / 2)) ** 2 * np.exp(-t * t / 2)
    check("S_G closed form", abs(integrate.quad(f, -np.inf, np.inf)[0] - SG(s)) < 1e-10)
check("S_G(0), S_G(1)", abs(SG(0) - S0) < 1e-14 and abs(SG(1.0)) < 1e-14)
ss = np.concatenate([np.linspace(0, 10, 100001), np.logspace(1, 8, 500)])
check("S_G' >= -c0", np.all(dSG(ss) >= -C0 - 1e-14) and np.all(dSG(ss[1:]) > -C0))

# ---- (A) drop rule
def gauss_model(n, d):
    A = rng.normal(size=(n, n)); Sig = A @ A.T + 0.3 * np.eye(n)
    Q, _ = np.linalg.qr(rng.normal(size=(n, n))); rho = np.sort(rng.uniform(0.2, 0.999, n))[::-1]
    w_, V_ = np.linalg.eigh(Sig); Sh = V_ @ np.diag(np.sqrt(w_)) @ V_.T; Shi = V_ @ np.diag(w_ ** -0.5) @ V_.T
    M = Q @ np.diag(2 * (1 - rho)) @ Q.T                      # whitened D; x' = Sh (R xi + sqrt(I-R^2) zeta)
    return Sig, Sh, Shi, Sh @ M @ Sh, Q, 2 * (1 - rho)
for (n, d) in [(2, 2), (3, 2), (4, 2), (3, 3), (4, 3)]:
    Sig, Sh, Shi, D, Q, mu = gauss_model(n, d)
    for jsplit in range(0, n + 1):                           # theta just below mu[jsplit]: mu sorted increasing
        if jsplit == 0: theta = mu[0] * 0.999999           # everything dropped (theta <= all mu): equality case mu_j >= theta
        elif jsplit == n: theta = mu[-1] * 1.5              # nothing dropped
        else: theta = mu[jsplit] if rng.random() < 0.5 else 0.5 * (mu[jsplit - 1] + mu[jsplit])
        lam = theta * d / (theta * d + C0)                  # theta = lam c0 / ((1-lam) d)
        bad = mu >= theta - 1e-15; Pi = Q[:, bad] @ Q[:, bad].T
        L = lambda W: (1 - lam) * np.trace(W @ D @ W.T) + lam * F(W @ Sig @ W.T)
        for sc in [1e-2, 0.3, 1, 3]:
            for _ in range(4):
                W = rng.normal(size=(d, n)) * sc; Wo = W @ Sh @ (np.eye(n) - Pi) @ Shi
                gap = L(W) - L(Wo)
                check(f"(A) projection improves n={n} d={d}", gap > -1e-12 and (gap > 0 or np.allclose(W, Wo)), gap)
        if jsplit in (0, 1, n - 1) and d == 2:
            # optimiser test with a margin: theta strictly between consecutive mu's (or below all of them)
            th2 = 0.8 * mu[0] if jsplit == 0 else np.sqrt(mu[jsplit - 1] * mu[jsplit])
            lam2 = th2 * d / (th2 * d + C0); bad2 = mu >= th2; Pi2 = Q[:, bad2] @ Q[:, bad2].T
            L2 = lambda W: (1 - lam2) * np.trace(W @ D @ W.T) + lam2 * F(W @ Sig @ W.T)
            best = None
            for _ in range(3):
                r = optimize.minimize(lambda w: L2(w.reshape(d, n)), rng.normal(size=d * n), method='BFGS', options={'gtol': 1e-9})
                if best is None or r.fun < best.fun: best = r
            Wb = best.x.reshape(d, n)
            check(f"(A) minimiser kills dropped directions n={n}", np.abs(Wb @ Sh @ Pi2).max() < 2e-3, np.abs(Wb @ Sh @ Pi2).max())
            sv = np.linalg.svd(Wb, compute_uv=False)
            check(f"(A) rank bound n={n}", np.sum(sv > 2e-3) <= np.sum(~bad2), (sv, np.sum(~bad2)))
    print(f"(A) n={n} d={d} done  t={time.time()-t0:.1f}s")

# ---- (B) competition inequality: d/dc E_u S_G(u^T(C + c e e^T)u) > -c0/d unless (C,c) = (0,0)
for d in (2, 3):
    U, w = NODES[d]
    for _ in range(300):
        k = rng.integers(1, d + 1); G = rng.normal(size=(d, k)) * rng.choice([1e-3, 0.1, 1, 5]); C = G @ G.T
        e = rng.normal(size=d); e /= np.linalg.norm(e); c = rng.choice([0.0, 0.0, 1e-3, 1, 10])
        ue2 = (U @ e) ** 2
        drive = w @ (ue2 * dSG(np.einsum('ki,ij,kj->k', U, C, U) + c * ue2))
        check("(B) strict", drive > -C0 / d, drive + C0 / d)
    check("(B) equality at collapse", abs(w @ ((U[:, 0]) ** 2 * dSG(0 * U[:, 0])) + C0 / d) < 1e-12)

# ---- (C) explicit counterexample: d = n = 2, Sigma = I, D = diag(0, mu2), a = (1-lam) mu2/lam in [0.77, 0.81]
q = 0.24; kappa = S2P * (3 * (1 + 2 * q) ** -2.5 - 1.5 * 2 ** -2.5)
xs = np.linspace(0, 200, 400001)
check("(C) slope lemma", np.all(-dSG(xs) <= C0 - kappa * np.minimum(xs, q) + 1e-13))
check("(C) window", 0.81 < C0 / 2 and (C0 - 0.77) * q < S0 / 2 and 0.77 > C0 / 2 - kappa * q / 8)
U2, w2 = NODES[2]
Phi = lambda c1, c2: w2 @ SG(c1 * U2[:, 0] ** 2 + c2 * U2[:, 1] ** 2)
check("(C) Phi(1,0) <= S0/2", Phi(1.0, 0.0) <= S0 / 2)
r1 = optimize.minimize_scalar(lambda c: Phi(c, 0.0), bounds=(0, 30), method='bounded', options={'xatol': 1e-10})
m_rank1 = r1.fun
for a in [0.77, 0.79, 0.81]:
    J = lambda W: a * (W[:, 1] @ W[:, 1]) + F(W @ W.T)       # L(W)/lam
    for j in (0, 1):                                         # (i) collapse is unstable along both data directions
        W = np.zeros((2, 2)); W[0, j] = 5e-3
        check(f"(C)(i) a={a} unstable dir {j+1}", J(W) < S0)
    # single-direction comparator (data = direction 2 only): not collapsed
    cg = np.logspace(-7, 1, 321); vg = np.array([a * c + Phi(c, 0.0) for c in cg])
    check(f"(C)(i) a={a} direction 2 alone is kept", vg.min() < S0 - 1e-12, vg.min() - S0)
    # (ii) every W with W e2 != 0 is beaten by the explicit W' of the proof (W' e2 = 0)
    for sc in [1e-3, 1e-2, 0.1, 0.3, 0.5, 1, 2, 5, 20]:
        for _ in range(60):
            W = rng.normal(size=(2, 2)) * sc
            if rng.random() < 0.2: W = np.outer(rng.normal(size=2), rng.normal(size=2)) * sc   # rank one
            if rng.random() < 0.2: W[:, 0] *= rng.choice([0, 1e-3])                              # tiny direction 1
            c = np.sort(np.linalg.eigvalsh(W @ W.T))[::-1]; c = np.maximum(c, 0)
            if c[1] > 1e-14 * max(1, c[0]) and c[0] <= q: Wp = np.array([[1.0, 0], [0, 0]])
            else: Wp = np.array([[np.sqrt(c[0]), 0], [0, 0]])
            check(f"(C)(ii) a={a} beaten", J(Wp) < J(W), (sc, J(W) - J(Wp)))
    # (ii') global search over W: the minimum is rank one, ignores x2, equals min_c Phi(c,0)
    best = None
    for st in range(12):
        r = optimize.minimize(lambda w: J(w.reshape(2, 2)), rng.normal(size=4) * rng.choice([0.2, 1, 2]), method='BFGS', options={'gtol': 1e-10})
        if best is None or r.fun < best.fun: best = r
    Wb = best.x.reshape(2, 2)
    check(f"(C) a={a} global min ignores x2", np.linalg.norm(Wb[:, 1]) < 1e-3 and abs(best.fun - m_rank1) < 1e-8 and np.linalg.norm(Wb[:, 0]) > 0.5,
          (Wb, best.fun, m_rank1))
    g1, g2 = np.meshgrid(np.linspace(0, 6, 121), np.linspace(0.01, 6, 120), indexing='ij')
    vals = np.array([[a * min(x, y) + Phi(max(x, y), min(x, y)) for y in g2[0]] for x in g1[:, 0]])
    check(f"(C) a={a} grid: no rank-two point beats rank one", vals.min() > m_rank1, vals.min() - m_rank1)
    print(f"(C) a={a}: min J = {best.fun:.8f} = min_c Phi(c,0) = {m_rank1:.8f} at c1 = {r1.x:.4f}; |W e2| = {np.linalg.norm(Wb[:,1]):.1e}  t={time.time()-t0:.1f}s")
# numerical (not claimed) location of the true competition threshold in d=2
tau = -(w2 @ (U2[:, 1] ** 2 * dSG(r1.x * U2[:, 0] ** 2)))
print(f"info: entry threshold at the rank-one optimum tau = {tau:.4f} vs c0/2 = {C0/2:.4f} (numerical, not part of the claim)")

print("elapsed %.1fs" % (time.time() - t0))
if fails:
    print("CHECK FAIL:", sorted(set(fails))); sys.exit(1)
print("CHECK PASS"); sys.exit(0)
