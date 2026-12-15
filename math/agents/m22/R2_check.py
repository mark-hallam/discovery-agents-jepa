#!/usr/bin/env python3
"""R2_check.py -- numerical test of the STATEMENT of R2 (output-scaling / virial identity:
at every output-stationary point the prediction-error covariance is a fixed function of the
embedding covariance).  Run: python3 -I R2_check.py"""
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import eigh

rng = np.random.default_rng(22)
FAIL = []
def check(cond, msg):
    if not cond:
        FAIL.append(msg); print("FAIL:", msg)

def stats(Z, Zp):
    T = Z.shape[0]
    Dz = Z - Zp
    E = Dz.T @ Dz / T
    Zc = Z - Z.mean(0)
    K = Zc.T @ Zc / T
    return E, K, Zc

def loss_cr(Z, Zp, mu, al):
    E, K, _ = stats(Z, Zp)
    return np.trace(E) - 0.5 * mu * np.linalg.slogdet(np.eye(K.shape[0]) + al * K)[1]

def loss_mo(Z, Zp, nu):
    E, K, _ = stats(Z, Zp)
    return np.trace(E) + nu * np.sum((K - np.eye(K.shape[0])) ** 2)

def dZ_cr(Z, Zp, mu, al):
    T, d = Z.shape
    E, K, Zc = stats(Z, Zp)
    G = np.linalg.inv(np.eye(d) + al * K)
    gZ = 2 * (Z - Zp) / T - mu * al * Zc @ G / T
    gZp = -2 * (Z - Zp) / T
    return gZ, gZp

def dZ_mo(Z, Zp, nu):
    T, d = Z.shape
    E, K, Zc = stats(Z, Zp)
    gZ = 2 * (Z - Zp) / T + 4 * nu * Zc @ (K - np.eye(d)) / T
    gZp = -2 * (Z - Zp) / T
    return gZ, gZp

def verify_identities(Z, Zp, kind, par, tag, tol, exch):
    E, K, _ = stats(Z, Zp)
    d = K.shape[0]
    sc = 1 + np.linalg.norm(E)
    kap, U = eigh(K)
    if kind == "cr":
        mu, al = par
        target = 0.5 * mu * al * K @ np.linalg.inv(np.eye(d) + al * K)
        check(np.linalg.norm(E - target) < tol * sc, f"{tag}: E = (mu alpha/2) K (I+alpha K)^-1  resid {np.linalg.norm(E-target):.2e}")
        check(np.trace(E) < mu * d / 2, f"{tag}: L_pred < mu d/2")
        Lval = np.sum(0.5 * mu * (al * kap / (1 + al * kap) - np.log(1 + al * kap)))
        check(abs(loss_cr(Z, Zp, mu, al) - Lval) < tol * (1 + abs(Lval)), f"{tag}: loss is the spectral function psi")
    else:
        nu, = par
        target = 2 * nu * K @ (np.eye(d) - K)
        check(np.linalg.norm(E - target) < tol * sc, f"{tag}: E = 2 nu K (I-K)  resid {np.linalg.norm(E-target):.2e}")
        check(kap.max() <= 1 + tol, f"{tag}: K <= I")
        check(np.trace(E) <= nu * d / 2 + tol, f"{tag}: L_pred <= nu d/2")
        Lval = nu * (d - np.sum(kap ** 2))
        check(abs(loss_mo(Z, Zp, nu) - Lval) < tol * (1 + abs(Lval)), f"{tag}: loss = nu (d - ||K||_F^2)")
    check(np.linalg.norm(E @ K - K @ E) < tol * sc * (1 + np.linalg.norm(K)), f"{tag}: E and K commute")
    if exch:   # per-mode level law in the eigenbasis of K, r_j = Corr(u_j^T z, u_j^T z')
        T = Z.shape[0]
        Zc = Z - Z.mean(0); Zpc = Zp - Zp.mean(0)
        for j in range(d):
            if kap[j] > 1e-3:
                a, b = Zc @ U[:, j], Zpc @ U[:, j]
                r = (a @ b / T) / np.sqrt((a @ a / T) * (b @ b / T))
                if kind == "cr":
                    mu, al = par
                    check(r > 1 - mu * al / 4 - tol and r < 1, f"{tag}: active mode needs r > 1 - mu alpha/4 (r={r})")
                    check(abs(kap[j] - (mu / (4 * (1 - r)) - 1 / al)) < 30 * tol * (1 + kap[j]), f"{tag}: water level kappa={kap[j]} r={r}")
                else:
                    nu, = par
                    check(r > 1 - nu - tol, f"{tag}: active mode needs r > 1 - nu")
                    check(abs(kap[j] - (1 - (1 - r) / nu)) < 30 * tol, f"{tag}: level kappa = 1-(1-r)/nu")

def make_pairs(T, n, exch=True):
    S = rng.standard_normal((n, n)); Nn = rng.standard_normal((n, n)) * rng.uniform(0.2, 0.7, n)
    s = rng.standard_normal((T, n)) @ S.T
    x = s + rng.standard_normal((T, n)) @ Nn.T + 0.3
    xp = s + rng.standard_normal((T, n)) @ Nn.T + 0.3
    if exch:   # symmetrise: the empirical law of (x, x') is exactly exchangeable
        x, xp = np.vstack([x, xp]), np.vstack([xp, x])
    return x, xp

# ---------------- Test 1: last linear layer on fixed (linear or nonlinear) features ----------------
def fit_last_layer(H, Hp, d, kind, par):
    p = H.shape[1]
    def fg(a):
        A = a.reshape(d, p); Z, Zp = H @ A.T, Hp @ A.T
        if kind == "cr":
            L = loss_cr(Z, Zp, *par); gZ, gZp = dZ_cr(Z, Zp, *par)
        else:
            L = loss_mo(Z, Zp, *par); gZ, gZp = dZ_mo(Z, Zp, *par)
        return L, (gZ.T @ H + gZp.T @ Hp).ravel()
    best = None
    for _ in range(2):
        res = minimize(fg, rng.standard_normal(d * p) * 0.5, jac=True, method="BFGS", options={"gtol": 1e-10, "maxiter": 5000})
        if best is None or res.fun < best.fun: best = res
    return best.x.reshape(d, p), np.linalg.norm(best.jac)

cnt = 0
for trial in range(8):
    n = int(rng.integers(3, 6)); d = int(rng.integers(1, 4)); exch = trial % 4 != 3
    x, xp = make_pairs(300, n, exch)
    if trial % 2 == 0:
        H, Hp = x, xp                                   # linear JEPA
    else:
        B = rng.standard_normal((6, n)) * 0.6; c = rng.standard_normal(6) * 0.3
        H, Hp = np.tanh(x @ B.T + c), np.tanh(xp @ B.T + c)   # frozen nonlinear trunk
    for kind, par in [("cr", (float(rng.uniform(0.5, 2.5)), float(rng.uniform(2.0, 9.0)))), ("mo", (float(rng.uniform(0.4, 3.0)),))]:
        A, gn = fit_last_layer(H, Hp, d, kind, par)
        check(gn < 1e-6, f"t1 optimiser did not converge ({gn})")
        verify_identities(H @ A.T, Hp @ A.T, kind, par, f"t1 trial {trial} {kind}", 2e-6, exch)
        cnt += 1

# ---------------- Test 2: fully trained small MLP  z = A tanh(Bx + c), all parameters ----------------
# Trunk: h = tanh(Bhat x + c) with the rows of Bhat = B normalised to unit length, so the trunk
# cannot saturate into exactly view-invariant features (with a free tanh trunk the coding-rate loss
# runs to -infinity and no stationary point exists; cf. R1(d)).  The last layer A is free.
def mlp_fg(theta, x, xp, n, hdim, d, kind, par):
    B = theta[:hdim * n].reshape(hdim, n); c = theta[hdim * n:hdim * n + hdim]; A = theta[hdim * n + hdim:].reshape(d, hdim)
    nb = np.linalg.norm(B, axis=1, keepdims=True); Bh = B / nb
    H, Hp = np.tanh(x @ Bh.T + c), np.tanh(xp @ Bh.T + c)
    Z, Zp = H @ A.T, Hp @ A.T
    if kind == "cr":
        L = loss_cr(Z, Zp, *par); gZ, gZp = dZ_cr(Z, Zp, *par)
    else:
        L = loss_mo(Z, Zp, *par); gZ, gZp = dZ_mo(Z, Zp, *par)
    gA = gZ.T @ H + gZp.T @ Hp
    gH, gHp = gZ @ A, gZp @ A
    gP, gPp = gH * (1 - H ** 2), gHp * (1 - Hp ** 2)
    gBh = gP.T @ x + gPp.T @ xp
    gB = (gBh - np.sum(gBh * Bh, axis=1, keepdims=True) * Bh) / nb
    gc = gP.sum(0) + gPp.sum(0)
    return L, np.concatenate([gB.ravel(), gc, gA.ravel()])

def mlp_embed(theta, x, xp, n, hdim, d):
    B = theta[:hdim * n].reshape(hdim, n); c = theta[hdim * n:hdim * n + hdim]; A = theta[hdim * n + hdim:].reshape(d, hdim)
    Bh = B / np.linalg.norm(B, axis=1, keepdims=True)
    return np.tanh(x @ Bh.T + c) @ A.T, np.tanh(xp @ Bh.T + c) @ A.T

nconv = {"cr": 0, "mo": 0}
for trial in range(4):
    n, hdim, d = 3, 5, 2
    x, xp = make_pairs(150, n, True)
    for kind, par in [("cr", (1.5, 6.0)), ("mo", (1.2,))]:
        th0 = rng.standard_normal(hdim * n + hdim + d * hdim) * 0.5
        # gradient check of the hand-written backprop
        L0, g0 = mlp_fg(th0, x, xp, n, hdim, d, kind, par)
        v = rng.standard_normal(th0.size); eps = 1e-6
        fd = (mlp_fg(th0 + eps * v, x, xp, n, hdim, d, kind, par)[0] - mlp_fg(th0 - eps * v, x, xp, n, hdim, d, kind, par)[0]) / (2 * eps)
        check(abs(fd - g0 @ v) < 1e-5 * (1 + abs(fd)), "t2 backprop gradient check")
        for attempt in range(4):
            res = minimize(mlp_fg, th0, args=(x, xp, n, hdim, d, kind, par), jac=True, method="BFGS", options={"gtol": 1e-9, "maxiter": 3000})
            gn = np.linalg.norm(res.jac)
            if gn < 1e-6: break
            th0 = rng.standard_normal(th0.size) * 0.5
        if gn >= 1e-6:
            continue        # optimiser did not converge on this instance: nothing to test (see nconv below)
        Z, Zp = mlp_embed(res.x, x, xp, n, hdim, d)
        verify_identities(Z, Zp, kind, par, f"t2 MLP trial {trial} {kind}", 1e-4, True)
        nconv[kind] += 1; cnt += 1
check(nconv["cr"] >= 2 and nconv["mo"] >= 2, f"t2 too few converged MLP stationary points {nconv}")
print("converged fully-trained MLP stationary points:", nconv)

# ---------------- Test 3: the 'iff' -- directional derivative formula at arbitrary (non-stationary) points ----------------
for trial in range(10):
    T, d = 200, int(rng.integers(1, 5))
    Z = rng.standard_normal((T, d)) @ rng.standard_normal((d, d)) + rng.standard_normal(d)
    Zp = Z + rng.standard_normal((T, d)) @ rng.standard_normal((d, d)) * 0.5
    Bm = rng.standard_normal((d, d)); t = 1e-6
    E, K, _ = stats(Z, Zp)
    mu, al, nu = 1.3, 2.7, 0.8
    fd = (loss_cr(Z @ (np.eye(d) + t * Bm).T, Zp @ (np.eye(d) + t * Bm).T, mu, al) - loss_cr(Z @ (np.eye(d) - t * Bm).T, Zp @ (np.eye(d) - t * Bm).T, mu, al)) / (2 * t)
    an = np.trace(Bm @ (2 * E - mu * al * K @ np.linalg.inv(np.eye(d) + al * K)))
    check(abs(fd - an) < 1e-6 * (1 + abs(an)), f"t3 cr derivative {fd} vs {an}")
    fd = (loss_mo(Z @ (np.eye(d) + t * Bm).T, Zp @ (np.eye(d) + t * Bm).T, nu) - loss_mo(Z @ (np.eye(d) - t * Bm).T, Zp @ (np.eye(d) - t * Bm).T, nu)) / (2 * t)
    an = np.trace(Bm @ (2 * E - 4 * nu * K @ (np.eye(d) - K)))
    check(abs(fd - an) < 1e-6 * (1 + abs(an)), f"t3 mo derivative {fd} vs {an}")

# ---------------- Test 4: saddle points of the linear model also satisfy the identity ----------------
n, d = 5, 2
Sg = np.diag(rng.uniform(0.5, 2.0, n)); m = np.array([0.2, 0.5, 0.9, 1.4, 3.0]); Dm = Sg * m     # commuting, M = diag(m)
mu, al = 1.0, 4.0                                                                         # tau = 2: four modes eligible
for sel in [(0, 1), (2, 3), (1, 3), (3,), ()]:
    W = np.zeros((d, n))
    for i, j in enumerate(sel):
        W[i, j] = np.sqrt((mu / (2 * m[j]) - 1 / al) / Sg[j, j])
    Kz = W @ Sg @ W.T; Ez = W @ Dm @ W.T
    g = 2 * W @ Dm - mu * al * np.linalg.solve(np.eye(d) + al * Kz, W @ Sg)
    check(np.linalg.norm(g) < 1e-12, f"t4 {sel} is a critical point")
    check(np.linalg.norm(Ez - 0.5 * mu * al * Kz @ np.linalg.inv(np.eye(d) + al * Kz)) < 1e-12, f"t4 identity at critical point {sel}")

# ---------------- Test 5: edge cases: collapsed encoder is output-stationary; scalar d=1 closed form ----------------
Z = np.zeros((10, 2)); E, K, _ = stats(Z, Z)
check(np.linalg.norm(E - 0.5 * 1.0 * 2.0 * K @ np.linalg.inv(np.eye(2) + 2.0 * K)) == 0, "t5 collapse satisfies identity")
for _ in range(20):
    e0, k0 = rng.uniform(0.05, 2), rng.uniform(0.1, 3); mu, al = rng.uniform(0.5, 3), rng.uniform(0.5, 5)
    # rescale z -> a z: stationary a^2 solves e0 = (mu/2) al k0/(1+al a^2 k0)  when mu al k0 > 2 e0
    if mu * al * k0 > 2 * e0:
        a2 = (mu * al * k0 / (2 * e0) - 1) / (al * k0)
        f = lambda a: a * a * e0 - 0.5 * mu * np.log(1 + al * a * a * k0)
        res = minimize(lambda a: f(a[0]), [1.0], method="Nelder-Mead", options={"xatol": 1e-12, "fatol": 1e-15})
        check(abs(res.x[0] ** 2 - a2) < 1e-6, "t5 scalar stationary scale")
        check(abs(a2 * e0 - 0.5 * mu * al * a2 * k0 / (1 + al * a2 * k0)) < 1e-12, "t5 scalar identity")

if FAIL:
    print(f"CHECK FAIL ({len(FAIL)} failures)"); sys.exit(1)
print(f"stationary points verified: {cnt}")
print("CHECK PASS"); sys.exit(0)
