#!/usr/bin/env python3
"""refF extra checks for m17/R1 (run: python3 -I extra_checks.py).
(a) QP over Gaussian scale mixtures restricted to tau >= 1 still reaches S* (consistent with T >= 1);
(b) for k=1 the QP gap is a truncation effect of the log-heavy tail: it shrinks as tau_max grows, never below S*."""
import numpy as np, scipy.optimize as so, mpmath as mp
mp.mp.dps = 20
x, w = np.polynomial.legendre.leggauss(3000)

def Sstar(k, d):
    b = mp.mpf(d - k) / 2
    ell = lambda t: mp.gamma(b) * mp.hyperu(b, mp.mpf(3 - k) / 2, t)
    I = 2 * mp.quad(lambda s: mp.exp(-3 * s * s / 2) * ell(s * s) ** 2 / ell(s * s / 2), [0, 0.01, 0.1, 0.5, 1, 2, 4, 8, 14])
    return float(mp.sqrt(2 * mp.pi / 3) - I / mp.beta(mp.mpf(k) / 2, b))

def qp(k, d, tau):
    phi = (x + 1) * np.pi / 4
    W = w * np.sin(phi) ** (k - 1) * np.cos(phi) ** (d - k - 1); W /= W.sum(); B = np.sin(phi) ** 2
    K = np.sqrt(2 * np.pi) * np.einsum("m,mij->ij", W, (1 + B[:, None, None] * (tau[None, :, None] + tau[None, None, :])) ** -0.5)
    c = np.sqrt(2 * np.pi) * ((2 + np.outer(B, tau)) ** -0.5 * W[:, None]).sum(0)
    n = len(c); f = lambda v: v @ K @ v - 2 * c @ v; g = lambda v: 2 * (K @ v) - 2 * c
    r = so.minimize(f, np.full(n, 1 / n), jac=g, method="SLSQP", bounds=[(0, 1)] * n,
                    constraints=[{"type": "eq", "fun": lambda v: v.sum() - 1, "jac": lambda v: np.ones(n)}],
                    options={"maxiter": 1500, "ftol": 1e-15})
    v = np.clip(r.x, 0, None); v /= v.sum()
    return f(v) + np.sqrt(2 * np.pi / 3), v

for (k, d) in [(3, 4), (4, 9), (2, 3)]:
    Ss = Sstar(k, d)
    tau = 1 + np.concatenate([[0], np.geomspace(1e-3, 1e5, 90)])
    S, v = qp(k, d, tau)
    print(f"(a) k={k} d={d} tau>=1 only: minQP-S* = {S-Ss:.3e}  (S*={Ss:.12f})  below S*: {S < Ss - 1e-10}", flush=True)
for (k, d) in [(1, 2), (1, 10)]:
    Ss = Sstar(k, d)
    for tmax in [3e3, 1e8, 1e16, 1e40]:
        tau = 1 + np.concatenate([[0], np.geomspace(1e-2, tmax, 110)])
        S, v = qp(k, d, tau)
        print(f"(b) k={k} d={d} tau_max={tmax:.0e}: minQP-S* = {S-Ss:.3e}  below S*: {S < Ss - 1e-10}", flush=True)
