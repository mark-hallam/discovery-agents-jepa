#!/usr/bin/env python3
"""refF: exact (mpmath, 30 digits) re-evaluation of S for the QP mixtures that extra_checks.py (b)
reported 6e-10 .. 4e-9 BELOW S* for k=1 with tau_max=1e16.  For mu = sum_i v_i N(0, tau_i P):
  S(mu) = sqrt(2pi) [ sum_ij v_i v_j F(tau_i+tau_j) - 2 sum_i v_i F(tau_i/2)/sqrt(2) ] + sqrt(2pi/3),
  F(c) = E (1 + c B)^(-1/2) = 2F1(1/2, k/2; d/2; -c),  B ~ Beta(k/2,(d-k)/2).
Run: python3 -I exact_recheck.py"""
import numpy as np, scipy.optimize as so, mpmath as mp
mp.mp.dps = 30
x, w = np.polynomial.legendre.leggauss(3000)

def Sstar(k, d):
    b = mp.mpf(d - k) / 2
    ell = lambda t: mp.gamma(b) * mp.hyperu(b, mp.mpf(3 - k) / 2, t)
    I = 2 * mp.quad(lambda s: mp.exp(-3 * s * s / 2) * ell(s * s) ** 2 / ell(s * s / 2), [0, 0.01, 0.1, 0.5, 1, 2, 4, 8, 14])
    return mp.sqrt(2 * mp.pi / 3) - I / mp.beta(mp.mpf(k) / 2, b)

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

for (k, d) in [(1, 2), (1, 10)]:
    Ss = Sstar(k, d)
    tau = 1 + np.concatenate([[0], np.geomspace(1e-2, 1e16, 110)])
    Sd, v = qp(k, d, tau)
    keep = [i for i in range(len(v)) if v[i] > 1e-14]
    vv = [mp.mpf(float(v[i])) for i in keep]; tot = sum(vv); vv = [a / tot for a in vv]
    tt = [mp.mpf(float(tau[i])) for i in keep]
    F = lambda c: mp.hyp2f1(mp.mpf(1) / 2, mp.mpf(k) / 2, mp.mpf(d) / 2, -c)
    quad = sum(vv[i] * vv[j] * F(tt[i] + tt[j]) * (1 if i == j else 2) for i in range(len(vv)) for j in range(i, len(vv)))
    lin = sum(vv[i] * F(tt[i] / 2) for i in range(len(vv))) / mp.sqrt(2)
    Sex = mp.sqrt(2 * mp.pi) * (quad - 2 * lin) + mp.sqrt(2 * mp.pi / 3)
    print(f"k={k} d={d}: double-quadrature S-S* = {Sd-float(Ss):.3e};  EXACT S-S* = {mp.nstr(Sex-Ss, 6)}  "
          f"(atoms kept {len(vv)});  genuine counterexample: {Sex < Ss}", flush=True)
