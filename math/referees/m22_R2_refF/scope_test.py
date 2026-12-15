#!/usr/bin/env python3
"""Scope objections (referee refF, m22/R2).
(a) Weight decay lam*||A||_F^2 on the free output layer (a penalty that DOES depend on A; excluded by the Remark,
    but not by the title's 'every stationary point of any encoder with a free linear output layer').
    Expect: identity (i)/(ii) fails; exact replacement is E + lam*A A^T = (mu alpha/2) K (I+alpha K)^-1.
(b) Remark's implicit hypothesis E||h||^2 < inf: not testable numerically; pointer only.
"""
import numpy as np
from scipy import optimize
rng = np.random.default_rng(7)
N, p, d = 200, 4, 2
H = rng.normal(size=(N, p)); Hp = 0.9 * H + 0.44 * rng.normal(size=(N, p))
M = (H - Hp).T @ (H - Hp) / N; Hc = H - H.mean(0); C = Hc.T @ Hc / N
mu, al, nu, lam = 4.0, 2.0, 1.5, 0.05
I = np.eye(d)
def g_cr(a, lam):
    A = a.reshape(d, p); K = A @ C @ A.T
    return (2 * A @ M - mu * al * np.linalg.solve(I + al * K, A @ C) + 2 * lam * A).ravel()
def g_mo(a, lam):
    A = a.reshape(d, p); K = A @ C @ A.T
    return (2 * A @ M + 4 * nu * (K - I) @ A @ C + 2 * lam * A).ravel()
for name, g, claim in (("cr", g_cr, lambda K: mu * al / 2 * K @ np.linalg.inv(I + al * K)), ("mo", g_mo, lambda K: 2 * nu * K @ (I - K))):
    for l in (0.0, lam):
        best = None
        for s in range(20):
            a = optimize.least_squares(lambda a: g(a, l), rng.normal(size=d * p), xtol=1e-15, ftol=1e-15, gtol=1e-15).x
            A = a.reshape(d, p); K = A @ C @ A.T
            if np.linalg.norm(g(a, l)) < 1e-10 and np.linalg.eigvalsh(K).min() > 1e-3:
                best = A; break
        A = best; E = A @ M @ A.T; K = A @ C @ A.T
        print(f"{name} weight_decay={l}: |grad_A|={np.linalg.norm(g(A.ravel(), l)):.1e}  ||E - claim(K)||_F={np.linalg.norm(E - claim(K)):.3e}"
              f"  ||E + lam*A A^T - claim(K)||_F={np.linalg.norm(E + l * A @ A.T - claim(K)):.3e}")
