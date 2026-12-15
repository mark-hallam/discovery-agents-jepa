#!/usr/bin/env python3
"""R1_check.py -- numerical test of the STATEMENT of R1 (exact collapse threshold of linear LeJEPA
with population SIGReg, arbitrary centred data).  Run: python3 -I R1_check.py"""
import sys, time
import numpy as np
from scipy import integrate, optimize, linalg

t_start = time.time()
S2P, SP = np.sqrt(2 * np.pi), np.sqrt(np.pi)
C0 = S2P - SP / 2                      # sqrt(2 pi)(1 - 2^{-3/2})
S0 = S2P - 2 * SP + S2P / np.sqrt(3)   # S(delta_0)
fails = []
def check(name, cond, info=""):
    if not cond:
        fails.append(name); print("FAIL", name, info)

def S_disc(y, p):
    """population Epps-Pulley functional S of the law sum_i p_i delta_{y_i}; y has shape (..., m)."""
    diff = y[..., :, None] - y[..., None, :]
    quad = np.einsum('i,...ij,j->...', p, np.exp(-diff ** 2 / 2), p)
    return S2P * quad - 2 * SP * (np.exp(-y ** 2 / 4) @ p) + S2P / np.sqrt(3)

def S_by_definition(y, p):
    f = lambda t: abs(np.sum(p * np.exp(1j * t * y)) - np.exp(-t * t / 2)) ** 2 * np.exp(-t * t / 2)
    return integrate.quad(f, -40, 40, limit=400, epsabs=1e-13, epsrel=1e-13)[0]

def sphere_nodes(d):
    if d == 1:
        return np.array([[1.0]]), np.array([1.0])          # S is even, u = +1 and -1 agree
    if d == 2:
        th = 2 * np.pi * np.arange(120) / 120
        return np.stack([np.cos(th), np.sin(th)], 1), np.full(120, 1 / 120)
    if d == 3:
        x, w = np.polynomial.legendre.leggauss(16)
        ph = 2 * np.pi * np.arange(32) / 32
        X, PH = np.meshgrid(x, ph, indexing='ij'); Wt = np.repeat(w[:, None], 32, 1) / (2 * 32)
        s = np.sqrt(1 - X ** 2)
        return np.stack([s * np.cos(PH), s * np.sin(PH), X], -1).reshape(-1, 3), Wt.ravel()
    raise ValueError

class Model:
    """finite joint law: atom k has probability pi[k], views (a[k], b[k]) in R^n x R^n (both centred)."""
    def __init__(self, a, b, pi, d):
        self.pi = pi; self.a = a - pi @ a; self.b = b - pi @ b; self.d = d; self.n = a.shape[1]
        self.U, self.wu = sphere_nodes(d)
        self.Sx = (self.a.T * pi) @ self.a; self.Sx2 = (self.b.T * pi) @ self.b
        self.Sbar = (self.Sx + self.Sx2) / 2
        assert np.linalg.eigvalsh(self.Sbar)[0] > 1e-6 and np.linalg.eigvalsh(self.Sx)[0] > 1e-6   # hypothesis: nonsingular
        self.K = (self.b.T * pi) @ self.a                       # E x' x^T
        dd = self.a - self.b; self.D = (dd.T * pi) @ dd
        ev, V = linalg.eigh(self.D, self.Sbar); self.mu_id = max(ev[0], 0.0); self.v_id = V[:, 0]
        self.N = self.Sx2 - self.K @ np.linalg.solve(self.Sx, self.K.T)
        ev, V = linalg.eigh(self.N, self.Sbar); self.mu_lin = max(ev[0], 0.0)
    def R(self, W):
        ya = self.U @ W @ self.a.T; yb = self.U @ W @ self.b.T      # (nodes, atoms)
        return 0.5 * self.wu @ (S_disc(ya, self.pi) + S_disc(yb, self.pi))
    def L_id(self, W, lam):
        return (1 - lam) * np.trace(W @ self.D @ W.T) + lam * self.R(W)
    def L_lin(self, W, P, lam):
        r = (P @ W @ self.a.T - W @ self.b.T)
        return (1 - lam) * np.sum(self.pi * np.sum(r ** 2, 0)) + lam * self.R(W)

rng = np.random.default_rng(20261215)

# ---- (0) kernel form of S agrees with the characteristic-function definition; S(delta_0) = S0
for _ in range(4):
    m = rng.integers(1, 5); p = rng.dirichlet(np.ones(m)); y = rng.normal(size=m) * 2
    check("S kernel form", abs(S_disc(y, p) - S_by_definition(y, p)) < 1e-9)
check("S0", abs(S_disc(np.array([0.0]), np.array([1.0])) - S0) < 1e-13 and abs(C0 - S2P * (1 - 2 ** -1.5)) < 1e-14)

# ---- (f) scalar inequality for centred laws (discrete, and N(0,s) via closed form)
phi = lambda q: np.exp(-q) - 1 + q
worst = np.inf
for _ in range(4000):
    m = rng.integers(2, 8); p = rng.dirichlet(np.ones(m) * rng.choice([0.2, 1, 5]))
    y = rng.standard_normal(m) * rng.choice([1e-3, 1e-2, 0.1, 1, 3, 10, 100]); y = y - p @ y
    gap = S_disc(y, p) - (S0 - C0 * (p @ y ** 2) + 2 * SP * (np.sqrt(2) - 1) * (p @ phi(y ** 2 / 4)))
    worst = min(worst, gap)
check("scalar inequality (discrete)", worst > -1e-12, worst)
s = np.concatenate([np.linspace(0, 5, 5001), np.logspace(0.7, 6, 400)])
SG = S2P * ((1 + 2 * s) ** -0.5 - 2 * (2 + s) ** -0.5 + 3 ** -0.5)
Ephi = (1 + s / 2) ** -0.5 - 1 + s / 4                      # E phi(y^2/4), y ~ N(0,s)
check("scalar inequality (Gaussian)", np.all(SG - (S0 - C0 * s + 2 * SP * (np.sqrt(2) - 1) * Ephi) > -1e-12))

def random_model(n, d, m, exch, perfect_dir=False, rademacher=False):
    if rademacher:
        a = rng.choice([-1.0, 1.0], size=(m, n)); b = np.where(rng.random((m, n)) < 0.8, a, -a)
        return Model(a, b, np.full(m, 1 / m), d)
    if exch:   # symmetric joint law on pairs of atoms -> exchangeable second moments
        k = max(n + 2, int(np.sqrt(m))); atoms = rng.normal(size=(k, n)) * rng.uniform(0.3, 2)
        J = rng.random((k, k)) ** 3 + 4 * np.diag(rng.random(k)); J = (J + J.T); J /= J.sum()
        ii, jj = np.meshgrid(np.arange(k), np.arange(k), indexing='ij')
        return Model(atoms[ii.ravel()], atoms[jj.ravel()], J.ravel(), d)
    a = rng.standard_t(3, size=(m, n)) * rng.uniform(0.3, 2)
    b = a @ rng.normal(size=(n, n)) * 0.3 + a * rng.uniform(0.5, 1) + rng.normal(size=(m, n)) * rng.uniform(0.3, 0.8)
    if perfect_dir: b[:, 0] = a[:, 0]
    return Model(a, b, rng.dirichlet(np.ones(m) * 2), d)

def test_identity(M, tag):
    d, n = M.d, M.n; L0 = lambda lam: lam * S0
    check(tag + " L(0)", abs(M.L_id(np.zeros((d, n)), 0.3) - 0.3 * S0) < 1e-12)
    lam_star = d * M.mu_id / (d * M.mu_id + C0)
    # (b) global minimum for lam <= lam*
    for lam in [lam_star, 0.9 * lam_star, 0.5 * lam_star]:
        if lam <= 0: continue
        for sc in [1e-3, 1e-2, 0.1, 0.5, 1, 3, 10]:
            for _ in range(6):
                W = rng.normal(size=(d, n)) * sc
                if rng.random() < 0.3: W = np.outer(rng.normal(size=d), M.v_id) * sc
                check(tag + " (b) random W", M.L_id(W, lam) - L0(lam) > -1e-11, (lam, sc))
        for _ in range(2):
            r = optimize.minimize(lambda w: M.L_id(w.reshape(d, n), lam), rng.normal(size=d * n) * rng.choice([0.3, 2]), method='BFGS', options={'maxiter': 150})
            check(tag + " (b) optimiser", r.fun > L0(lam) - 1e-9, (lam, r.fun - L0(lam)))
            if lam < 0.6 * lam_star: check(tag + " (b) argmin=0", np.abs(r.x).max() < 1e-3, np.abs(r.x).max())
    # (c) not a local minimum for lam > lam*, with the stated second-order coefficient
    for lam in [lam_star + 0.03 * (1 - lam_star), lam_star + 0.5 * (1 - lam_star)]:
        e = rng.normal(size=d); e /= np.linalg.norm(e)
        for eps in [1e-2, 3e-3]:
            check(tag + " (c) descent", M.L_id(eps * np.outer(e, M.v_id), lam) < L0(lam), (lam, eps))
        v = rng.normal(size=n); eps = 2e-3
        coef = (M.L_id(eps * np.outer(e, v), lam) - L0(lam)) / eps ** 2
        pred = (1 - lam) * v @ M.D @ v - lam * C0 / d * v @ M.Sbar @ v
        check(tag + " (c) coefficient", abs(coef - pred) < 1e-3 * (1 + abs(pred)) * (1 + (v @ v) ** 2), (coef, pred))
    return lam_star

def test_linear(M, tag, exch):
    d, n = M.d, M.n
    lam_star = d * M.mu_lin / (d * M.mu_lin + C0)
    for lam in [lam_star, 0.8 * lam_star]:
        if lam <= 0: continue
        for sc in [1e-2, 0.1, 1, 5]:
            for _ in range(6):
                W = rng.normal(size=(d, n)) * sc; P = rng.normal(size=(d, d)) * rng.choice([0.3, 1, 3])
                if rng.random() < 0.5:      # best linear predictor for this W
                    C = W @ M.Sx @ W.T; P = (W @ M.K @ W.T) @ np.linalg.pinv(C)
                check(tag + " (d) random (W,P)", M.L_lin(W, P, lam) - lam * S0 > -1e-11, (lam, sc))
        f = lambda z: M.L_lin(z[:d * n].reshape(d, n), z[d * n:].reshape(d, d), lam)
        r = optimize.minimize(f, rng.normal(size=d * n + d * d) * 0.5, method='BFGS', options={'maxiter': 150})
        check(tag + " (d) optimiser", r.fun > lam * S0 - 1e-9, r.fun - lam * S0)
    if exch:
        check(tag + " K symmetric", np.allclose(M.K, M.K.T) and np.allclose(M.Sx, M.Sx2))
        Lc = np.linalg.cholesky(M.Sx); Rc = np.linalg.solve(Lc, np.linalg.solve(Lc, M.K).T)   # whitened K
        ev, Q = np.linalg.eigh((Rc + Rc.T) / 2); i = np.argmax(np.abs(ev)); rho = ev[i]
        check(tag + " mu_lin = 1 - rho^2", abs(M.mu_lin - (1 - rho ** 2)) < 1e-9, (M.mu_lin, 1 - rho ** 2))
        check(tag + " mu_id = 2(1-rho_max)", abs(M.mu_id - 2 * (1 - ev.max())) < 1e-9)
        v = np.linalg.solve(Lc.T, Q[:, i]); e = np.eye(d)[0]
        for lam in [lam_star + 0.03 * (1 - lam_star), lam_star + 0.5 * (1 - lam_star)]:
            for eps in [1e-2, 3e-3]:
                check(tag + " (e) descent", M.L_lin(eps * np.outer(e, v), rho * np.outer(e, e), lam) < lam * S0, (lam, eps))

cfgs = [(1, 1, 5, False), (2, 1, 6, False), (3, 2, 7, False), (2, 2, 9, True), (3, 2, 16, True),
        (2, 3, 6, False), (2, 3, 9, True), (4, 2, 12, False)]
for (n, d, m, exch) in cfgs:
    M = random_model(n, d, m, exch); tag = f"n={n},d={d},exch={exch}"
    ls = test_identity(M, tag); test_linear(M, tag, exch)
    print(f"{tag}: mu_id={M.mu_id:.4f} lam*_id={ls:.4f} mu_lin={M.mu_lin:.4f}  t={time.time()-t_start:.1f}s")

# edge cases: Rademacher views; a perfectly predictable direction (mu_id = 0 -> lam* = 0: never collapsed)
M = random_model(2, 2, 16, False, rademacher=True); test_identity(M, "rademacher"); test_linear(M, "rademacher", False)
M = random_model(3, 2, 7, False, perfect_dir=True)
check("perfect direction mu=0", M.mu_id < 1e-12)
for lam in [1e-3, 0.05, 0.5]:
    check("perfect direction: collapse never a minimum", M.L_id(1e-2 * np.outer([1.0, 0.0], M.v_id), lam) < lam * S0)
# dimension dilution: same data, lam* = d mu/(d mu + c0) increases with d, and at fixed lam collapse flips to global min
a = rng.normal(size=(8, 2)); b = 0.9 * a + 0.4 * rng.normal(size=(8, 2)); pi = np.full(8, 1 / 8)
ls = [];
for d in (1, 2, 3):
    M = Model(a, b, pi, d); ls.append(d * M.mu_id / (d * M.mu_id + C0))
check("lam* increasing in d", ls[0] < ls[1] < ls[2], ls)
lam = 0.5 * (ls[0] + ls[1])     # d=1: not collapsed (lam > lam*_1); d=2: collapsed (lam < lam*_2)
M1 = Model(a, b, pi, 1); M2 = Model(a, b, pi, 2)
check("dilution d=1 escapes", M1.L_id(1e-2 * M1.v_id[None, :], lam) < lam * S0)
r = optimize.minimize(lambda w: M2.L_id(w.reshape(2, 2), lam), rng.normal(size=4), method='BFGS', options={'maxiter': 150})
check("dilution d=2 collapsed", r.fun > lam * S0 - 1e-9 and np.abs(r.x).max() < 1e-2, (r.fun - lam * S0, r.x))

print("elapsed %.1fs" % (time.time() - t_start))
if fails:
    print("CHECK FAIL:", sorted(set(fails))); sys.exit(1)
print("CHECK PASS"); sys.exit(0)
