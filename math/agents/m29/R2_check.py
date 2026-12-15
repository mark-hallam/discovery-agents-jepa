#!/usr/bin/env python3
"""R2_check.py -- numerical test of the STATEMENT of R2 (expected finite-batch SIGReg and collapse).

 A. sample statistic EP_N: closed form vs direct numerical integration of its definition.
 B. (a) T_N(Y) = E EP_N: exact enumeration over all K^N batches of a discrete law vs the closed form.
 C. (b) N = 1: T_1(Y) - T_1(0) = 2 sqrt(pi) E[1 - exp(-Y^2/4)] >= 0; LeJEPA loss with N = 1 never below collapse.
 D. (c) N >= 2: T_N(Y) >= T_N(0) - c_N Var(Y), many laws, many N; sharpness of c_N; c_N = N c_P - sqrt(2 pi).
 E. (d) affine LeJEPA with the expected batch-N regulariser, non-Gaussian discrete data, d = 1, 2:
        quadratic lower bound, no descent below threshold, explicit escape above threshold.
 F. Monte-Carlo: simulated batches reproduce T_N.
"""
import sys, math, itertools
import numpy as np
from scipy import integrate, optimize, linalg

rng = np.random.default_rng(29)
FAIL = []
def check(cond, msg):
    if not cond:
        FAIL.append(msg); print("FAIL:", msg)
SQ2PI, SQPI = math.sqrt(2*math.pi), math.sqrt(math.pi)
C_P = SQ2PI*(1 - 2**-1.5)
def cN(N): return SQPI*((N-1)*math.sqrt(2) - N/2)

def EP_sample(y):
    """N * integral |phi_N(t) - e^{-t^2/2}|^2 e^{-t^2/2} dt for a batch y (closed form)."""
    N = len(y); dy = y[:, None]-y[None, :]
    return N*(SQ2PI*np.exp(-dy**2/2).sum()/N**2 - 2*SQPI*np.exp(-y**2/4).sum()/N + SQ2PI/math.sqrt(3))
def EP_sample_quad(y):
    N = len(y)
    def f(t):
        re = np.cos(t*y).mean(); im = np.sin(t*y).mean(); ph = math.exp(-t*t/2)
        return ((re-ph)**2 + im**2)*ph
    return N*integrate.quad(f, -np.inf, np.inf, epsabs=1e-12, epsrel=1e-12, limit=300)[0]
def T(N, p, y):
    """closed form of E EP_N for a discrete law."""
    dy = y[:, None]-y[None, :]
    return SQ2PI*(1 + (N-1)*float(p @ np.exp(-dy**2/2) @ p)) - 2*N*SQPI*float(p @ np.exp(-y**2/4)) + N*SQ2PI/math.sqrt(3)
def T0(N): return N*SQ2PI*(1 - math.sqrt(2) + 1/math.sqrt(3))
def var(p, y):
    m = float(p @ y); return float(p @ (y-m)**2)

# A
for _ in range(40):
    y = rng.normal(size=int(rng.integers(1, 7)))*10**rng.uniform(-1, 0.7) + rng.normal()
    check(abs(EP_sample(y) - EP_sample_quad(y)) < 1e-7, "A: sample statistic closed form")
# B exact enumeration
for _ in range(25):
    K = int(rng.integers(1, 5)); N = int(rng.integers(1, 6))
    p = rng.dirichlet(np.ones(K)); y = rng.normal(size=K)*10**rng.uniform(-1, 0.7) + rng.normal()*(rng.uniform() < 0.5)
    tot = 0.0
    for idx in itertools.product(range(K), repeat=N):
        idx = np.array(idx); tot += np.prod(p[idx])*EP_sample(y[idx])
    check(abs(tot - T(N, p, y)) < 1e-10*(1+abs(tot)), f"B: E EP_N by enumeration {tot} vs closed form {T(N,p,y)}")
    # T_N = N S + sqrt(2pi)(1 - E e^{-V^2/2})
    dy = y[:, None]-y[None, :]
    S = SQ2PI*float(p @ np.exp(-dy**2/2) @ p) - 2*SQPI*float(p @ np.exp(-y**2/4)) + SQ2PI/math.sqrt(3)
    check(abs(T(N, p, y) - (N*S + SQ2PI*(1 - float(p @ np.exp(-dy**2/2) @ p)))) < 1e-10, "B: T_N = N S + bias term")
check(abs(T(7, np.array([1.0]), np.array([0.0])) - T0(7)) < 1e-12, "B: T_N(0) = N S(0)")

def random_law():
    kind = rng.integers(0, 6); k = int(rng.integers(1, 7)); p = rng.dirichlet(np.ones(k))
    y = rng.normal(size=k)*10**rng.uniform(-3, 1.3)
    if kind == 0: y = y - p @ y
    if kind == 1: y = y + rng.normal()*10**rng.uniform(-2, 1.5)
    if kind == 2 and k >= 2:
        p = np.r_[1-1e-3*rng.uniform(), np.zeros(k-1)]; p[1:] = (1-p[0])/(k-1); y[0] = 0; y[1:] *= 50
    if kind == 3: y = np.full(k, y[0])
    if kind == 4: y = y*1e-4
    return p, y
# C, D
worst = np.inf
for it in range(6000):
    p, y = random_law(); v = var(p, y)
    d1 = T(1, p, y) - T0(1)
    check(abs(d1 - 2*SQPI*float(p @ (1-np.exp(-y**2/4)))) < 1e-10, "C: N=1 formula")
    check(d1 >= -1e-13, "C: N=1 collapse minimises T_1")
    N = int(rng.choice([2, 2, 3, 4, 5, 8, 16, 64, 256, 1024, 10**5]))
    gap = T(N, p, y) - T0(N) + cN(N)*v
    worst = min(worst, gap/N)
    check(gap >= -1e-9*N*(1+v), f"D: tangent bound N={N}: gap {gap}")
print("D: worst gap/N (must be >= 0 up to rounding):", worst)
for N in [2, 3, 10, 256]:
    check(abs(cN(N) - (N*C_P - SQ2PI)) < 1e-9, "D: c_N = N c_P - sqrt(2 pi)")
    check(cN(N) > 0, "D: c_N > 0")
    for _ in range(5):
        k = 4; p = rng.dirichlet(np.ones(k)); y = rng.normal(size=k); y -= p @ y; eps = 1e-3
        r = (T0(N) - T(N, p, eps*y))/(eps**2*var(p, y))
        check(abs(r/cN(N) - 1) < 1e-4, f"D: sharpness of c_N, ratio {r/cN(N)}")
check(cN(1) < 0, "c_1 < 0 (no tangent bound for N=1; collapse is optimal instead)")
# the bound with c_N FAILS for N = 1 would-be constant sign: show T_1 has positive curvature at collapse
p = np.array([0.5, 0.5]); y = np.array([-1e-3, 1e-3])
check(T(1, p, y) > T0(1), "N=1: spreading out increases the expected statistic")

# E affine LeJEPA
def directions(d, n_dir=48):
    if d == 1: return np.array([[1.0], [-1.0]])
    th = 2*np.pi*(np.arange(n_dir)+0.37)/n_dir
    return np.c_[np.cos(th), np.sin(th)]
class Model:
    def __init__(self, n, d, K, N):
        self.n, self.d, self.K, self.N = n, d, K, N
        self.pi = rng.dirichlet(np.ones(K))
        base = rng.standard_t(df=3, size=(K, n)) + rng.normal(size=n)       # non-Gaussian, not centred
        rho = rng.uniform(0.0, 0.999, size=n)
        self.x = base; self.xp = base*rho + rng.normal(size=(K, n))*np.sqrt(1-rho**2)*rng.uniform(0.05, 1.0)
        self.mx = self.pi @ self.x; xc = self.x - self.mx
        self.Sigma = (xc*self.pi[:, None]).T @ xc
        dif = self.x - self.xp; self.D = (dif*self.pi[:, None]).T @ dif
        self.U = directions(d); self.c = cN(N)
    def loss(self, W, b, lam):
        dif = (self.x - self.xp) @ W.T
        lpred = float(self.pi @ np.sum(dif**2, axis=1))
        Y = (self.x @ W.T + b) @ self.U.T
        reg = np.mean([T(self.N, self.pi, Y[:, j]) for j in range(Y.shape[1])])
        return (1-lam)*lpred + lam*reg
    def M(self, lam): return (1-lam)*self.D - lam*self.c/self.d*self.Sigma
cnt = 0
for trial in range(12):
    d = 1 + trial % 2; n = int(rng.integers(2, 4)); K = n + 3; N = [1, 2, 3, 8, 64, 256][trial % 6]
    mdl = Model(n, d, K, N)
    if N == 1:
        for _ in range(40):
            lam = rng.uniform(0, 1); W = rng.normal(size=(d, n))*10**rng.uniform(-3, 1); b = rng.normal(size=d)*(rng.uniform() < 0.5)
            check(mdl.loss(W, b, lam) >= lam*T0(1) - 1e-12, "E: N=1, collapse is the global minimum for every lam")
        lam = 0.999
        f = lambda th: mdl.loss(th[:d*n].reshape(d, n), th[d*n:], lam)
        res = optimize.minimize(f, np.r_[rng.normal(size=d*n), rng.normal(size=d)], method="L-BFGS-B", options={"maxiter": 100})
        check(res.fun >= lam*T0(1) - 1e-9, "E: N=1 optimiser")
        continue
    mu = linalg.eigh(mdl.D, mdl.Sigma, eigvals_only=True)
    lstar = d*mu[0]/(mdl.c + d*mu[0])
    for lam in [lstar*0.999, lstar*1.001]:
        check((np.linalg.eigvalsh(mdl.M(lam))[0] >= 0) == (lam <= lstar), "E: threshold lam*_N")
    for _ in range(40):
        lam = rng.uniform(0, 1); W = rng.normal(size=(d, n))*10**rng.uniform(-3, 1); b = rng.normal(size=d)*(rng.uniform() < 0.5)
        lhs = mdl.loss(W, b, lam) - lam*T0(N); rhs = float(np.trace(W @ mdl.M(lam) @ W.T))
        check(lhs >= rhs - 1e-9*(1+abs(rhs)), f"E: quadratic lower bound N={N}: {lhs} < {rhs}")
    lam = lstar*rng.uniform(0.3, 1.0); L0 = lam*T0(N)
    f = lambda th: mdl.loss(th[:d*n].reshape(d, n), th[d*n:], lam)
    best = min(optimize.minimize(f, np.r_[rng.normal(size=d*n)*s, rng.normal(size=d)*0.2], method="L-BFGS-B", options={"maxiter": 120}).fun for s in (0.05, 1.0))
    check(best >= L0 - 1e-9*(1+abs(L0)), f"E: below threshold optimiser got {best} < {L0}")
    lam = lstar + (1-lstar)*rng.uniform(0.05, 0.9)
    ev, V = np.linalg.eigh(mdl.M(lam)); v = V[:, 0]; e = np.zeros(d); e[0] = 1.0
    sc = 1.0/math.sqrt(v @ mdl.Sigma @ v)
    for eps in [1e-2, 1e-3]:
        W = eps*sc*np.outer(e, v); b = -W @ mdl.mx
        dl = mdl.loss(W, b, lam) - lam*T0(N)
        check(dl < 0, "E: escape direction lowers the loss above threshold")
        check(abs(dl/((eps*sc)**2*ev[0]) - 1) < (5e-2 if eps == 1e-2 else 5e-3), f"E: second-order rate {dl/((eps*sc)**2*ev[0])}")
    cnt += 1
print("E: models with N >= 2 tested:", cnt)

# F Monte Carlo
p = np.array([0.2, 0.5, 0.3]); y = np.array([-1.3, 0.1, 0.9])
for N in [1, 2, 5]:
    idx = rng.choice(3, size=(200000, N), p=p); Y = y[idx]
    dy = Y[:, :, None]-Y[:, None, :]
    ep = N*(SQ2PI*np.exp(-dy**2/2).sum((1, 2))/N**2 - 2*SQPI*np.exp(-Y**2/4).sum(1)/N + SQ2PI/math.sqrt(3))
    se = ep.std()/math.sqrt(len(ep))
    check(abs(ep.mean() - T(N, p, y)) < 5*se + 1e-9, f"F: Monte Carlo N={N}: {ep.mean()} vs {T(N,p,y)} (se {se})")

if FAIL:
    print("CHECK FAIL (%d failures)" % len(FAIL)); sys.exit(1)
print("CHECK PASS"); sys.exit(0)
