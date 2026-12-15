#!/usr/bin/env python3
"""R1_check.py -- numerical test of the STATEMENT of R1 (collapse dichotomy for LeJEPA/SIGReg).

Tests
 A. constants c for the three (nu, phi) instances, closed form vs quadrature.
 B. tangent bound  S(Y) >= S(0) - c Var(Y)  and the exact identity behind it, for
    many 1-D laws (discrete, non-centred, heavy tailed, Gaussian), in the population
    instance (P) [closed form cross-checked against direct numerical integration of the
    definition] and the lab-quadrature instance (Q) and a truncated instance (T).
 C. sharpness of c: (S(0)-S(eps*Y))/(eps^2 Var Y) -> c for centred Y.
 D. affine LeJEPA with NON-Gaussian paired data (finite atoms, exact expectations),
    d = 1 and d = 2 (exact average over directions by periodic quadrature):
      D1  L(W,b) - L(0,0) >= tr(W M W^T)             for random (W,b), random lam
      D2  lam <= lam*  :  numerical minimisation never gets below L(0,0)
      D3  lam >  lam*  :  L(eps e v^T, centred) < L(0,0), and (L-L0)/eps^2 -> v^T M v
      D4  the threshold lam* = d mu_1/(c + d mu_1) is where min-eig(M) changes sign
 E. Gaussian data, d = 3, Monte-Carlo directions (same directions on both sides).
"""
import sys, math
import numpy as np
from scipy import integrate, optimize, linalg

rng = np.random.default_rng(20261215)
FAIL = []
def check(cond, msg):
    if not cond:
        FAIL.append(msg); print("FAIL:", msg)

SQ2PI, SQPI = math.sqrt(2*math.pi), math.sqrt(math.pi)

# ---------------------------------------------------------------- instances (nu, phi)
C_P = SQ2PI*(1 - 2**-1.5)                       # population Gaussian window
def lab_nodes(n_t=17, T=5.0):
    t = np.linspace(-T, T, n_t); h = t[1]-t[0]
    trap = np.full(n_t, h); trap[0] = trap[-1] = h/2
    return t, trap*np.exp(-t**2/2), np.exp(-t**2/2)   # nodes, nu-weights, phi
TQ, WQ, PHIQ = lab_nodes()
C_Q = float(np.sum(WQ*TQ**2*(1-PHIQ)))
def c_trunc(T):
    return integrate.quad(lambda t: t*t*(1-math.exp(-t*t/2))*math.exp(-t*t/2), -T, T, epsabs=1e-13, epsrel=1e-13)[0]

# A. constants
cP_num = integrate.quad(lambda t: t*t*(1-math.exp(-t*t/2))*math.exp(-t*t/2), -np.inf, np.inf, epsabs=1e-13, epsrel=1e-13)[0]
check(abs(cP_num - C_P) < 1e-10, "c_P closed form vs quadrature")
check(abs(C_P - 1.6204013492) < 1e-9, "c_P numeric value")
S0_P = SQ2PI*(1 - math.sqrt(2) + 1/math.sqrt(3))
S0_num = integrate.quad(lambda t: (1-math.exp(-t*t/2))**2*math.exp(-t*t/2), -np.inf, np.inf, epsabs=1e-13, epsrel=1e-13)[0]
check(abs(S0_P - S0_num) < 1e-10, "S(0) at collapse, closed form")

# ---------------------------------------------------------------- 1-D statistic for discrete laws
def S_P_closed(p, y):
    """population S for atoms y (prob p): sqrt(2pi) E e^{-(Y-Y')^2/2} - 2 sqrt(pi) E e^{-Y^2/4} + sqrt(2pi/3)."""
    dy = y[:, None]-y[None, :]
    return SQ2PI*float(p @ np.exp(-dy**2/2) @ p) - 2*SQPI*float(p @ np.exp(-y**2/4)) + SQ2PI/math.sqrt(3)
def S_def_quad(p, y, T=np.inf):
    """the definition: integral |psi(t)-phi(t)|^2 w(t) dt, by adaptive quadrature."""
    def f(t):
        re = float(p @ np.cos(t*y)); im = float(p @ np.sin(t*y)); ph = math.exp(-t*t/2)
        return ((re-ph)**2 + im**2)*ph
    return integrate.quad(f, -T, T, epsabs=1e-12, epsrel=1e-12, limit=400)[0]
def S_nodes(p, y, t, w, phi):
    re = np.cos(np.outer(t, y)) @ p; im = np.sin(np.outer(t, y)) @ p
    return float(np.sum(w*((re-phi)**2 + im**2)))
def var(p, y):
    m = float(p @ y); return float(p @ (y-m)**2)

def random_law():
    kind = rng.integers(0, 6)
    k = int(rng.integers(1, 7))
    p = rng.dirichlet(np.ones(k))
    scale = 10**rng.uniform(-3, 1.3)
    y = rng.normal(size=k)*scale
    if kind == 0: y = y - p @ y                    # centred
    if kind == 1: y = y + rng.normal()*10**rng.uniform(-2, 1.5)   # shifted
    if kind == 2 and k >= 2:                       # heavy tail: one rare far atom
        p = np.r_[1-1e-3*rng.uniform(), np.zeros(k-1)]; p[1:] = (1-p[0])/(k-1); y[0] = 0; y[1:] *= 50
    if kind == 3: y = np.full(k, y[0])             # constant (collapsed at a point)
    if kind == 4: y = y*1e-4                       # nearly collapsed
    return p, y

S0_Q = S_nodes(np.array([1.0]), np.array([0.0]), TQ, WQ, PHIQ)
TT = 3.0; cT = c_trunc(TT)
S0_T = integrate.quad(lambda t: (1-math.exp(-t*t/2))**2*math.exp(-t*t/2), -TT, TT, epsabs=1e-13)[0]
worst = {"P": np.inf, "Q": np.inf, "T": np.inf}
for it in range(4000):
    p, y = random_law(); v = var(p, y)
    gP = S_P_closed(p, y) - S0_P + C_P*v
    gQ = S_nodes(p, y, TQ, WQ, PHIQ) - S0_Q + C_Q*v
    worst["P"] = min(worst["P"], gP); worst["Q"] = min(worst["Q"], gQ)
    check(gP >= -1e-10*(1+C_P*v), f"tangent bound (P) violated: gap {gP}, law {p},{y}")
    check(gQ >= -1e-10*(1+C_Q*v), f"tangent bound (Q) violated: gap {gQ}, law {p},{y}")
    if it < 150:
        # closed form vs definition, and truncated instance
        if np.max(np.abs(y)) < 30:
            Sd = S_def_quad(p, y)
            check(abs(Sd - S_P_closed(p, y)) < 1e-7, f"closed form of S vs definition: {Sd} vs {S_P_closed(p,y)}")
            gT = S_def_quad(p, y, TT) - S0_T + cT*v
            worst["T"] = min(worst["T"], gT)
            check(gT >= -1e-8, f"tangent bound (T) violated: {gT}")
    if it < 300:
        # exact identity: S(Y)-S(0)+c var = sum w (1-phi) E[cos(tV)-1+t^2V^2/2] + sum w phi |1-psi|^2   (instance Q)
        dy = (y[:, None]-y[None, :]).ravel(); pp = np.outer(p, p).ravel()
        term1 = sum(WQ[k]*(1-PHIQ[k])*float(pp @ (np.cos(TQ[k]*dy) - 1 + TQ[k]**2*dy**2/2)) for k in range(len(TQ)))
        re = np.cos(np.outer(TQ, y)) @ p; im = np.sin(np.outer(TQ, y)) @ p
        term2 = float(np.sum(WQ*PHIQ*((1-re)**2 + im**2)))
        check(abs(gQ - (term1+term2)) < 1e-8*(1+abs(gQ)), "exact identity (Q)")
# Gaussian laws N(m, s2) in (P): S = sqrt(2pi)[(2 s2+1)^-1/2 - 2 (s2+2)^-1/2 exp(-m^2/(2(s2+2))) + 3^-1/2]
for it in range(2000):
    s2 = 10**rng.uniform(-6, 3); m = rng.normal()*10**rng.uniform(-3, 1)
    S = SQ2PI*((2*s2+1)**-0.5 - 2*(s2+2)**-0.5*math.exp(-m*m/(2*(s2+2))) + 3**-0.5)
    check(S - S0_P + C_P*s2 >= -1e-12*(1+s2), "tangent bound, Gaussian law")
print("B: worst gaps (must be >= 0):", worst)

# C. sharpness
for it in range(20):
    k = int(rng.integers(2, 6)); p = rng.dirichlet(np.ones(k)); y = rng.normal(size=k); y -= p @ y
    eps = 1e-3
    r = (S0_P - S_P_closed(p, eps*y))/(eps**2*var(p, y))
    check(abs(r - C_P) < 1e-4, f"sharpness of c_P: ratio {r}")
    r = (S0_Q - S_nodes(p, eps*y, TQ, WQ, PHIQ))/(eps**2*var(p, y))
    check(abs(r - C_Q) < 1e-4, f"sharpness of c_Q: ratio {r}")

# ---------------------------------------------------------------- D. affine LeJEPA, discrete non-Gaussian data
def directions(d, n_dir=64):
    if d == 1: return np.array([[1.0], [-1.0]])
    if d == 2:
        th = 2*np.pi*(np.arange(n_dir)+0.37)/n_dir   # periodic rule: spectrally accurate average over the circle
        return np.c_[np.cos(th), np.sin(th)]
    raise ValueError

class Model:
    def __init__(self, n, d, K, inst):
        self.n, self.d, self.K, self.inst = n, d, K, inst
        self.pi = rng.dirichlet(np.ones(K))
        base = rng.standard_t(df=3, size=(K, n)) @ np.diag(10**rng.uniform(-0.5, 0.5, size=n)) + rng.normal(size=n)  # non-Gaussian, NOT centred
        rho = rng.uniform(0.0, 0.999, size=n)       # per-coordinate view agreement
        self.x = base
        self.xp = base*rho + rng.normal(size=(K, n))*np.sqrt(1-rho**2)*base.std(0)*rng.uniform(0.05, 1.0)
        self.mx = self.pi @ self.x
        xc = self.x - self.mx
        self.Sigma = (xc*self.pi[:, None]).T @ xc
        dif = self.x - self.xp
        self.D = (dif*self.pi[:, None]).T @ dif
        self.U = directions(d)
        self.c = C_P if inst == "P" else C_Q
        self.S0 = S0_P if inst == "P" else S0_Q
    def sigreg(self, W, b):
        Z = self.x @ W.T + b                         # K x d
        Y = Z @ self.U.T                             # K x n_dir
        tot = 0.0
        for j in range(Y.shape[1]):
            y = Y[:, j]
            tot += S_P_closed(self.pi, y) if self.inst == "P" else S_nodes(self.pi, y, TQ, WQ, PHIQ)
        return tot/Y.shape[1]
    def loss(self, W, b, lam):
        dif = (self.x - self.xp) @ W.T
        lpred = float(self.pi @ np.sum(dif**2, axis=1))
        return (1-lam)*lpred + lam*self.sigreg(W, b)
    def M(self, lam):
        return (1-lam)*self.D - lam*self.c/self.d*self.Sigma
    def lam_star(self):
        mu = linalg.eigh(self.D, self.Sigma, eigvals_only=True)
        return self.d*mu[0]/(self.c + self.d*mu[0]), mu

nD1 = nD2 = nD3 = 0
for trial in range(14):
    d = 1 + trial % 2; n = int(rng.integers(2, 4)); K = int(rng.integers(n+2, n+6))
    inst = "P" if trial % 4 < 2 else "Q"
    mdl = Model(n, d, K, inst)
    lstar, mu = mdl.lam_star()
    # D4 threshold formula
    for lam in [lstar*0.999, min(lstar*1.001, 1.0)]:
        emin = np.linalg.eigvalsh(mdl.M(lam))[0]
        check((emin >= -1e-12) == (lam <= lstar), f"threshold lam*: lam={lam}, lam*={lstar}, min eig M={emin}")
    # number of negative eigenvalues of M = number of generalised eigenvalues below threshold
    lam = rng.uniform(0.02, 0.98)
    neg = int(np.sum(np.linalg.eigvalsh(mdl.M(lam)) < 0)); cnt = int(np.sum(mu < lam*mdl.c/((1-lam)*d)))
    check(neg == cnt, f"escape-direction count: inertia {neg} vs threshold count {cnt}")
    # D1 global quadratic lower bound, random (W,b), random lam
    for _ in range(60):
        lam = rng.uniform(0, 1)
        W = rng.normal(size=(d, n))*10**rng.uniform(-3, 1); b = rng.normal(size=d)*10**rng.uniform(-3, 1)*(rng.uniform() < 0.7)
        lhs = mdl.loss(W, b, lam) - lam*mdl.S0
        rhs = float(np.trace(W @ mdl.M(lam) @ W.T))
        check(lhs >= rhs - 1e-9*(1+abs(rhs)), f"D1 quadratic lower bound: {lhs} < {rhs}")
        nD1 += 1
    # D2 below threshold: optimiser cannot beat collapse
    lam = lstar*rng.uniform(0.3, 1.0)
    L0 = mdl.loss(np.zeros((d, n)), np.zeros(d), lam)
    check(abs(L0 - lam*mdl.S0) < 1e-12, "L(0,0) = lam S(0)")
    best = np.inf
    for s in range(3):
        th0 = np.r_[rng.normal(size=d*n)*10**rng.uniform(-2, 0.5), rng.normal(size=d)*0.3]
        f = lambda th: mdl.loss(th[:d*n].reshape(d, n), th[d*n:], lam)
        res = optimize.minimize(f, th0, method="L-BFGS-B", options={"maxiter": 150})
        best = min(best, res.fun)
    check(best >= L0 - 1e-9, f"D2: optimiser found loss {best} below collapse {L0} although lam={lam} <= lam*={lstar}")
    nD2 += 1
    # D3 above threshold: explicit descent direction from collapse, second-order rate
    if lstar < 0.999:
        lam = lstar + (1-lstar)*rng.uniform(0.05, 0.9)
        Mm = mdl.M(lam); ev, V = np.linalg.eigh(Mm); v = V[:, 0]
        check(ev[0] < 0, "D3 precondition: M has a negative eigenvalue above threshold")
        e = rng.normal(size=d); e /= np.linalg.norm(e)
        L0 = lam*mdl.S0
        scale = 1.0/np.sqrt(v @ mdl.Sigma @ v + 1e-300)
        for eps in [1e-2, 1e-3]:
            W = eps*scale*np.outer(e, v); b = -W @ mdl.mx
            dl = mdl.loss(W, b, lam) - L0
            check(dl < 0, f"D3: no descent along escape direction, dL={dl}")
            pred = (eps*scale)**2*ev[0]
            check(abs(dl/pred - 1) < 5e-2 if eps == 1e-2 else abs(dl/pred - 1) < 5e-3, f"D3: second-order rate {dl/pred}")
        nD3 += 1
print(f"D: {nD1} random (W,b) bounds, {nD2} minimisations below threshold, {nD3} escapes above threshold")

# ---------------------------------------------------------------- E. Gaussian data, d = 3
def s_gauss(v): return SQ2PI*((2*v+1)**-0.5 - 2*(v+2)**-0.5 + 3**-0.5)
for trial in range(200):
    d, n = 3, 4
    A = rng.normal(size=(n, n)); Sig = A @ A.T + 0.1*np.eye(n)
    R = np.diag(rng.uniform(0, 1, size=n)); Ls = np.linalg.cholesky(Sig)
    Dm = 2*Sig - Ls @ R @ Ls.T - (Ls @ R @ Ls.T).T        # D for x' = corr-R copy of x
    lam = rng.uniform(0, 1); W = rng.normal(size=(d, n))*10**rng.uniform(-2, 1)
    U = rng.normal(size=(4000, d)); U /= np.linalg.norm(U, axis=1, keepdims=True)
    C = W @ Sig @ W.T; vs = np.einsum('ij,jk,ik->i', U, C, U)
    # same Monte-Carlo directions on both sides: the bound holds direction by direction
    lhs = (1-lam)*np.trace(W @ Dm @ W.T) + lam*np.mean(s_gauss(vs)) - lam*S0_P
    rhs = (1-lam)*np.trace(W @ Dm @ W.T) - lam*C_P*np.mean(vs)
    check(lhs >= rhs - 1e-9*(1+abs(rhs)), "E: Gaussian d=3 bound")

print("constants: c_P = %.10f, c_Q(lab 17-node trapezoid on [-5,5]) = %.10f, c_T(T=3) = %.10f, S_P(0) = %.10f" % (C_P, C_Q, cT, S0_P))
if FAIL:
    print("CHECK FAIL (%d failures)" % len(FAIL)); sys.exit(1)
print("CHECK PASS"); sys.exit(0)
