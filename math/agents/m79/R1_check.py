#!/usr/bin/env python3
"""R1_check.py -- numerical test of the STATEMENT of R1 (agent m79).

Tests
  T0  tau = int t^2 e^{-t^2/2} (1 - e^{-t^2/2}) dt = sqrt(2 pi) - sqrt(pi)/2      (mpmath quadrature)
  T1  Part (A): S_w(nu) >= S_w(delta_0) - tau_w Var(nu) for random laws nu (discrete, uncentred,
      Gaussian, uniform), for the population window AND for the lab 17-point trapezoid rule on [-5,5];
      optimality of the constant tau_w (ratio -> -tau_w as the law shrinks to delta_0).
  T2  Part (B): J(f,g) >= J(0,0) + [alpha(1-rho_m^2) - beta tau/d] tr Cov f(x) on random finite-state
      stochastic worlds, random nonlinear encoders (lookup tables), optimal predictor, d = 1,2,3.
  T3  Part (C): at and above the threshold, direct numerical minimisation of J never gets below J(0,0).
  T4  Part (D): below the threshold the explicit encoder/predictor of the proof has J < J(0,0)
      (d >= 2: any world; d = 1: exchangeable world).
  T5  Gaussian AR(1) world, scalar linear encoder: closed-form J(s); argmin is s = 0 iff
      alpha (1-rho^2) >= beta tau.
Prints CHECK PASS and exits 0 iff every test passes.
"""
import sys
import numpy as np
import mpmath as mp
from scipy.optimize import minimize

rng = np.random.default_rng(79)
FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("FAIL:", msg)


SQ2PI = np.sqrt(2 * np.pi)
SQPI = np.sqrt(np.pi)
TAU = SQ2PI - SQPI / 2.0

# ---------------------------------------------------------------- T0
mp.mp.dps = 30
tau_mp = 2 * mp.quad(lambda t: t**2 * mp.e**(-t**2 / 2) * (1 - mp.e**(-t**2 / 2)), [0, 2, 6, mp.inf])
check(abs(tau_mp - (mp.sqrt(2 * mp.pi) - mp.sqrt(mp.pi) / 2)) < mp.mpf(10)**(-20), "T0 tau closed form")
S0_mp = 2 * mp.quad(lambda t: (1 - mp.e**(-t**2 / 2))**2 * mp.e**(-t**2 / 2), [0, 2, 6, mp.inf])
S0 = SQ2PI * (1 - np.sqrt(2) + 1 / np.sqrt(3))
check(abs(S0_mp - S0) < 1e-13, "T0 S(delta_0) closed form")


# ---------------------------------------------------------------- population SIGReg slice for discrete laws
def S_pop(y, p):
    """int |psi(t) - e^{-t^2/2}|^2 e^{-t^2/2} dt, psi = cf of sum_i p_i delta_{y_i} (exact Gaussian integrals).
    y, p may have leading batch dimensions (last axis = atoms)."""
    D = y[..., :, None] - y[..., None, :]
    a = SQ2PI * np.sum(p[..., :, None] * p[..., None, :] * np.exp(-D**2 / 2), axis=(-1, -2))
    b = 2 * SQPI * np.sum(p * np.exp(-y**2 / 4), axis=-1)
    return a - b + SQ2PI / np.sqrt(3)


# lab quadrature: 17-point trapezoid on [-5,5] of |phi - gamma|^2 * w, w = gamma
TK = np.linspace(-5, 5, 17)
HK = TK[1] - TK[0]
CK = np.ones(17)
CK[0] = CK[-1] = 0.5
GK = np.exp(-TK**2 / 2)
WK = HK * CK * GK
TAU_Q = float(np.sum(WK * TK**2 * (1 - GK)))


def S_quad(y, p):
    ph = np.sum(p[..., None, :] * np.exp(1j * TK[:, None] * y[..., None, :]), axis=-1)
    return np.sum(WK * np.abs(ph - GK)**2, axis=-1)


S0_Q = float(np.sum(WK * (1 - GK)**2))

# ---------------------------------------------------------------- T1
# sanity of S_pop against brute-force quadrature
for _ in range(5):
    n = 4
    y = rng.normal(size=n) * 2
    p = rng.dirichlet(np.ones(n))
    brute = mp.quad(lambda t: abs(sum(p[i] * mp.e**(1j * t * y[i]) for i in range(n)) - mp.e**(-t**2 / 2))**2
                    * mp.e**(-t**2 / 2), [-mp.inf, -4, 0, 4, mp.inf])
    check(abs(brute - S_pop(y, p)) < 1e-10, "T1 S_pop formula vs quadrature")

worst_pop, worst_q = np.inf, np.inf
for _ in range(60000):
    n = int(rng.integers(1, 7))
    scale = 10**rng.uniform(-3, 1.3)
    shift = rng.normal() * 10**rng.uniform(-3, 1) * (rng.random() < 0.7)   # uncentred laws allowed
    y = rng.normal(size=n) * scale + shift
    p = rng.dirichlet(np.ones(n) * 10**rng.uniform(-1, 1))
    m = np.sum(p * y)
    V = np.sum(p * (y - m)**2)
    worst_pop = min(worst_pop, S_pop(y, p) - S0 + TAU * V)
    worst_q = min(worst_q, S_quad(y, p) - S0_Q + TAU_Q * V)
check(worst_pop > -1e-11, "T1 (A) population window, worst gap %.3e" % worst_pop)
check(worst_q > -1e-11, "T1 (A) lab trapezoid window, worst gap %.3e" % worst_q)

# continuous laws: Gaussian N(mu, s) closed form and uniform by quadrature
for _ in range(2000):
    s = 10**rng.uniform(-4, 2)
    mu = rng.normal() * (rng.random() < 0.5)
    # |psi|^2 = e^{-s t^2}, Re psi = cos(mu t) e^{-s t^2/2}
    Sg = SQ2PI / np.sqrt(2 * s + 1) - 2 * SQ2PI / np.sqrt(s + 2) * np.exp(-mu**2 / (2 * (s + 2))) + SQ2PI / np.sqrt(3)
    check(Sg - S0 + TAU * s > -1e-12, "T1 (A) Gaussian law s=%g mu=%g" % (s, mu))
tt = np.linspace(-12, 12, 48001)
gg = np.exp(-tt**2 / 2)
for _ in range(200):
    a = 10**rng.uniform(-2, 1)
    c = rng.normal() * (rng.random() < 0.5)
    psi = np.exp(1j * tt * c) * np.sinc(a * tt / np.pi)          # uniform on [c-a, c+a]
    Su = float(np.sum((np.abs(psi - gg)**2 * gg)[1:] + (np.abs(psi - gg)**2 * gg)[:-1]) * (tt[1] - tt[0]) / 2)
    check(Su - S0 + TAU * a * a / 3 > -1e-8, "T1 (A) uniform law a=%g c=%g" % (a, c))

# optimality of the constant: (S(nu_eps) - S0)/Var -> -tau
for e in [1e-2, 1e-3]:
    y = np.array([-e, e]); p = np.array([.5, .5])
    r_pop = (S_pop(y, p) - S0) / e**2
    r_q = (S_quad(y, p) - S0_Q) / e**2
    check(abs(r_pop + TAU) < 5 * e**2 * 10 + 1e-6, "T1 sharp constant population (eps=%g): %.8f" % (e, r_pop))
    check(abs(r_q + TAU_Q) < 5 * e**2 * 100 + 1e-6, "T1 sharp constant trapezoid (eps=%g): %.8f" % (e, r_q))


# ---------------------------------------------------------------- finite-state stochastic worlds
def sphere_nodes(d):
    """nodes/weights for the uniform probability measure on S^{d-1}, d = 1,2,3 (spectrally accurate)."""
    if d == 1:
        return np.array([[1.0], [-1.0]]), np.array([.5, .5])
    if d == 2:
        K = 96
        th = 2 * np.pi * np.arange(K) / K
        return np.stack([np.cos(th), np.sin(th)], 1), np.ones(K) / K
    if d == 3:
        c, wc = np.polynomial.legendre.leggauss(28)
        K = 56
        th = 2 * np.pi * np.arange(K) / K
        C, TH = np.meshgrid(c, th, indexing="ij")
        r = np.sqrt(1 - C**2)
        U = np.stack([r * np.cos(TH), r * np.sin(TH), C], -1).reshape(-1, 3)
        W = (wc[:, None] / 2 * np.ones(K)[None, :] / K).reshape(-1)
        return U, W
    raise ValueError


SPH = {d: sphere_nodes(d) for d in (1, 2, 3)}


def world(m, exchangeable=False):
    """joint pmf Pi of (x,x') on {0..m-1}^2 with equal marginals pi; returns Pi, pi, P, rho_m, a, b
    where (a,b) are unit-variance mean-zero functions with E a(x) b(x') = rho_m."""
    if exchangeable:
        A = rng.random((m, m))**rng.uniform(1, 4)
        Pi = A + A.T
        Pi /= Pi.sum()
        pi = Pi.sum(1)
        P = Pi / pi[:, None]
    else:
        P = rng.random((m, m))**rng.uniform(1, 6) + 1e-3
        P /= P.sum(1, keepdims=True)
        w, v = np.linalg.eig(P.T)
        pi = np.real(v[:, np.argmin(np.abs(w - 1))])
        pi = pi / pi.sum()
        Pi = pi[:, None] * P
    Q = Pi / np.sqrt(pi[:, None] * pi[None, :])
    U, sv, Vt = np.linalg.svd(Q)
    assert abs(sv[0] - 1) < 1e-9
    rho = sv[1]
    a = U[:, 1] / np.sqrt(pi)
    b = Vt[1, :] / np.sqrt(pi)
    return Pi, pi, P, rho, a, b


def sigreg(F, pi, d):
    U, W = SPH[d]
    Y = U @ F.T                                   # (#dirs, m): projections of the m atoms
    return float(np.sum(W * S_pop(Y, np.broadcast_to(pi, Y.shape))))


def pred_opt(F, pi, P):
    """min over ALL predictors g of E|g(f(x)) - f(x')|^2 (conditional mean given the value f(x))."""
    m = len(pi)
    # group states with identical embedding (generic F: all distinct)
    L = 0.0
    keys = [tuple(np.round(F[i], 12)) for i in range(m)]
    for k in set(keys):
        idx = [i for i in range(m) if keys[i] == k]
        wj = (pi[idx, None] * P[idx, :]).sum(0)        # joint weight of (group, x'=j)
        mean = (wj[:, None] * F).sum(0) / wj.sum()
        L += float(np.sum(wj * np.sum((F - mean)**2, 1)))
    return L


def trcov(F, pi):
    mu = pi @ F
    return float(np.sum(pi[:, None] * (F - mu)**2))


# ---------------------------------------------------------------- T2
worstB = np.inf
for trial in range(700):
    d = int(rng.integers(1, 4))
    m = int(rng.integers(2, 7))
    Pi, pi, P, rho, a, b = world(m, exchangeable=(rng.random() < 0.3))
    alpha = 10**rng.uniform(-1, 1)
    beta = 10**rng.uniform(-1, 1.5)
    F = rng.normal(size=(m, d)) * 10**rng.uniform(-2.5, 0.8)
    if rng.random() < 0.3:
        F += rng.normal(size=d) * 10**rng.uniform(-2, 0)       # uncentred encoders allowed
    if rng.random() < 0.15 and m > 2:
        F[1] = F[0]                                            # non-injective encoder
    J = alpha * pred_opt(F, pi, P) + beta * sigreg(F, pi, d)
    J0 = beta * S0
    gap = J - J0 - (alpha * (1 - rho**2) - beta * TAU / d) * trcov(F, pi)
    worstB = min(worstB, gap)
check(worstB > -1e-10, "T2 (B) worst gap %.3e" % worstB)

# ---------------------------------------------------------------- T3
for trial in range(8):
    d = [1, 2, 2, 3][trial % 4]
    m = 4
    Pi, pi, P, rho, a, b = world(m)
    alpha = 1.0
    beta = alpha * d * (1 - rho**2) / TAU * (1.0 if trial < 4 else 0.9)   # at / above threshold
    obj = lambda v: alpha * pred_opt(v.reshape(m, d), pi, P) + beta * sigreg(v.reshape(m, d), pi, d)
    best = np.inf
    for start in range(3):
        v0 = rng.normal(size=m * d) * [0.05, 0.5, 1.5][start]
        res = minimize(obj, v0, method="L-BFGS-B", options={"maxiter": 200})
        best = min(best, res.fun)
    check(best >= beta * S0 - 1e-9, "T3 (C) optimiser went below collapse: %.3e" % (best - beta * S0))

# ---------------------------------------------------------------- T4
for trial in range(40):
    d = int(rng.integers(2, 4))
    m = int(rng.integers(3, 7))
    Pi, pi, P, rho, a, b = world(m)
    if rho > 0.999:
        continue
    alpha = 10**rng.uniform(-1, 1)
    beta = alpha * d * (1 - rho**2) / TAU * 1.05                 # just below the collapse threshold
    ok = False
    for eps in [0.3, 0.1, 0.03, 0.01, 0.003]:
        F = np.zeros((m, d))
        F[:, 0] = eps * b
        F[:, 1] = eps**2 * a
        G = np.zeros((m, d))
        G[:, 0] = rho * F[:, 1] / eps                           # g(z) = (rho z_2/eps, 0, ..., 0)
        Lp = float(np.sum(Pi * np.sum((G[:, None, :] - F[None, :, :])**2, -1)))
        check(abs(Lp - (eps**2 * (1 - rho**2) + eps**4)) < 1e-12, "T4 L_pred formula")
        J = alpha * Lp + beta * sigreg(F, pi, d)
        if J < beta * S0 - 1e-15:
            ok = True
            break
    check(ok, "T4 (D) d>=2 explicit witness failed, rho=%.4f" % rho)

for trial in range(30):                                          # d = 1, exchangeable worlds
    m = int(rng.integers(3, 7))
    Pi, pi, P, rho, a, b = world(m, exchangeable=True)
    Q = Pi / np.sqrt(pi[:, None] * pi[None, :])
    ev, evec = np.linalg.eigh((Q + Q.T) / 2)
    order = np.argsort(-np.abs(ev))
    lam = ev[order[1]]
    check(abs(abs(lam) - rho) < 1e-9, "T4 exchangeable: rho_s = rho_m")
    aa = evec[:, order[1]] / np.sqrt(pi)
    alpha = 1.0
    beta = alpha * (1 - rho**2) / TAU * 1.05
    ok = False
    for eps in [0.3, 0.1, 0.03, 0.01, 0.003]:
        F = (eps * aa)[:, None]
        Lp = float(np.sum(Pi * (lam * F[:, None, 0] - F[None, :, 0])**2))
        J = alpha * Lp + beta * sigreg(F, pi, 1)
        if J < beta * S0 - 1e-15:
            ok = True
            break
    check(ok, "T4 (D) d=1 exchangeable witness failed")

# ---------------------------------------------------------------- T5
sgrid = np.concatenate([[0.0], np.logspace(-8, 1, 4000)])
phi = lambda s: SQ2PI * (1 / np.sqrt(1 + 2 * s) - 2 / np.sqrt(2 + s) + 1 / np.sqrt(3))
for trial in range(400):
    rho = rng.uniform(0, 0.999)
    alpha = 10**rng.uniform(-1, 1)
    ratio = np.exp(rng.uniform(-0.5, 0.5)) if trial % 4 else 1.0
    beta = alpha * (1 - rho**2) / TAU * ratio
    Jg = alpha * sgrid * (1 - rho**2) + beta * phi(sgrid)
    if ratio <= 1.0:
        # at the exact threshold J(s)-J(0) ~ s^2, below float resolution for tiny s: tolerance + strict for s >= 1e-5
        big = sgrid >= 1e-5
        check(np.all(Jg[1:] >= Jg[0] - 1e-13) and np.all(Jg[big] > Jg[0]),
              "T5 collapse should be optimal (ratio %.3f)" % ratio)
    elif ratio > 1.001:
        check(np.min(Jg) < Jg[0], "T5 collapse should not be optimal (ratio %.3f)" % ratio)

if FAILS:
    print("CHECK FAIL (%d failures)" % len(FAILS))
    sys.exit(1)
print("tau = %.12f, tau_trapezoid17 = %.12f, worst gaps: A_pop %.2e, A_quad %.2e, B %.2e"
      % (TAU, TAU_Q, worst_pop, worst_q, worstB))
print("CHECK PASS")
sys.exit(0)
