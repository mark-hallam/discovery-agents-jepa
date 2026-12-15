#!/usr/bin/env python3
"""Referee refF attack on m79/R1, written from SETTING + STATEMENT only.

Exact formulas used (population window w = exp(-t^2/2) dt):
  S(nu) for a discrete law (atoms y_j, probs p_j):
     sqrt(2pi) sum_jk p_j p_k exp(-(y_j-y_k)^2/2) - 2 sqrt(pi) sum_j p_j exp(-y_j^2/4) + sqrt(2pi/3)
  E_u exp(-c <u,v>^2) = 1F1(1/2; d/2; -c |v|^2)   (u uniform on S^{d-1})
so SIG_w(f) is exact in every dimension for finite X.
Finite X: joint P = diag(mu) K with mu stationary for K  => equal marginals.
rho_m = 2nd singular value of D^-1/2 P D^-1/2.
"""
import sys, math
import numpy as np
from scipy.special import hyp1f1
from scipy.optimize import minimize
import mpmath as mp

rng = np.random.default_rng(20261215)
SQ2PI, SQPI = math.sqrt(2 * math.pi), math.sqrt(math.pi)
TAU = SQ2PI - SQPI / 2
S0 = SQ2PI * (1 - math.sqrt(2) + 1 / math.sqrt(3))
tests = 0
fails = []


def rec(ok, msg):
    global tests
    tests += 1
    if not ok:
        fails.append(msg)
        print("COUNTEREXAMPLE?", msg)


# ---------------------------------------------------------------- constants
mp.mp.dps = 40
g = lambda t: mp.e ** (-t * t / 2)
tau_q = mp.quad(lambda t: t * t * (1 - g(t)) * g(t), [-mp.inf, 0, mp.inf])
s0_q = mp.quad(lambda t: (1 - g(t)) ** 2 * g(t), [-mp.inf, 0, mp.inf])
rec(abs(tau_q - (mp.sqrt(2 * mp.pi) - mp.sqrt(mp.pi) / 2)) < 1e-25, "tau closed form")
rec(abs(tau_q - mp.mpf("1.620401349")) < 1e-9, "tau digits")
rec(abs(s0_q - mp.sqrt(2 * mp.pi) * (1 - mp.sqrt(2) + 1 / mp.sqrt(3))) < 1e-25, "S0 closed form")
rec(abs(s0_q - mp.mpf("0.408923")) < 1e-6, "S0 digits")
# 17-node trapezoid on [-5,5]
tn = np.linspace(-5, 5, 17)
wn = np.full(17, 10 / 16) * np.exp(-tn ** 2 / 2)
wn[0] *= .5
wn[-1] *= .5
tau17 = float(np.sum(wn * tn ** 2 * (1 - np.exp(-tn ** 2 / 2))))
print("tau (quad)", tau_q, " S0", s0_q, " tau_17node", repr(tau17))
rec(abs(tau17 - 1.620337630) < 1e-8, "tau_w 17-node digits: got %r" % tau17)


# ---------------------------------------------------------------- (A)
def S_pop(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    D = y[:, None] - y[None, :]
    return SQ2PI * p @ np.exp(-D ** 2 / 2) @ p - 2 * SQPI * p @ np.exp(-y ** 2 / 4) + SQ2PI / math.sqrt(3)


def S_disc_window(y, p, t, w):
    psi = (p[None, :] * np.exp(1j * t[:, None] * y[None, :])).sum(1)
    return float(np.sum(w * np.abs(psi - np.exp(-t ** 2 / 2)) ** 2))


def var(y, p):
    m = p @ y
    return p @ (y - m) ** 2


rec(abs(S_pop([0.0], [1.0]) - S0) < 1e-13, "S_pop(delta0)")
worstA = 1e9
for trial in range(20000):
    k = rng.integers(1, 7)
    scale = 10 ** rng.uniform(-4, 1.5)
    shift = rng.choice([0, 0, 1e-3, .3, 1, 3, 30]) * rng.standard_normal()
    kind = rng.integers(0, 4)
    if kind == 0:
        y = scale * rng.standard_normal(k) + shift
    elif kind == 1:
        y = scale * rng.standard_cauchy(k) + shift
    elif kind == 2:
        y = scale * rng.integers(-3, 4, k).astype(float) + shift  # lattice
    else:
        y = np.concatenate([np.zeros(1), scale * rng.standard_normal(k)]) + shift
    p = rng.dirichlet(np.full(len(y), rng.choice([.05, .3, 1, 5])))
    slack = S_pop(y, p) - S0 + TAU * var(y, p)
    worstA = min(worstA, slack)
    rec(slack >= -1e-12, "(A) pop: y=%r p=%r slack=%g" % (y, p, slack))
print("(A) population window, 20000 random discrete laws: min slack", worstA)

# Gaussian laws N(m,s^2): S = int (e^{-s2 t2} - 2 cos(tm) e^{-(s2+1)t2/2} + e^{-t2}) e^{-t2/2}
for m in [0, .1, 1, 5]:
    for s in [1e-4, 1e-2, .1, .5, 1, 2, 10, 1e3]:
        S = math.sqrt(2 * math.pi / (2 * s * s + 1)) - 2 * math.sqrt(2 * math.pi / (s * s + 2)) * math.exp(
            -m * m / (2 * (s * s + 2))) + SQ2PI / math.sqrt(3)
        rec(S - S0 + TAU * s * s >= -1e-13, "(A) gaussian m=%g s=%g" % (m, s))

# adversarial: minimise slack over 2/3/4-point laws
def slackA(par, k):
    y = par[:k]; q = np.exp(par[k:] - par[k:].max()); q /= q.sum()
    return S_pop(y, q) - S0 + TAU * var(y, q)
advA = 1e9
for k in (2, 3, 4):
    for r in range(60):
        x0 = np.concatenate([rng.standard_normal(k) * 10 ** rng.uniform(-2, 1), rng.standard_normal(k) * 2])
        res = minimize(slackA, x0, args=(k,), method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-15, "maxiter": 4000})
        advA = min(advA, res.fun)
        rec(res.fun >= -1e-11, "(A) adversarial k=%d par=%r slack=%g" % (k, res.x, res.fun))
print("(A) adversarial minimisation (180 runs): min slack", advA)

# other windows: truncated (fine grid), 17-node, random atomic windows (incl. mass at 0 and far out)
worstAw = 1e9
for trial in range(3000):
    kind = trial % 3
    if kind == 0:
        t, w = tn, wn
    elif kind == 1:
        T = rng.choice([.5, 3, 5]); t = np.linspace(-T, T, 2001); w = np.full(2001, 2 * T / 2000) * np.exp(-t ** 2 / 2)
    else:
        m_ = rng.integers(1, 6); t = np.concatenate([[0.0], rng.standard_normal(m_) * 10 ** rng.uniform(-2, 2)])
        w = rng.exponential(1, m_ + 1)
    tauw = float(np.sum(w * t ** 2 * (1 - np.exp(-t ** 2 / 2))))
    s0w = float(np.sum(w * (1 - np.exp(-t ** 2 / 2)) ** 2))
    k = rng.integers(1, 6)
    y = 10 ** rng.uniform(-4, 1.5) * rng.standard_normal(k) + rng.choice([0, 1, 10]) * rng.standard_normal()
    p = rng.dirichlet(np.ones(k))
    slack = S_disc_window(y, p, t, w) - s0w + tauw * var(y, p)
    worstAw = min(worstAw, slack / max(1.0, s0w))
    rec(slack >= -1e-10 * max(1.0, s0w, tauw * var(y, p)), "(A) window kind %d slack %g" % (kind, slack))
print("(A) other windows, 3000 instances: min relative slack", worstAw)

# optimality of tau: slope -> -tau, high precision, several Y
mp.mp.dps = 50
def S_mp(y, p):
    s = mp.sqrt(2 * mp.pi) * sum(pj * pk * mp.e ** (-(yj - yk) ** 2 / 2) for yj, pj in zip(y, p) for yk, pk in zip(y, p))
    s -= 2 * mp.sqrt(mp.pi) * sum(pj * mp.e ** (-yj ** 2 / 4) for yj, pj in zip(y, p))
    return s + mp.sqrt(2 * mp.pi / 3)
S0mp = mp.sqrt(2 * mp.pi) * (1 - mp.sqrt(2) + 1 / mp.sqrt(3)); TAUmp = mp.sqrt(2 * mp.pi) - mp.sqrt(mp.pi) / 2
for (y, p) in [([-1, 1], [mp.mpf(1) / 2, mp.mpf(1) / 2]), ([mp.mpf(-1) / 2, 2], [mp.mpf(4) / 5, mp.mpf(1) / 5]), ([-3, 0, 1], [mp.mpf(1) / 12, mp.mpf(2) / 3, mp.mpf(1) / 4])]:
    y = [mp.mpf(v) for v in y]; p = [mp.mpf(v) for v in p]
    assert abs(sum(a * b for a, b in zip(y, p))) < 1e-40 and abs(sum(a * a * b for a, b in zip(y, p)) - 1) < 1e-40
    for e in ["1e-2", "1e-4", "1e-8"]:
        e = mp.mpf(e)
        slope = (S_mp([e * v for v in y], p) - S0mp) / e ** 2
        rec(slope >= -TAUmp and abs(slope + TAUmp) < 10 * e, "(A) sharp slope eps=%s got %s" % (e, slope))
print("(A) slope sharpness OK to eps=1e-8 (mp, 50 digits)")


# ---------------------------------------------------------------- (B),(C),(D) on finite X
def _make_joint(n, kind):
    if kind == "markov":
        K = rng.dirichlet(np.full(n, rng.choice([.1, .5, 2])), n)
    elif kind == "noisyperm":
        e = rng.uniform(0, .3); K = (1 - e) * np.eye(n)[rng.permutation(n)] + e * rng.dirichlet(np.ones(n), n)
    elif kind == "cycle":
        K = np.roll(np.eye(n), 1, axis=1)
    elif kind == "indep":
        K = np.tile(rng.dirichlet(np.ones(n)), (n, 1))
    elif kind == "sym":
        A = rng.exponential(1, (n, n)); A = A + A.T; P = A / A.sum(); return P
    elif kind == "identity":
        K = np.eye(n)
        mu = rng.dirichlet(np.ones(n)); return np.diag(mu)
    evals, evecs = np.linalg.eig(K.T)
    mu = np.real(evecs[:, np.argmin(abs(evals - 1))]); mu = np.abs(mu) / np.abs(mu).sum()
    P = mu[:, None] * K
    return P


def make_joint(n, kind):
    while True:
        P = _make_joint(n, kind)
        if P.sum(1).min() > 1e-6 and np.allclose(P.sum(1), P.sum(0), atol=1e-10):
            return P / P.sum()


def rhos(P):
    mu = P.sum(1); mu2 = P.sum(0)
    assert np.allclose(mu, mu2, atol=1e-9), "marginals differ"
    Q = P / np.sqrt(np.outer(mu, mu))
    sm0 = np.sqrt(mu)
    U, s, Vt = np.linalg.svd(Q - np.outer(sm0, sm0))  # remove the trivial pair (constants)
    rho_m = s[0]
    a, b = U[:, 0] / sm0, Vt[0] / sm0  # mean zero, unit variance, E a(x) b(x') = rho_m
    if rho_m < 1e-9:  # independent pair: any centred unit-variance function will do
        v = rng.standard_normal(len(mu)); v -= (v @ sm0) * sm0; v /= np.linalg.norm(v); a = b = v / sm0
    assert abs(mu @ a) < 1e-8 and abs(mu @ b) < 1e-8 and abs(a @ P @ b - rho_m) < 1e-8
    # rho_s: sup |<a,Qa>| on sqrt(mu)-orthogonal real unit vectors = max |eig| of sym part restricted
    sm = np.sqrt(mu); Pr = np.eye(len(mu)) - np.outer(sm, sm)
    Sy = Pr @ (Q + Q.T) / 2 @ Pr
    ev, evec = np.linalg.eigh(Sy)
    i = np.argmax(abs(ev)); rho_s = abs(ev[i]); a_s = evec[:, i] / sm; c_s = ev[i]
    if rho_s < 1e-9:  # degenerate: eigh may return the constant direction; use a centred function
        a_s = a; c_s = float(a @ P @ a); rho_s = abs(c_s)  # (first run had this referee-side bug: 13 false alarms)
    assert abs(mu @ a_s) < 1e-8 and abs(mu @ a_s ** 2 - 1) < 1e-8
    return mu, rho_m, a, b, rho_s, a_s, c_s


def SIG(F, mu, d):
    D2 = ((F[:, None, :] - F[None, :, :]) ** 2).sum(-1)
    n2 = (F ** 2).sum(-1)
    return SQ2PI * mu @ hyp1f1(.5, d / 2, -D2 / 2) @ mu - 2 * SQPI * mu @ hyp1f1(.5, d / 2, -n2 / 4) + SQ2PI / math.sqrt(3)


def trcov(F, mu):
    m = mu @ F
    return float(mu @ ((F - m) ** 2).sum(1))


def Lpred_best(F, P, mu):
    """inf over ALL functions h(x) of E||h(x)-f(x')||^2 (<= inf over predictors g o f)."""
    K = P / mu[:, None]
    H = K @ F
    return float(np.einsum("xy,xyk->", P, (H[:, None, :] - F[None, :, :]) ** 2))


def Lpred(F, G, P):
    return float(np.einsum("xy,xyk->", P, (G[:, None, :] - F[None, :, :]) ** 2))


kinds = ["markov", "noisyperm", "cycle", "indep", "sym", "identity"]
worstB = 1e9
for trial in range(6000):
    n = int(rng.integers(2, 8)); d = int(rng.choice([1, 2, 3, 5, 16, 64])); kind = kinds[trial % 6]
    P = make_joint(n, kind); mu, rho_m, a, b, rho_s, a_s, _ = rhos(P)
    if mu.min() < 1e-9: continue
    al, be = 10 ** rng.uniform(-2, 2), 10 ** rng.uniform(-2, 2)
    if trial % 4 == 0:  # exactly at the threshold
        if rho_m > 1 - 1e-9: continue
        be = al * d * (1 - rho_m ** 2) / TAU
    F = 10 ** rng.uniform(-3, 1.2) * rng.standard_normal((n, d)) + rng.choice([0, 0, 1]) * rng.standard_normal(d)
    J = al * Lpred_best(F, P, mu) + be * SIG(F, mu, d)
    bound = be * S0 + (al * (1 - rho_m ** 2) - be * TAU / d) * trcov(F, mu)
    sl = (J - bound) / (al + be)
    worstB = min(worstB, sl)
    rec(sl >= -1e-10 * max(1, trcov(F, mu)), "(B) kind=%s n=%d d=%d al=%g be=%g slack=%g" % (kind, n, d, al, be, sl))
print("(B) 6000 random instances (best-possible predictor): min normalised slack", worstB)

# adversarial for (B)/(C): minimise J - bound over encoder tables at/near threshold
worstC = 1e9
for trial in range(150):
    n = int(rng.integers(2, 6)); d = int(rng.choice([1, 2, 3])); kind = kinds[trial % 5]
    P = make_joint(n, kind); mu, rho_m, a, b, rho_s, a_s, _ = rhos(P)
    if mu.min() < 1e-6 or rho_m > 1 - 1e-6: continue
    al = 1.0; be = al * d * (1 - rho_m ** 2) / TAU * rng.choice([1.0, 1.0, .5, 2.0])
    coef = al * (1 - rho_m ** 2) - be * TAU / d
    def obj(v):
        F = v.reshape(n, d)
        return al * Lpred_best(F, P, mu) + be * SIG(F, mu, d) - be * S0 - coef * trcov(F, mu)
    x0 = (10 ** rng.uniform(-2, .5) * rng.standard_normal((n, d))).ravel()
    res = minimize(obj, x0, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-15, "maxiter": 6000})
    worstC = min(worstC, res.fun)
    rec(res.fun >= -1e-11, "(B/C) adversarial kind=%s n=%d d=%d be/thr=%g val=%g" % (kind, n, d, be * TAU / (al * d * (1 - rho_m ** 2)), res.fun))
print("(B)/(C) adversarial minimisation of J - bound: min", worstC)

# (C) strict: any non-constant f has J > J0 strictly (spot check incl. tiny eps)
for trial in range(600):
    n = int(rng.integers(2, 7)); d = int(rng.choice([1, 2, 4])); P = make_joint(n, kinds[trial % 5])
    mu, rho_m, *_ = rhos(P)
    if mu.min() < 1e-6 or rho_m > 1 - 1e-3: continue
    al = 1.0; be = .9 * al * d * (1 - rho_m ** 2) / TAU
    F = 10 ** rng.uniform(-3, 1) * rng.standard_normal((n, d))
    J = al * Lpred_best(F, P, mu) + be * SIG(F, mu, d)
    rec(J - be * S0 > 0, "(C) strict fails")
    # constant nonzero embedding is NOT better than zero
    c = rng.standard_normal(d); Fc = np.tile(c, (n, 1))
    rec(al * Lpred_best(Fc, P, mu) + be * SIG(Fc, mu, d) >= be * S0 - 1e-13, "(C) constant embedding beats 0")

# (D): below threshold by factor (1+delta) there must exist (f,g) with J<J0.
# My own construction from the statement: d>=2: f = eps (a e1 + s b e2), g(z) = (0, rho s z1)
# (a,b top singular functions); d=1: f = eps a_s, g(z) = c z with c = E a_s(x)a_s(x').
cntD = 0; minmarg = 0
for trial in range(1500):
    n = int(rng.integers(2, 8)); d = int(rng.choice([1, 2, 2, 3, 8, 64])); kind = kinds[trial % 6]
    P = make_joint(n, kind); mu, rho_m, a, b, rho_s, a_s, ev = rhos(P)
    if mu.min() < 1e-6: continue
    delta = float(rng.choice([1e-3, 1e-2, .1, 1.0]))
    al = 1.0
    if d >= 2:
        thr = al * d * (1 - rho_m ** 2)
        be = (thr * (1 + delta) + (1e-3 if rho_m > 1 - 1e-9 else 0)) / TAU
        best = 1e9
        for s in [1, 3, 10, 30, 100, 300, 1000, 3000]:
            for eps in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]:
                F = np.zeros((n, d)); F[:, 0] = eps * a; F[:, 1] = eps * s * b
                G = np.zeros((n, d)); G[:, 1] = rho_m * s * F[:, 0]  # linear predictor, function of z
                val = (al * Lpred(F, G, P) + be * SIG(F, mu, d) - be * S0) / (eps * eps * (1 + s * s))
                best = min(best, val)
    else:
        thr = al * (1 - rho_s ** 2)
        be = (thr * (1 + delta) + (1e-3 if rho_s > 1 - 1e-9 else 0)) / TAU
        best = 1e9
        for eps in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]:
            F = (eps * a_s)[:, None]; G = ev * F
            val = (al * Lpred(F, G, P) + be * SIG(F, mu, 1) - be * S0) / eps ** 2
            best = min(best, val)
    cntD += 1
    rec(best < 0, "(D) no J<J0 found: kind=%s n=%d d=%d delta=%g rho_m=%g rho_s=%g best=%g" % (kind, n, d, delta, rho_m, rho_s, best))
print("(D) %d instances just below threshold: explicit (f,g) with J<J0 found in all? ->" % cntD, not any(m.startswith("(D)") for m in fails))

# mp confirmation of one (D) instance near threshold (cancellation check), d=2, non-exchangeable chain
mp.mp.dps = 40
P = make_joint(4, "markov"); mu, rho_m, a, b, rho_s, a_s, ev = rhos(P); d = 2
al = 1.0; be = al * d * (1 - rho_m ** 2) * 1.01 / TAU; s = 300.0; eps = 1e-4
F = np.zeros((4, 2)); F[:, 0] = eps * a; F[:, 1] = eps * s * b; G = np.zeros((4, 2)); G[:, 1] = rho_m * s * F[:, 0]
def SIG_mp(F, mu, d):
    n = len(mu); tot = mp.mpf(0)
    for i in range(n):
        for j in range(n):
            tot += mp.sqrt(2 * mp.pi) * mu[i] * mu[j] * mp.hyp1f1(.5, d / 2, -mp.fsum((mp.mpf(F[i, k]) - mp.mpf(F[j, k])) ** 2 for k in range(d)) / 2)
        tot -= 2 * mp.sqrt(mp.pi) * mu[i] * mp.hyp1f1(.5, d / 2, -mp.fsum(mp.mpf(F[i, k]) ** 2 for k in range(d)) / 4)
    return tot + mp.sqrt(2 * mp.pi / 3)
dj = al * Lpred(F, G, P) + be * (SIG_mp(F, mu, d) - S0mp)
print("(D) mp check d=2 markov n=4: rho_m=%.6f rho_s=%.6f  J-J0 = %s (float64: %g)" % (rho_m, rho_s, mp.nstr(dj, 8), al * Lpred(F, G, P) + be * (SIG(F, mu, d) - S0)))
rec(dj < 0, "(D) mp check not negative")

# d=1, rho_s<rho_m probe (NOT claimed either way): 3-cycle, rho_m=1, rho_s=1/2
P = make_joint(3, "cycle"); mu, rho_m, a, b, rho_s, a_s, ev = rhos(P)
print("probe d=1 3-cycle: rho_m=%.4f rho_s=%.4f (statement makes no iff claim here)" % (rho_m, rho_s))

print("\nTESTS RUN:", tests, " FAILURES:", len(fails))
for m in fails[:20]:
    print("  ", m)
sys.exit(1 if fails else 0)
