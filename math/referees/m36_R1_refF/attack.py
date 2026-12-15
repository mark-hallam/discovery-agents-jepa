#!/usr/bin/env python3
"""Referee refF attack on m36/R1, written from SETTING + STATEMENT only
(before reading the proof or the author's check script).

Everything is computed from the definitions:
  - whitening by an explicit symmetric inverse square root,
  - S_Z(u) by numerical integration of |psi_u(t)-exp(-t^2/2)|^2 exp(-t^2/2),
  - E_u by quadrature over the sphere (d = 1, 2, 3) or by the stated density,
  - acc by direct numerical maximisation over (w, b),
and compared with the closed forms F, G_d, Phi_N(a/sqrt(1-a^2)) of the statement.
"""
import sys, random, math
import mpmath as mp
import numpy as np
from scipy import optimize, stats

mp.mp.dps = 40
random.seed(20261215)
np.random.seed(20261215)

TESTS = 0
FAILS = []


def check(name, ok, detail=""):
    global TESTS
    TESTS += 1
    if not ok:
        FAILS.append((name, detail))
        print("  FAIL", name, detail)


# ---------- closed forms exactly as written in the STATEMENT ----------
def F(s):
    s = mp.mpf(s)
    s2 = s * s
    return mp.sqrt(2 * mp.pi) * (
        (1 + mp.exp(-2 * s2 / (3 - 2 * s2))) / (2 * mp.sqrt(3 - 2 * s2))
        - 2 * mp.exp(-s2 / (2 * (3 - s2))) / mp.sqrt(3 - s2)
        + 1 / mp.sqrt(3)
    )


def G(d, a):
    a = mp.mpf(a)
    if d == 1:
        return F(a)
    if d == 2:  # u1 = cos(theta), theta uniform
        return mp.quad(lambda th: F(a * mp.cos(th)), [0, mp.pi / 2, mp.pi]) / mp.pi
    p = mp.mpf(d - 3) / 2
    norm = mp.beta(mp.mpf(1) / 2, mp.mpf(d - 1) / 2)
    return mp.quad(lambda x: F(a * x) * (1 - x * x) ** p, [-1, 0, 1]) / norm


# ---------- definitions computed directly ----------
def sym_inv_sqrt(S):
    E, Q = mp.eigsy(S)
    n = S.rows
    D = mp.zeros(n)
    for i in range(n):
        assert E[i] > 0
        D[i, i] = 1 / mp.sqrt(E[i])
    return Q * D * Q.T


def S_mixture_1d(comps):
    """comps: list of (weight, mean, var) of the projected law. Direct integral."""
    def integrand(t):
        psi = mp.mpc(0)
        for p, m, v in comps:
            psi += p * mp.exp(mp.mpc(0, 1) * t * m - v * t * t / 2)
        return abs(psi - mp.exp(-t * t / 2)) ** 2 * mp.exp(-t * t / 2)
    return mp.quad(integrand, [-mp.inf, -6, -2, 0, 2, 6, mp.inf])


def rand_spd(d, cond_exp):
    M = mp.matrix(d, d)
    for i in range(d):
        for j in range(d):
            M[i, j] = mp.mpf(random.gauss(0, 1))
    Q, _ = mp.qr(M)
    D = mp.zeros(d)
    for i in range(d):
        D[i, i] = mp.mpf(10) ** mp.mpf(random.uniform(-cond_exp, cond_exp))
    return Q * D * Q.T


def rand_vec(d, scale=1.0):
    return mp.matrix([mp.mpf(random.gauss(0, 1)) * scale for _ in range(d)])


def rand_unit(d):
    v = rand_vec(d)
    return v / mp.norm(v)


def model(d, dscale, cond_exp):
    mu0 = rand_vec(d, 3.0)
    delta = rand_vec(d, dscale)
    Sw = rand_spd(d, cond_exp)
    return mu0, delta, Sw


def whitened_projection(mu0, delta, Sw, u):
    """Projected law of <u, Sigma^{-1/2}(z-mu0)> as a 1-d mixture, from definitions."""
    Sigma = Sw + delta * delta.T
    R = sym_inv_sqrt(Sigma)
    c = (u.T * R * delta)[0]
    v = (u.T * R * Sw * R * u)[0]
    a2 = (delta.T * mp.inverse(Sigma) * delta)[0]
    a = mp.sqrt(a2) if a2 > 0 else mp.mpf(0)
    return [(mp.mpf(1) / 2, c, v), (mp.mpf(1) / 2, -c, v)], a, R


TOL = mp.mpf(10) ** (-22)

# ===================== T0: sanity of the integrator against Monte Carlo ==========
print("T0 Monte Carlo sanity of the pipeline (empirical characteristic function)")
d = 3
mu0, delta, Sw = model(d, 0.9, 0.5)
u = rand_unit(d)
comps, a, R = whitened_projection(mu0, delta, Sw, u)
N = 400000
Lw = np.linalg.cholesky(np.array(Sw.tolist(), dtype=float))
y = np.random.choice([-1.0, 1.0], size=N)
z = np.array([float(x) for x in mu0])[None, :] + y[:, None] * np.array([float(x) for x in delta])[None, :] \
    + np.random.randn(N, d) @ Lw.T
proj = (z - np.array([float(x) for x in mu0])[None, :]) @ np.array(R.tolist(), dtype=float) @ np.array([float(x) for x in u])
ts = np.linspace(-9, 9, 361)
pr = proj[::4]  # 1e5 samples; bias of the plug-in statistic is at most sqrt(2pi)/N = 2.5e-5
phi = np.array([np.exp(1j * t * pr).mean() for t in ts])
S_mc = np.trapezoid(np.abs(phi - np.exp(-ts**2 / 2)) ** 2 * np.exp(-ts**2 / 2), ts)
S_ex = S_mixture_1d(comps)
print("   a=%.4f c=%.4f  S exact-integral %.6e, MC plug-in (N=1e5) %.6e, F(c) %.6e" % (float(a), float(comps[0][1]), float(S_ex), S_mc, float(F(comps[0][1]))))
check("T0 MC sanity", abs(S_mc - float(S_ex)) < 1e-4, "%g vs %g" % (S_mc, float(S_ex)))

# ===================== T1: (B) per direction ==========
print("T1 (B) per-direction closed form S_zt(u) = F(a<u,m>)")
worst = mp.mpf(0)
cases = []
for d in (1, 2, 3, 5, 8):
    for dscale in (1e-3, 0.05, 0.5, 1.0, 5.0, 300.0):
        for cond in (0.0, 1.0, 3.0):
            cases.append((d, dscale, cond))
for (d, dscale, cond) in cases:
    mu0, delta, Sw = model(d, dscale, cond)
    Sigma = Sw + delta * delta.T
    u = rand_unit(d) if d > 1 else mp.matrix([random.choice([-1, 1])])
    comps, a, R = whitened_projection(mu0, delta, Sw, u)
    check("T1 a in [0,1)", 0 <= a < 1, str(a))
    m = (R * delta) / a
    check("T1 |m|=1", abs(mp.norm(m) - 1) < TOL, str(mp.norm(m)))
    c = comps[0][1]
    check("T1 variance=1-c^2", abs(comps[0][2] - (1 - c * c)) < TOL, str(comps[0][2] - (1 - c * c)))
    S_num = S_mixture_1d(comps)
    S_cf = F(a * (u.T * m)[0])
    err = abs(S_num - S_cf)
    worst = max(worst, err)
    check("T1 S=F", err < mp.mpf(10) ** (-20) + mp.mpf(10) ** (-15) * abs(S_cf), "d=%d ds=%g cond=%g err=%s" % (d, dscale, cond, mp.nstr(err, 5)))
print("   worst abs error", mp.nstr(worst, 5))

# delta = 0 edge: S should be exactly 0 in every direction
mu0, delta, Sw = model(4, 0.0, 1.0)
comps, a, R = whitened_projection(mu0, delta, Sw, rand_unit(4))
check("T1 delta=0 gives a=0", a == 0)
check("T1 delta=0 gives S=0", abs(S_mixture_1d(comps)) < TOL)
check("F(0)=0", abs(F(0)) < mp.mpf(10) ** (-35), str(F(0)))

# ===================== T2: (B) W(z) = G_d(a), E_u by independent sphere quadrature ==========
print("T2 (B) W(z) = G_d(a) with E_u computed from the definition")
for d in (1, 2, 3):
    for dscale in (0.3, 1.0, 4.0):
        mu0, delta, Sw = model(d, dscale, 1.0)
        Sigma = Sw + delta * delta.T
        R = sym_inv_sqrt(Sigma)
        a = mp.sqrt((delta.T * mp.inverse(Sigma) * delta)[0])

        def Sdir(u):
            c = (u.T * R * delta)[0]
            v = (u.T * R * Sw * R * u)[0]
            return S_mixture_1d([(mp.mpf(1) / 2, c, v), (mp.mpf(1) / 2, -c, v)])
        if d == 1:
            Wnum = (Sdir(mp.matrix([1])) + Sdir(mp.matrix([-1]))) / 2
        elif d == 2:
            nq = 48  # periodic trapezoid: spectrally accurate for analytic periodic integrand
            Wnum = sum(Sdir(mp.matrix([mp.cos(2 * mp.pi * k / nq), mp.sin(2 * mp.pi * k / nq)])) for k in range(nq)) / nq
        else:
            # Gauss-Legendre in cos(polar) x trapezoid in azimuth
            xs, ws = np.polynomial.legendre.leggauss(16)
            nq = 24
            Wnum = mp.mpf(0)
            for x, w in zip(xs, ws):
                st = math.sqrt(1 - x * x)
                for k in range(nq):
                    ph = 2 * math.pi * k / nq
                    uu = mp.matrix([st * math.cos(ph), st * math.sin(ph), x])
                    uu = uu / mp.norm(uu)
                    Wnum += mp.mpf(w) / 2 / nq * Sdir(uu)
        Wcf = G(d, a)
        rel = abs(Wnum - Wcf) / abs(Wcf)
        print("   d=%d a=%s W_num=%s G_d=%s rel=%s" % (d, mp.nstr(a, 6), mp.nstr(Wnum, 12), mp.nstr(Wcf, 12), mp.nstr(rel, 3)))
        check("T2 W=G_d", rel < (mp.mpf(10) ** (-12) if d < 3 else mp.mpf(10) ** (-9)), "d=%d rel=%s" % (d, mp.nstr(rel, 5)))

# density claim for u_1, d>=2: compare G_d with Monte Carlo over the sphere and with exact moment series
for d in (2, 3, 4, 7, 20):
    a = mp.mpf("0.9")
    U = np.random.randn(200000, d)
    u1 = U[:, 0] / np.linalg.norm(U, axis=1)
    Fv = np.array([float(F(a * x)) for x in u1[:20000]])
    mc, se = Fv.mean(), Fv.std() / math.sqrt(len(Fv))
    check("T2 density of u_1 (MC)", abs(mc - float(G(d, a))) < 5 * se + 1e-12, "d=%d mc=%g G=%g se=%g" % (d, mc, float(G(d, a)), se))

# ===================== T3: (A) affine invariance ==========
print("T3 (A) affine invariance")
# (i) inside the model class: a and W for A z + b, any d
for d in (1, 2, 3, 6):
    for trial in range(4):
        mu0, delta, Sw = model(d, random.choice([0.2, 1.0, 3.0]), 1.0)
        A = mp.matrix(d, d)
        for i in range(d):
            for j in range(d):
                A[i, j] = mp.mpf(random.gauss(0, 1)) * (10 ** random.uniform(-2, 2))
        if trial == 0:
            A = -A  # include orientation flips / negative scalars
        b = rand_vec(d, 10.0)
        Sig = Sw + delta * delta.T
        a1 = mp.sqrt((delta.T * mp.inverse(Sig) * delta)[0])
        d2 = A * delta
        Sw2 = A * Sw * A.T
        Sw2 = (Sw2 + Sw2.T) / 2
        Sig2 = Sw2 + d2 * d2.T
        a2 = mp.sqrt((d2.T * mp.inverse(Sig2) * d2)[0])
        check("T3 a invariant", abs(a1 - a2) < mp.mpf(10) ** (-18), "d=%d %s" % (d, mp.nstr(a1 - a2, 5)))
# (ii) general non-Gaussian-mixture-symmetric Z in d=2 (three unequal components, different covariances)
def W_general_2d(comps):  # comps: (p, mean vec, cov mat)
    mu = sum((p * m for p, m, C in comps), mp.zeros(2, 1))
    Sig = mp.zeros(2)
    for p, m, C in comps:
        Sig += p * (C + (m - mu) * (m - mu).T)
    R = sym_inv_sqrt(Sig)
    nq = 64
    tot = mp.mpf(0)
    for k in range(nq):
        u = mp.matrix([mp.cos(2 * mp.pi * k / nq), mp.sin(2 * mp.pi * k / nq)])
        tot += S_mixture_1d([(p, (u.T * R * (m - mu))[0], (u.T * R * C * R * u)[0]) for p, m, C in comps])
    return tot / nq
comps = [(mp.mpf("0.5"), rand_vec(2, 2.0), rand_spd(2, 0.5)),
         (mp.mpf("0.3"), rand_vec(2, 2.0), rand_spd(2, 0.5)),
         (mp.mpf("0.2"), rand_vec(2, 2.0), rand_spd(2, 0.5))]
W0 = W_general_2d(comps)
for trial in range(3):
    A = mp.matrix([[random.gauss(0, 1) for _ in range(2)] for _ in range(2)])
    if trial == 1:
        A = mp.matrix([[0, 1], [1, 0]]) * A * mp.mpf(1000)
    b = rand_vec(2, 5.0)
    comps2 = [(p, A * m + b, A * C * A.T) for p, m, C in comps]
    W1 = W_general_2d(comps2)
    print("   general Z: W=%s  W(AZ+b)=%s" % (mp.nstr(W0, 15), mp.nstr(W1, 15)))
    check("T3 W(AZ+b)=W(Z) general Z", abs(W0 - W1) < mp.mpf(10) ** (-12) * abs(W0), mp.nstr(W0 - W1, 5))
# (iii) d = 1, general Z (asymmetric mixture), A negative
c1 = [(mp.mpf("0.7"), mp.mpf("0.3"), mp.mpf("0.2")), (mp.mpf("0.3"), mp.mpf("2.5"), mp.mpf("1.7"))]
def W_1d(c):
    mu = sum(p * m for p, m, v in c)
    var = sum(p * (v + (m - mu) ** 2) for p, m, v in c)
    s = mp.sqrt(var)
    plus = S_mixture_1d([(p, (m - mu) / s, v / var) for p, m, v in c])
    minus = S_mixture_1d([(p, -(m - mu) / s, v / var) for p, m, v in c])
    return (plus + minus) / 2
Wa = W_1d(c1)
Wb = W_1d([(p, -7 * m + 3, 49 * v) for p, m, v in c1])
check("T3 d=1 general Z, negative A", abs(Wa - Wb) < mp.mpf(10) ** (-20), mp.nstr(Wa - Wb, 5))

# ===================== T4: (C) probe accuracy ==========
print("T4 (C) acc = Phi_N(a/sqrt(1-a^2)) by direct maximisation over (w,b)")
def acc_of(w, b, mu0, delta, Sw):
    s = math.sqrt(max(w @ Sw @ w, 0.0))
    mp_, mm_ = w @ (mu0 + delta) + b, w @ (mu0 - delta) + b
    if s == 0.0:
        return 0.5 * (1.0 if mp_ >= 0 else 0.0) + 0.5 * (1.0 if mm_ < 0 else 0.0)
    return 0.5 * stats.norm.cdf(mp_ / s) + 0.5 * stats.norm.cdf(-mm_ / s)
maxexcess = -1.0
for d in (1, 2, 3, 6, 15):
    for dscale in (0.0, 0.01, 0.3, 1.0, 3.0):
        mu0 = np.random.randn(d) * 3
        delta = np.random.randn(d) * dscale
        M = np.random.randn(d, d)
        Sw = M @ M.T + 0.05 * np.eye(d)
        Sig = Sw + np.outer(delta, delta)
        a = math.sqrt(delta @ np.linalg.solve(Sig, delta))
        claim = stats.norm.cdf(a / math.sqrt(1 - a * a))
        best = 0.0
        for r in range(40):
            x0 = np.random.randn(d + 1) * (10 ** np.random.uniform(-1, 1))
            res = optimize.minimize(lambda x: -acc_of(x[:d], x[d], mu0, delta, Sw), x0, method="Nelder-Mead",
                                    options={"xatol": 1e-10, "fatol": 1e-13, "maxiter": 4000})
            best = max(best, -res.fun)
        # also random brute-force probes (adversarial: degenerate w = 0)
        for r in range(2000):
            x = np.random.randn(d + 1) * (10 ** np.random.uniform(-2, 2))
            best = max(best, acc_of(x[:d], x[d], mu0, delta, Sw))
        best = max(best, acc_of(np.zeros(d), 0.0, mu0, delta, Sw), acc_of(np.zeros(d), -1.0, mu0, delta, Sw))
        maxexcess = max(maxexcess, best - claim)
        check("T4 no probe beats claim", best <= claim + 1e-9, "d=%d ds=%g best=%.12f claim=%.12f" % (d, dscale, best, claim))
        if d <= 6:
            check("T4 claim attained", best >= claim - 1e-6, "d=%d ds=%g best=%.12f claim=%.12f" % (d, dscale, best, claim))
print("   max(best - claim) over cases: %.3e" % maxexcess)

# ===================== T5: (D) monotonicity of F, G_d; rank equivalence ==========
print("T5 (D) F strictly increasing on [0,1] (dense high-precision scan)")
mp.mp.dps = 60
prev = F(0)
bad = 0
n = 4000
for k in range(1, n + 1):
    cur = F(mp.mpf(k) / n)
    if not cur > prev:
        bad += 1
    prev = cur
check("T5 F increasing on grid 1/4000", bad == 0, "violations=%d" % bad)
# near zero, geometric grid down to 1e-12 (F ~ s^8 so need high precision)
mp.mp.dps = 150
prev = mp.mpf(0)
bad = 0
s = mp.mpf(10) ** (-12)
while s < 1:
    cur = F(s)
    if not cur > prev:
        bad += 1
    prev = cur
    s *= mp.mpf("1.01")
check("T5 F increasing on geometric grid from 1e-12", bad == 0, "violations=%d" % bad)
# derivative sign on fine grid
bad = 0
minratio = mp.inf
for k in range(1, 2001):
    s = mp.mpf(k) / 2000
    dF = mp.diff(F, s)
    minratio = min(minratio, dF / s ** 7)
    if not dF > 0:
        bad += 1
check("T5 F' > 0 on grid", bad == 0, "violations=%d" % bad)
print("   min over grid of F'(s)/s^7 =", mp.nstr(minratio, 8), "(limit at 0 should be 8*c8 =", mp.nstr(8 * mp.mpf(35) / 3888 * mp.sqrt(2 * mp.pi / 3), 8), ")")
mp.mp.dps = 40
F1 = F(1)
F1_claim = mp.sqrt(2 * mp.pi) * ((1 + mp.exp(-2)) / 2 - mp.sqrt(2) * mp.exp(mp.mpf(-1) / 4) + 1 / mp.sqrt(3))
print("   F(1) =", mp.nstr(F1, 12))
check("T5 F(1) closed form", abs(F1 - F1_claim) < mp.mpf(10) ** (-35))
check("T5 F(1) = 0.109357...", mp.floor(F1 * 10 ** 6) == 109357, mp.nstr(F1, 12))

print("T5 G_d strictly increasing, G_d(0)=0, rank equivalence W<->acc")
for d in (1, 2, 3, 4, 5, 10, 64, 1000):
    check("T5 G_d(0)=0", abs(G(d, 0)) < mp.mpf(10) ** (-30))
    prev = mp.mpf(0)
    bad = 0
    for k in range(1, 41):
        cur = G(d, mp.mpf(k) / 40)
        if not cur > prev:
            bad += 1
        prev = cur
    check("T5 G_d increasing", bad == 0, "d=%d violations=%d" % (d, bad))
# random pairs of encoders, very close a's and tiny a's (adversarial for strictness)
def Phi(x):
    return mp.ncdf(x)
for d in (1, 2, 5, 30):
    for trial in range(30):
        kind = trial % 3
        if kind == 0:
            a1, a2 = mp.mpf(random.random()), mp.mpf(random.random())
        elif kind == 1:
            a1 = mp.mpf(random.random()); a2 = a1 * (1 + mp.mpf(10) ** (-10))
        else:
            a1 = mp.mpf(10) ** (-random.uniform(1, 4)); a2 = a1 * mp.mpf("1.001")
        a2 = min(a2, mp.mpf("0.999999"))
        W1, W2 = G(d, a1), G(d, a2)
        p1, p2 = Phi(a1 / mp.sqrt(1 - a1 ** 2)), Phi(a2 / mp.sqrt(1 - a2 ** 2))
        check("T5 rank iff", (W1 < W2) == (p1 < p2) and (W1 > W2) == (p1 > p2), "d=%d a1=%s a2=%s" % (d, mp.nstr(a1, 12), mp.nstr(a2, 12)))
# Gamma_d composition: W = Gamma_d(acc)
for d in (1, 3):
    for a in (mp.mpf("0.1"), mp.mpf("0.5"), mp.mpf("0.97")):
        p = Phi(a / mp.sqrt(1 - a * a))
        q = mp.sqrt(2) * mp.erfinv(2 * p - 1)
        check("T5 Gamma_d(acc)=G_d(a)", abs(G(d, q / mp.sqrt(1 + q * q)) - G(d, a)) < mp.mpf(10) ** (-25))

# ===================== T6: (E) dimension law ==========
print("T6 (E) small-s law and d^4 law")
c8 = mp.mpf(35) / 3888 * mp.sqrt(2 * mp.pi / 3)
mp.mp.dps = 120
for e in (2, 4, 6, 8):
    s = mp.mpf(10) ** (-e)
    r = F(s) / s ** 8
    check("T6 F(s)/s^8 -> c8", abs(r / c8 - 1) < 10 * s ** 2, "s=1e-%d ratio/c8-1=%s" % (e, mp.nstr(r / c8 - 1, 5)))
mp.mp.dps = 40
lim_const = mp.mpf(1225) / 1296 * mp.sqrt(2 * mp.pi / 3)
print("   (1225/1296) sqrt(2pi/3) =", mp.nstr(lim_const, 10))
check("T6 constant = 1.36791...", mp.floor(lim_const * 10 ** 5) == 136791, mp.nstr(lim_const, 10))
# exact Taylor coefficients of F in s^2 via mpmath.taylor on F(sqrt(x)); moments of u_1 exact
mp.mp.dps = 80
def G_series(d, a, K=60):
    # F(s) = sum_k f_k s^{2k};   E u_1^{2k} = prod_{j<k} (2j+1)/(d+2j)
    fk = mp.taylor(lambda x: mp.sqrt(2 * mp.pi) * ((1 + mp.exp(-2 * x / (3 - 2 * x))) / (2 * mp.sqrt(3 - 2 * x))
                   - 2 * mp.exp(-x / (2 * (3 - x))) / mp.sqrt(3 - x) + 1 / mp.sqrt(3)), 0, K)
    tot = mp.mpf(0)
    mom = mp.mpf(1)
    for k in range(K + 1):
        if k > 0:
            mom *= mp.mpf(2 * k - 1) / (d + 2 * k - 2)
        tot += fk[k] * mom * mp.mpf(a) ** (2 * k)
    return tot, fk
tot, fk = G_series(10, 0.5)
check("T6 Taylor f_0..f_3 vanish", all(abs(fk[k]) < mp.mpf(10) ** (-60) for k in range(4)), str([mp.nstr(x, 5) for x in fk[:5]]))
check("T6 f_4 = c8", abs(fk[4] - c8) < mp.mpf(10) ** (-60), mp.nstr(fk[4] - c8, 5))
# cross-check series against quadrature for moderate d, small a (series radius: |s|^2 < 3/2)
for d in (3, 10, 50):
    for a in ("0.3", "0.8", "1"):
        gs, _ = G_series(d, mp.mpf(a), K=120)
        gq = G(d, mp.mpf(a))
        check("T6 series vs quadrature", abs(gs / gq - 1) < mp.mpf(10) ** (-12), "d=%d a=%s rel=%s" % (d, a, mp.nstr(gs / gq - 1, 5)))
for a in ("1", "0.7", "0.2", "0.01"):
    row = []
    prev_err = None
    ok = True
    for d in (10 ** 2, 10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6, 10 ** 8):
        gs, _ = G_series(d, mp.mpf(a), K=40)
        ratio = mp.mpf(d) ** 4 * gs / (lim_const * mp.mpf(a) ** 8)
        err = abs(ratio - 1)
        row.append(mp.nstr(ratio, 10))
        if prev_err is not None and not err < prev_err:
            ok = False
        prev_err = err
    print("   a=%s  d^4 G_d(a)/(const a^8) for d=1e2..1e8:" % a, row)
    check("T6 d^4 law converges", ok and prev_err < mp.mpf(10) ** (-6), "a=%s last err=%s" % (a, mp.nstr(prev_err, 5)))
# direct quadrature (no series) for d = 2000 as independent check of the series route
mp.mp.dps = 40
for a in ("1", "0.4"):
    d = 2000
    gq = G(d, mp.mpf(a))
    gs, _ = G_series(d, mp.mpf(a), K=40)
    check("T6 quadrature d=2000 matches series", abs(gq / gs - 1) < mp.mpf(10) ** (-10), "a=%s rel=%s" % (a, mp.nstr(gq / gs - 1, 5)))

print()
print("TESTS RUN:", TESTS)
print("FAILURES:", len(FAILS))
for f in FAILS:
    print("  ", f)
sys.exit(1 if FAILS else 0)
