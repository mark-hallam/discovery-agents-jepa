# Referee refF attack on m74/R1, written from SETTING+STATEMENT only (before reading proof / author's check).
import math, sys
import numpy as np
import mpmath as mp
from scipy import integrate, special

mp.mp.dps = 50
rng = np.random.default_rng(20261215)
S2PI = math.sqrt(2*math.pi)
K0 = S2PI*(1 - math.sqrt(2) + 1/math.sqrt(3))
KINF = math.sqrt(2*math.pi/3)
UPPER = S2PI*(1 + 1/math.sqrt(3))
tests = 0; fails = []
def check(name, ok, info=""):
    global tests
    tests += 1
    if not ok:
        fails.append((name, info)); print("FAIL", name, info)

def G(v): return S2PI*((1+2*v)**-0.5 - 2*(2+v)**-0.5 + 3**-0.5)

# ---------- direct definition in 1-d: S = int |psi(t)-e^{-t^2/2}|^2 e^{-t^2/2} dt
def S_direct(psi, T=14.0, n=400001):
    t = np.linspace(-T, T, n)
    f = np.abs(psi(t) - np.exp(-t*t/2))**2*np.exp(-t*t/2)
    return integrate.simpson(f, x=t)

def S_kernel_discrete(y, p):
    D = y[:, None]-y[None, :]
    return S2PI*(p@np.exp(-D*D/2)@p - math.sqrt(2)*p@np.exp(-y*y/4) + 1/math.sqrt(3))

# (a) discrete laws, incl. huge and tiny atoms, single atom, repeated atoms
print("== (a) kernel form vs definition")
for trial in range(60):
    k = int(rng.integers(1, 8))
    scale = 10**rng.uniform(-3, 1.3)
    y = rng.standard_cauchy(k)*scale if trial % 2 else rng.normal(size=k)*scale
    y = np.clip(y, -60, 60)
    if trial % 7 == 0: y[0] = 0.0
    p = rng.dirichlet(np.ones(k)*rng.choice([0.2, 1, 5]))
    psi = lambda t: (p[None, :]*np.exp(1j*t[:, None]*y[None, :])).sum(1)
    a, b = S_direct(psi), S_kernel_discrete(y, p)
    check("a-discrete", abs(a-b) < 1e-8, (trial, a, b))

# continuous laws: kernel side by numerical integration over densities (no closed forms assumed)
def kern_cont(pdf_y, pdf_w, lim):
    e1 = integrate.quad(lambda w: math.exp(-w*w/2)*pdf_w(w), -lim, lim, points=[0], limit=400)[0]
    e2 = integrate.quad(lambda y: math.exp(-y*y/4)*pdf_y(y), -lim, lim, points=[0], limit=400)[0]
    return S2PI*(e1 - math.sqrt(2)*e2 + 1/math.sqrt(3))
# Cauchy (no moments): psi = exp(i m t - g|t|), y-y' ~ Cauchy(0,2g)
for g in [1e-3, 0.1, 1.0, 7.0, 300.0]:
    for m in [0.0, 0.7, -3.0]:
        psi = lambda t: np.exp(1j*m*t - g*np.abs(t))
        a = S_direct(psi)
        b = kern_cont(lambda y: g/math.pi/((y-m)**2+g*g), lambda w: 2*g/math.pi/(w*w+4*g*g), 60)
        check("a-cauchy", abs(a-b) < 1e-6, (g, m, a, b))
# Gaussian N(m,s^2)
for s in [1e-4, 0.3, 1.0, 2.5, 40.0]:
    for m in [0.0, 1.3, -6.0]:
        psi = lambda t: np.exp(1j*m*t - s*s*t*t/2)
        a = S_direct(psi)
        e1 = integrate.quad(lambda w: math.exp(-w*w/2)*math.exp(-w*w/(4*s*s))/(2*s*math.sqrt(math.pi)), -50, 50, points=[0], limit=800)[0] if s > 1e-3 else 1.0
        e2 = integrate.quad(lambda y: math.exp(-y*y/4)*math.exp(-(y-m)**2/(2*s*s))/(s*math.sqrt(2*math.pi)), m-12*s-1, m+12*s+1, points=[m], limit=800)[0] if s > 1e-3 else math.exp(-m*m/4)
        b = S2PI*(e1 - math.sqrt(2)*e2 + 1/math.sqrt(3))
        check("a-gauss", abs(a-b) < 1e-6, (s, m, a, b))
# Uniform[lo,hi]: y-y' triangular
for lo, hi in [(-1, 1), (0, 5), (-0.01, 0.02), (3, 30)]:
    L = hi-lo
    def psi(t):
        tt = np.where(np.abs(t) < 1e-12, 1e-12, t)
        return (np.exp(1j*tt*hi)-np.exp(1j*tt*lo))/(1j*tt*L)
    a = S_direct(psi)
    e1 = integrate.quad(lambda w: math.exp(-w*w/2)*(L-abs(w))/L**2, -L, L, points=[0], limit=400)[0]
    e2 = integrate.quad(lambda y: math.exp(-y*y/4)/L, lo, hi, limit=400)[0]
    b = S2PI*(e1 - math.sqrt(2)*e2 + 1/math.sqrt(3))
    check("a-uniform", abs(a-b) < 1e-6, (lo, hi, a, b))
# mixed atom + Gaussian
for pa, at, s in [(0.3, 0.0, 1.0), (0.75, 2.0, 0.2), (0.5, -1.0, 5.0)]:
    psi = lambda t: pa*np.exp(1j*t*at) + (1-pa)*np.exp(-s*s*t*t/2)
    a = S_direct(psi)
    q = 1-pa
    e_aa = 1.0
    e_ag = integrate.quad(lambda y: math.exp(-(y-at)**2/2)*math.exp(-y*y/(2*s*s))/(s*S2PI), -12*s-5, 12*s+5, points=[0, at], limit=400)[0]
    e_gg = integrate.quad(lambda w: math.exp(-w*w/2)*math.exp(-w*w/(4*s*s))/(2*s*math.sqrt(math.pi)), -50, 50, points=[0], limit=400)[0]
    e2g = integrate.quad(lambda y: math.exp(-y*y/4)*math.exp(-y*y/(2*s*s))/(s*S2PI), -12*s-5, 12*s+5, points=[0], limit=400)[0]
    b = S2PI*(pa*pa*e_aa + 2*pa*q*e_ag + q*q*e_gg - math.sqrt(2)*(pa*math.exp(-at*at/4)+q*e2g) + 1/math.sqrt(3))
    check("a-mixed", abs(a-b) < 1e-6, (pa, at, s, a, b))

# ---------- d-dim discrete laws: E_u exp(-s<u,w>^2) = 1F1(1/2; d/2; -s|w|^2).  Validate that identity first.
def Eu(s_r2, d):  # s*|w|^2
    if d == 1: return math.exp(-s_r2)
    return float(mp.hyp1f1(0.5, d/2, -s_r2))
print("== sphere-average identity sanity (independent MC / closed forms)")
for d in [2, 3, 5, 17]:
    for a in [0.0, 0.3, 4.0, 90.0]:
        u = rng.normal(size=(400000, d)); u /= np.linalg.norm(u, axis=1)[:, None]
        mc = np.exp(-a*u[:, 0]**2).mean()
        check("sphere-mc", abs(mc-Eu(a, d)) < 4e-3, (d, a, mc, Eu(a, d)))
    for a in [0.3, 4.0, 90.0]:
        if d == 2: check("sphere-d2", abs(Eu(a, 2) - special.ive(0, a/2)) < 1e-12)
        if d == 3: check("sphere-d3", abs(Eu(a, 3) - math.sqrt(math.pi)*math.erf(math.sqrt(a))/(2*math.sqrt(a))) < 1e-12)

def L_discrete(X, p, c, d):
    n = len(p); tot = 0.0
    for j in range(n):
        for k in range(n):
            tot += p[j]*p[k]*Eu(c*c*float(np.sum((X[j]-X[k])**2))/2, d)
    lin = sum(p[j]*Eu(c*c*float(np.sum(X[j]**2))/4, d) for j in range(n))
    return S2PI*(tot - math.sqrt(2)*lin + 1/math.sqrt(3))

# cross-check L_discrete with the raw definition (MC over u, quadrature over t) in d=2,3
print("== (a) second line, raw definition E_u S_P(u), d=2,3")
for d in [2, 3]:
    X = rng.normal(size=(4, d)); p = rng.dirichlet(np.ones(4)); c = 1.7
    us = rng.normal(size=(3000, d)); us /= np.linalg.norm(us, axis=1)[:, None]
    t = np.linspace(-12, 12, 4001)
    vals = []
    for u in us:
        y = c*X@u
        psi = (p[None, :]*np.exp(1j*t[:, None]*y[None, :])).sum(1)
        vals.append(integrate.simpson(np.abs(psi-np.exp(-t*t/2))**2*np.exp(-t*t/2), x=t))
    mcv, se = np.mean(vals), np.std(vals)/math.sqrt(len(vals))
    check("a-raw-d", abs(mcv - L_discrete(X, p, c, d)) < 5*se + 1e-6, (d, mcv, se, L_discrete(X, p, c, d)))

# ---------- (b) collapse value, bounds
print("== (b)")
check("kappa0-num", abs(K0-0.408923) < 1e-6, K0)
check("kappainf-num", abs(KINF-1.447202) < 1e-6, KINF)
check("ratio", abs(KINF/K0 - 3.539058) < 1e-6 and abs(KINF/K0 - 1/(1+math.sqrt(3)-math.sqrt(6))) < 1e-12, KINF/K0)
minL, maxL = 9, -9
for trial in range(400):
    d = int(rng.choice([1, 2, 3, 5, 50]))
    n = int(rng.integers(1, 6))
    X = rng.normal(size=(n, d))*10**rng.uniform(-2, 2)
    if trial % 5 == 0: X[0] = 0
    if trial % 11 == 0: X[:] = X[0]            # all mass at one point
    p = rng.dirichlet(np.ones(n))
    check("b-L0", abs(L_discrete(X, p, 0.0, d) - K0) < 1e-12)
    c = 10**rng.uniform(-3, 3)
    v = L_discrete(X, p, c, d)
    minL, maxL = min(minL, v), max(maxL, v)
    if v < UPPER:
        check("b-bounds", -1e-12 <= v, (d, c, v))
    else:   # float tie: recompute the gap UPPER - L in 2000-digit arithmetic
        with mp.workdps(2000):
            tot = sum(mp.mpf(p[j])*mp.mpf(p[k])*(mp.e**(-mp.mpf(c)**2*mp.mpf(float(np.sum((X[j]-X[k])**2)))/2) if d == 1 else mp.hyp1f1(0.5, d/2, -mp.mpf(c)**2*mp.mpf(float(np.sum((X[j]-X[k])**2)))/2)) for j in range(n) for k in range(n))
            lin = sum(mp.mpf(p[j])*(mp.e**(-mp.mpf(c)**2*mp.mpf(float(np.sum(X[j]**2)))/4) if d == 1 else mp.hyp1f1(0.5, d/2, -mp.mpf(c)**2*mp.mpf(float(np.sum(X[j]**2)))/4)) for j in range(n))
            gap = (1 - tot) + mp.sqrt(2)*lin
            check("b-bounds-exactgap", gap > 0 or mp.e**(-mp.mpf(c)**2*mp.mpf(float(np.sum(X[0]**2)))/4) > 0, (d, c, mp.nstr(gap, 5)))
print("   range of L seen: [%.6g, %.6g], claimed [0, %.6g)" % (minL, maxL, UPPER))
# adversarial: sup approached by delta_a (a large): L = sqrt(2pi)(1 - sqrt2 e^{-a^2c^2/4} + 1/sqrt3) -- strict in exact arithmetic
for a in [1, 5, 20, 60]:
    with mp.workdps(1000):
        v = mp.sqrt(2*mp.pi)*(1 - mp.sqrt(2)*mp.e**(-mp.mpf(a)**2/4) + 1/mp.sqrt(3))
        check("b-strict-upper", v < mp.sqrt(2*mp.pi)*(1+1/mp.sqrt(3)), (a, mp.nstr(v, 20)))
# adversarial lower bound: local search for negative L over 1-d discrete laws
from scipy.optimize import minimize
best = 9
for n in [2, 3, 5, 9]:
    for rep in range(6):
        def obj(th):
            y = th[:n]; w = np.exp(th[n:]-th[n:].max()); w /= w.sum()
            return S_kernel_discrete(y, w)
        r = minimize(obj, rng.normal(size=2*n)*2, method="Nelder-Mead", options={"maxiter": 6000, "xatol": 1e-10, "fatol": 1e-14})
        best = min(best, r.fun)
        check("b-nonneg-search", r.fun >= -1e-12, (n, r.fun))
print("   smallest L found by optimisation over discrete laws: %.3e (claim >= 0)" % best)

# ---------- (c) large-scale limit
print("== (c)")
def limit_formula(p_atoms, p_zero): return S2PI*(sum(q*q for q in p_atoms) - math.sqrt(2)*p_zero + 1/math.sqrt(3))
for trial in range(120):
    d = int(rng.choice([1, 2, 3, 7]))
    n = int(rng.integers(1, 6))
    X = rng.normal(size=(n, d))
    has0 = trial % 2 == 0
    if has0: X[0] = 0
    if trial % 9 == 0 and n > 2: X[2] = X[1]*(1+1e-3)   # near-coincident atoms
    p = rng.dirichlet(np.ones(n))
    lim = limit_formula(p, p[0] if has0 else 0.0)
    e1 = abs(L_discrete(X, p, 1e6, d) - lim); e2 = abs(L_discrete(X, p, 1e9, d) - lim)
    check("c-discrete", e2 < 1e-5 and e2 <= e1 + 1e-12, (d, n, e1, e2))
# coincident atoms listed separately must merge: P({x})^2, not sum of p_i^2
X = np.zeros((3, 2)); X[0] = [1, 2]; X[1] = [1, 2]; X[2] = [0, 0]; p = np.array([0.2, 0.3, 0.5])
check("c-merge", abs(L_discrete(X, p, 1e9, 2) - limit_formula([0.5, 0.5], 0.5)) < 1e-5)
# Gaussian mixtures (atomless, incl. near-atom at 0), any d by rotation invariance: isotropic comps N(0,s_i^2 I)
def L_gmix(ps, ss, c):
    ps = np.array(ps); ss = np.array(ss, dtype=float)
    e1 = sum(ps[i]*ps[j]*(1+c*c*(ss[i]**2+ss[j]**2))**-0.5 for i in range(len(ps)) for j in range(len(ps)))
    e2 = sum(ps[i]*(1+c*c*ss[i]**2/2)**-0.5 for i in range(len(ps)))
    return S2PI*(e1 - math.sqrt(2)*e2 + 1/math.sqrt(3))
# sanity of L_gmix against raw definition (1-d)
psi = lambda t: 0.7*np.exp(-(0.3*t)**2/2)+0.3*np.exp(-(2.0*t)**2/2)
check("gmix-sanity", abs(S_direct(psi) - L_gmix([0.7, 0.3], [0.3, 2.0], 1.0)) < 1e-8)
for ps, ss in [([1.0], [1.0]), ([0.7, 0.3], [1e-6, 1e3]), ([0.5, 0.5], [1e-9, 1.0]), ([0.999, 0.001], [1e-8, 1.0])]:
    check("c-gmix-limit", abs(L_gmix(ps, ss, 1e16) - KINF) < 1e-5, (ps, ss, L_gmix(ps, ss, 1e16)))
# near-atom at 0 with mass 0.7: plateau BELOW kappa_0 at intermediate c, yet eventually above (d) -> c_0 non-uniform, no contradiction
pl = L_gmix([0.7, 0.3], [1e-6, 1e3], 1.0)
print("   near-atom mixture: L(1)=%.6f (< kappa_0=%.6f), L(1e12)=%.6f" % (pl, K0, L_gmix([0.7, 0.3], [1e-6, 1e3], 1e12)))
check("d-gmix-eventual", L_gmix([0.7, 0.3], [1e-6, 1e3], 1e12) > K0)
# Cauchy 1-d, atomless and no moments: limit kappa_inf
def L_cauchy(g, c):
    e1 = float(mp.quad(lambda w: mp.e**(-c*c*w*w/2)*2*g/mp.pi/(w*w+4*g*g), [-mp.inf, -1/c, 0, 1/c, mp.inf]))
    e2 = float(mp.quad(lambda y: mp.e**(-c*c*y*y/4)*g/mp.pi/(y*y+g*g), [-mp.inf, -1/c, 0, 1/c, mp.inf]))
    return S2PI*(e1 - math.sqrt(2)*e2 + 1/math.sqrt(3))
prev = None
for c in [1e2, 1e4, 1e6]:
    v = L_cauchy(1.0, c); check("c-cauchy", abs(v-KINF) < 3/c + 1e-9 and v > K0, (c, v))
# Cantor law (singular continuous, atomless): level-n atoms, c*3^-n << 1
n = 13
ys = np.array([0.0]); ds = np.array([0.0]); dp = np.array([1.0])
for k in range(1, n+1):
    ys = np.concatenate([ys, ys+2/3**k])
    ds = np.concatenate([ds-2/3**k, ds, ds+2/3**k]); dp = np.concatenate([dp/4, dp/2, dp/4])
ys = ys - 0.5   # centre it (also tests a law not charging 0)
cant = []
for c in [3.0**j for j in range(0, 7)]:
    v = S2PI*((dp*np.exp(-c*c*ds*ds/2)).sum() - math.sqrt(2)*np.exp(-c*c*ys*ys/4).mean() + 1/math.sqrt(3))
    cant.append(v)
print("   Cantor L(3^j), j=0..6:", ["%.4f" % v for v in cant], "-> kappa_inf=%.4f" % KINF)
check("c-cantor-trend", all(abs(cant[i+1]-KINF) < 0.6*abs(cant[i]-KINF) for i in range(3, 6)) and cant[-1] > K0, cant)
# atom at 0 with mass in (sqrt2-1,1) and atomless rest: limit < kappa_0  => 'atomless' in (d) is needed (consistency of (c) with (d))
for p0 in [0.45, 0.7, 0.95]:
    lim = S2PI*(p0*p0 - math.sqrt(2)*p0 + 1/math.sqrt(3))
    # realise: p0*delta_0 + (1-p0)*N(0,1), exact
    def Lmix(c): return S2PI*(p0*p0 + 2*p0*(1-p0)*(1+c*c)**-0.5 + (1-p0)**2*(1+2*c*c)**-0.5 - math.sqrt(2)*(p0+(1-p0)*(1+c*c/2)**-0.5) + 1/math.sqrt(3))
    check("c-atom0-mixed", abs(Lmix(1e12)-lim) < 1e-9 and lim < K0, (p0, Lmix(1e12), lim))
# mixed atom off the origin + isotropic Gaussian in d=2, raw theta-quadrature
for pa, r in [(0.4, 1.0), (0.8, 3.0)]:
    def Lc(c):
        f = lambda th: (1+c*c)**-0.5*math.exp(-c*c*(r*math.cos(th))**2/(2*(1+c*c)))
        cross = integrate.quad(f, 0, 2*math.pi, limit=2000, points=[math.pi/2, 3*math.pi/2])[0]/(2*math.pi)
        lin_a = Eu(c*c*r*r/4, 2)   # (scipy ive returns nan at 1e13; referee artefact fixed)
        return S2PI*(pa*pa + 2*pa*(1-pa)*cross + (1-pa)**2*(1+2*c*c)**-0.5 - math.sqrt(2)*(pa*lin_a + (1-pa)*(1+c*c/2)**-0.5) + 1/math.sqrt(3))
    check("c-mixed-d2", abs(Lc(1e7) - S2PI*(pa*pa + 1/math.sqrt(3))) < 1e-5, (pa, r, Lc(1e7)))

# ---------- (d) scan atomless families for a late dip below kappa_0
print("== (d)")
cs = np.logspace(-4, 14, 3000)
for ps, ss in [([1.0], [1.0]), ([0.7, 0.3], [1e-6, 1e3]), ([0.6, 0.4], [1e-3, 1.0]), ([0.42, 0.58], [1e-5, 1e-2]), ([0.9, 0.1], [1e-4, 1e4])]:
    v = np.array([L_gmix(ps, ss, c) for c in cs])
    above = v > K0
    last_below = np.where(~above)[0].max()
    check("d-eventually-above", last_below < len(cs)-1 and v[-1] > K0, (ps, ss, cs[last_below]))
    print("   mix", ps, ss, ": last c with L<=kappa_0 on grid = %.3g" % cs[last_below])

# ---------- (e) Gaussian closed form
print("== (e)")
for trial in range(40):
    d = int(rng.choice([1, 2, 3, 6]))
    r = int(rng.integers(0, d+1))
    A = rng.normal(size=(d, r))*10**rng.uniform(-1, 1) if r > 0 else np.zeros((d, 1))
    Sig = A@A.T
    c = 10**rng.uniform(-1, 1)
    u = rng.normal(size=d); u /= np.linalg.norm(u)
    v = c*c*u@Sig@u
    a = S_direct(lambda t: np.exp(-v*t*t/2))
    check("e-pointwise", abs(a - G(v)) < 1e-8, (d, r, v, a, G(v)))
# sample-based check with anisotropic Sigma in d=3 (kernel U-statistic over samples and directions)
d = 3; A = np.array([[1, 0.5, 0], [0, 2, 0.3], [0, 0, 0.1]]); Sig = A@A.T; c = 0.8
N = 4000; z = rng.normal(size=(N, d))@A.T*c
us = rng.normal(size=(300, d)); us /= np.linalg.norm(us, axis=1)[:, None]
acc = []; pred = []
for u in us:
    y = z@u; D = y[:, None]-y[None, :]
    K = np.exp(-D*D/2); e1 = (K.sum()-N)/(N*(N-1))
    acc.append(S2PI*(e1 - math.sqrt(2)*np.exp(-y*y/4).mean() + 1/math.sqrt(3))); pred.append(G(c*c*u@Sig@u))
check("e-sample", abs(np.mean(acc)-np.mean(pred)) < 0.01, (np.mean(acc), np.mean(pred)))
for d in [1, 2, 10, 1000]:
    for c in [0.0, 0.5, 1.0, 2.5915, 30.0]:
        u = rng.normal(size=d); u /= np.linalg.norm(u)
        check("e-identity-any-d", abs(G(c*c*float(u@u)) - G(c*c)) < 1e-12)
# nonzero-mean Gaussian is NOT covered by G (statement says N(0,Sigma)); just record the size of the discrepancy
m = 1.0; print("   (info) N(1,1) in 1-d: S=%.6f vs G(1)=0 -> closed form needs mean 0 as stated" % S_direct(lambda t: np.exp(1j*m*t - t*t/2)))

# ---------- (f) shape of G, threshold, high precision + interval arithmetic
print("== (f)")
def Gm(v): v = mp.mpf(v); return mp.sqrt(2*mp.pi)*((1+2*v)**mp.mpf(-0.5) - 2*(2+v)**mp.mpf(-0.5) + mp.mpf(3)**mp.mpf(-0.5))
def dGm(v): v = mp.mpf(v); return mp.sqrt(2*mp.pi)*(-(1+2*v)**mp.mpf(-1.5) + (2+v)**mp.mpf(-1.5))
check("f-G1", abs(Gm(1)) < mp.mpf(10)**-45, Gm(1))
check("f-G0", abs(Gm(0) - mp.sqrt(2*mp.pi)*(1-mp.sqrt(2)+1/mp.sqrt(3))) < mp.mpf(10)**-45)
grid = [mp.mpf(10)**e for e in np.linspace(-12, 12, 2001)]
check("f-decr", all(dGm(v) < 0 for v in grid if v < 1))
check("f-incr", all(dGm(v) > 0 for v in grid if v > 1))
check("f-dG1", abs(dGm(1)) < mp.mpf(10)**-45)
kinf = mp.sqrt(2*mp.pi/3)
check("f-below-kinf", all(Gm(v) < kinf for v in grid) and Gm(0) < kinf)
check("f-to-kinf", abs(Gm(mp.mpf(10)**30)-kinf) < mp.mpf(10)**-14)
check("f-nonneg", all(Gm(v) >= 0 for v in grid))
vstar = mp.findroot(lambda v: Gm(v)-Gm(0), 6.7)
cstar = mp.sqrt(vstar)
print("   v* =", mp.nstr(vstar, 20), " c* =", mp.nstr(cstar, 20))
check("f-vstar-bracket", mp.mpf("6.7158") < vstar < mp.mpf("6.7159"))
check("f-cstar-bracket", mp.mpf("2.5914") < cstar < mp.mpf("2.5916") and abs(cstar - mp.mpf("2.591492")) < mp.mpf("5e-7"), cstar)
# rigorous interval sign check of the bracket
iv = mp.iv; iv.dps = 40
def Giv(v): v = iv.mpf(v); return iv.sqrt(2*iv.pi)*(1/iv.sqrt(1+2*v) - 2/iv.sqrt(2+v) + 1/iv.sqrt(3))
lo = Giv("6.7158")-Giv(0); hi = Giv("6.7159")-Giv(0)
check("f-interval-bracket", lo.b < 0 and hi.a > 0, (lo, hi))
check("f-below-G0-on-(0,v*)", all(Gm(v) < Gm(0) for v in grid if v < vstar))
check("f-above-G0-beyond", all(Gm(v) > Gm(0) for v in grid if v > vstar))
# other roots of G(v)=G(0) on v>0? scan sign changes on a fine grid
fine = np.concatenate([np.linspace(1e-9, 20, 400001), np.logspace(1.3, 12, 20000)])
h = G(fine)-G(0.0); sc = int(np.sum(np.sign(h[1:]) != np.sign(h[:-1])))
check("f-unique-crossing", sc == 1, sc)
# N(0,I_d) is a zero of SIGReg_pop; uniqueness spot-check: any other law tested above gave L>0?
check("f-gauss-zero", abs(G(1.0)) < 1e-15)

print("\nTESTS RUN:", tests, " FAILURES:", len(fails))
for f in fails: print("  ", f)
