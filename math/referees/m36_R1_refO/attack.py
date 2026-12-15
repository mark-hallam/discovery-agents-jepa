"""Independent attack on m36/R1, written from SETTING + STATEMENT only.
Run: python3 -I attack.py
"""
import numpy as np, mpmath as mp
from scipy import integrate, stats, optimize, special
rng = np.random.default_rng(12345)
mp.mp.dps = 40
fails = []; ntests = 0
def check(cond, msg):
    global ntests
    ntests += 1
    if not cond:
        fails.append(msg); print("FAIL:", msg)

# ---- F as stated -------------------------------------------------------
def F_mp(s):
    s = mp.mpf(s)
    return mp.sqrt(2*mp.pi)*((1+mp.e**(-2*s**2/(3-2*s**2)))/(2*mp.sqrt(3-2*s**2))
            - 2*mp.e**(-s**2/(2*(3-s**2)))/mp.sqrt(3-s**2) + 1/mp.sqrt(3))
def F_np(s):
    s = np.asarray(s, float)
    return np.sqrt(2*np.pi)*((1+np.exp(-2*s**2/(3-2*s**2)))/(2*np.sqrt(3-2*s**2))
            - 2*np.exp(-s**2/(2*(3-s**2)))/np.sqrt(3-s**2) + 1/np.sqrt(3))

# ---- S_Z(u) computed directly from the mixture characteristic function --
def S_direct(means, cov, u):
    """Z = 1/2 N(means[0],cov) + 1/2 N(means[1],cov). Integrate over R numerically."""
    m = [float(u @ mm) for mm in means]; v = float(u @ cov @ u)
    f = lambda t: abs(0.5*sum(np.exp(1j*t*mi) for mi in m)*np.exp(-v*t*t/2) - np.exp(-t*t/2))**2*np.exp(-t*t/2)
    val, err = integrate.quad(f, -np.inf, np.inf, epsabs=1e-14, epsrel=1e-12, limit=400)
    return val

def whiten(mu0, delta, Sw):
    Sig = Sw + np.outer(delta, delta)
    w, V = np.linalg.eigh(Sig); Sih = V @ np.diag(w**-0.5) @ V.T
    means = [Sih @ (delta), Sih @ (-delta)]   # mu0 cancels
    cov = Sih @ Sw @ Sih
    a = np.sqrt(delta @ np.linalg.solve(Sig, delta))
    return means, cov, a, Sih, Sig

def rand_inst(d, scale=1.0, cond=1.0):
    mu0 = rng.normal(size=d)*3
    delta = rng.normal(size=d)*scale
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    ev = np.exp(rng.uniform(0, np.log(cond), size=d)) if cond > 1 else rng.uniform(0.3, 2, size=d)
    Sw = Q @ np.diag(ev) @ Q.T
    return mu0, delta, Sw

# (B) per-direction closed form
print("== (B) per-direction closed form")
maxerr = 0
for trial in range(60):
    d = int(rng.choice([1, 2, 3, 5, 10]))
    sc = float(rng.choice([0.01, 0.3, 1, 3, 30]))
    cond = float(rng.choice([1.0, 1e3, 1e6]))
    mu0, delta, Sw = rand_inst(d, sc, cond)
    means, cov, a, Sih, Sig = whiten(mu0, delta, Sw)
    m = Sih @ delta / a
    for k in range(3):
        u = rng.normal(size=d); u /= np.linalg.norm(u)
        if k == 0: u = m.copy()
        e = abs(S_direct(means, cov, u) - F_np(a*(u @ m)))
        maxerr = max(maxerr, e)
check(maxerr < 1e-9, f"(B) per-direction max err {maxerr}")
print("  max abs err", maxerr)
# a = 0 case
mu0, delta, Sw = np.zeros(3), np.zeros(3), np.diag([1., 2., 5.])
Sih = np.diag([1, 2**-.5, 5**-.5])
check(abs(S_direct([np.zeros(3)]*2, Sih@Sw@Sih, np.array([0, 1., 0]))) < 1e-14, "(B) a=0 gives S=0")

# (C) accuracy: closed form vs brute-force optimisation over (w,b)
print("== (C) probe accuracy")
def acc_wb(w, b, mu0, delta, Sw):
    s = np.sqrt(w @ Sw @ w)
    if s == 0:
        return 0.5  # sgn(b) constant -> 1/2
    p_plus = stats.norm.sf(-(w @ (mu0+delta)+b)/s)      # P(<w,z>+b >= 0 | y=+1) (boundary measure zero)
    p_minus = stats.norm.cdf(-(w @ (mu0-delta)+b)/s)    # P(<w,z>+b < 0 | y=-1)
    return 0.5*(p_plus+p_minus)
worst = 0
for trial in range(40):
    d = int(rng.choice([1, 2, 4, 8]))
    mu0, delta, Sw = rand_inst(d, float(rng.choice([0.1, 1, 3])))
    _, _, a, _, _ = whiten(mu0, delta, Sw)
    claim = stats.norm.cdf(a/np.sqrt(1-a*a))
    wopt = np.linalg.solve(Sw, delta); bopt = -wopt @ mu0
    check(abs(acc_wb(wopt, bopt, mu0, delta, Sw)-claim) < 1e-12, "(C) LDA attains claim")
    best = 0
    for r in range(30):
        x0 = rng.normal(size=d+1)
        res = optimize.minimize(lambda x: -acc_wb(x[:d], x[d], mu0, delta, Sw), x0, method="Nelder-Mead",
                                options=dict(xatol=1e-10, fatol=1e-14, maxiter=4000))
        best = max(best, -res.fun)
    worst = max(worst, best-claim)
check(worst < 1e-9, f"(C) optimiser beat claimed sup by {worst}")
print("  max(optimised - claimed) =", worst)
# Monte Carlo sanity for one instance
mu0, delta, Sw = rand_inst(3, 1.0); _, _, a, _, _ = whiten(mu0, delta, Sw)
N = 400000; y = rng.choice([-1, 1], N); L = np.linalg.cholesky(Sw)
z = mu0 + y[:, None]*delta + rng.normal(size=(N, 3)) @ L.T
wopt = np.linalg.solve(Sw, delta)
mc = np.mean(np.where(z @ wopt - wopt @ mu0 >= 0, 1, -1) == y)
check(abs(mc-stats.norm.cdf(a/np.sqrt(1-a*a))) < 4e-3, "(C) MC")
print("  MC acc", mc, "claim", stats.norm.cdf(a/np.sqrt(1-a*a)))
# a in [0,1)
check(all(whiten(*rand_inst(4, 100.0))[2] < 1 for _ in range(50)), "a<1")

# (A) affine invariance of W (Monte Carlo over sphere with exact S per direction) and acc
print("== (A) affine invariance")
def G_mc_from_direct(means, cov, d, n=200):
    us = rng.normal(size=(n, d)); us /= np.linalg.norm(us, axis=1)[:, None]
    return us, np.array([S_direct(means, cov, u) for u in us])
def whiten_general(means_raw, cov_raw):
    mu = 0.5*(means_raw[0]+means_raw[1]); D = 0.5*(means_raw[0]-means_raw[1])
    Sig = cov_raw + np.outer(D, D)
    w, V = np.linalg.eigh(Sig); Sih = V @ np.diag(w**-0.5) @ V.T
    return [Sih @ (mm-mu) for mm in means_raw], Sih @ cov_raw @ Sih
for trial in range(5):
    d = int(rng.choice([1, 2, 3]))
    mu0, delta, Sw = rand_inst(d, 1.0)
    A = rng.normal(size=(d, d)); b = rng.normal(size=d)
    m1, c1 = whiten_general([mu0+delta, mu0-delta], Sw)
    m2, c2 = whiten_general([A@(mu0+delta)+b, A@(mu0-delta)+b], A@Sw@A.T)
    us = rng.normal(size=(20, d)); us /= np.linalg.norm(us, axis=1)[:, None]
    # per-direction values differ by a rotation, so compare sorted S over the orbit: use exact G
    _, _, a1, _, _ = whiten(mu0, delta, Sw)
    _, _, a2, _, _ = whiten(A@mu0+b, A@delta, A@Sw@A.T)
    check(abs(a1-a2) < 1e-10, "(A) a invariant")
    # direct check: there is an orthogonal O with O*whitened1 = whitened2
    Sig1 = Sw+np.outer(delta, delta); Sig2 = A@Sig1@A.T
    def isqrt(S):
        w, V = np.linalg.eigh(S); return V@np.diag(w**-.5)@V.T
    def sqrtm(S):
        w, V = np.linalg.eigh(S); return V@np.diag(w**.5)@V.T
    O = isqrt(Sig2)@A@sqrtm(Sig1)
    check(np.allclose(O@O.T, np.eye(d), atol=1e-9), "(A) whitening differs by orthogonal map")

# (D)/(E): G_d by 1-D quadrature
def G_d(a, d, dps=30):
    a = mp.mpf(a)
    if d == 1: return F_mp(a)
    k = mp.mpf(d-3)/2
    norm = mp.beta(mp.mpf(1)/2, mp.mpf(d-1)/2)
    # density of u1: (1-x^2)^k / B(1/2,(d-1)/2)
    with mp.workdps(dps):
        return 2*mp.quad(lambda x: F_mp(a*x)*(1-x*x)**k, [0, mp.mpf(1)/mp.sqrt(d), 1])/norm

print("== (B) sphere average vs G_d (MC over directions, exact S per direction)")
for d in [2, 3, 6]:
    mu0, delta, Sw = rand_inst(d, 2.0)
    means, cov, a, Sih, Sig = whiten(mu0, delta, Sw)
    m = Sih@delta/a
    us = rng.normal(size=(20000, d)); us /= np.linalg.norm(us, axis=1)[:, None]
    vals = F_np(a*(us@m))   # per-direction checked above
    g = float(G_d(a, d)); se = vals.std()/np.sqrt(len(vals))
    check(abs(vals.mean()-g) < 5*se+1e-12, f"(B) G_d d={d}")
    print(f"  d={d} a={a:.4f}: MC {vals.mean():.6g} +- {se:.1g}, G_d {g:.6g}")

print("== (D) monotonicity of F on [0,1] and F(1)")
F1_claim = mp.sqrt(2*mp.pi)*((1+mp.e**-2)/2 - mp.sqrt(2)*mp.e**(-0.25) + 1/mp.sqrt(3))
print("  F(1) =", mp.nstr(F_mp(1), 15), " stated closed form", mp.nstr(F1_claim, 15))
check(abs(F_mp(1)-F1_claim) < mp.mpf(10)**-30 and abs(F_mp(1)-mp.mpf("0.109357")) < 1e-6, "F(1)")
check(F_mp(0) == 0 or abs(F_mp(0)) < mp.mpf(10)**-35, "F(0)=0")
Fd = lambda s: mp.diff(F_mp, s)
grid = [mp.mpf(i)/2000 for i in range(1, 2001)]
neg = [s for s in grid if Fd(s) <= 0]
check(not neg, f"F' <= 0 at {neg[:5]}")
print("  min F'(s)/s^7 on grid:", mp.nstr(min(Fd(s)/s**7 for s in grid), 8))
# monotone also for |s| (evenness)
check(all(abs(F_mp(s)-F_mp(-s)) < mp.mpf(10)**-35 for s in grid[::50]), "F even")
# G_d monotone in a for several d
for d in [1, 2, 3, 5, 20]:
    gs = [G_d(mp.mpf(i)/40, d, 25) for i in range(0, 41)]
    check(all(gs[i] < gs[i+1] for i in range(40)), f"G_{d} increasing")
# rank-reversal on random encoder pairs, d fixed
for trial in range(200):
    d = int(rng.choice([1, 2, 4]))
    i1 = rand_inst(d, float(rng.choice([0.05, 0.5, 2]))); i2 = rand_inst(d, float(rng.choice([0.05, 0.5, 2])))
    a1 = whiten(*i1)[2]; a2 = whiten(*i2)[2]
    W1, W2 = G_d(a1, d, 20), G_d(a2, d, 20)
    A1, A2 = stats.norm.cdf(a1/np.sqrt(1-a1**2)), stats.norm.cdf(a2/np.sqrt(1-a2**2))
    if abs(a1-a2) > 1e-6:
        check((W1 < W2) == (A1 < A2), "rank reversal pair")
# d=1 directly: u=+-1
mu0, delta, Sw = 0.7, 0.9, 0.4
Sig = Sw+delta**2; a = delta/np.sqrt(Sig)
s1 = S_direct([np.array([delta/np.sqrt(Sig)]), np.array([-delta/np.sqrt(Sig)])], np.array([[Sw/Sig]]), np.array([1.]))
check(abs(s1-float(F_mp(a))) < 1e-11, "d=1 direct")

print("== (E) dimension law")
c8 = mp.limit(lambda s: F_mp(s)/s**8, 0) if False else None
# series of F at 0 via Taylor
with mp.workdps(60):
    tay = mp.taylor(F_mp, 0, 10)
print("  Taylor coeffs of F at 0 (orders 0..10):", [mp.nstr(c, 6) for c in tay])
claim_c = mp.mpf(35)/3888*mp.sqrt(2*mp.pi/3)
check(all(abs(tay[k]) < mp.mpf(10)**-25 for k in range(8)), "F = O(s^8)")
check(abs(tay[8]-claim_c) < mp.mpf(10)**-20, f"s^8 coeff {tay[8]} vs {claim_c}")
lim_claim = mp.mpf(1225)/1296*mp.sqrt(2*mp.pi/3)
print("  claimed limit const", mp.nstr(lim_claim, 10))
for a in [mp.mpf("0.3"), mp.mpf(1)]:
    for d in [10, 100, 1000, 10000, 100000]:
        v = G_d(a, d, 40)*mp.mpf(d)**4/a**8
        print(f"   a={a} d={d}: d^4 G_d / a^8 = {mp.nstr(v, 10)}")
    check(abs(v-lim_claim)/lim_claim < 1e-3, f"dimension law a={a}")
# exact E u1^8 check
d = 50
Eu8 = 2*mp.quad(lambda x: x**8*(1-x*x)**(mp.mpf(d-3)/2), [0, 1])/mp.beta(0.5, (d-1)/2)
check(abs(Eu8-mp.mpf(105)/(d*(d+2)*(d+4)*(d+6))) < 1e-25, "E u1^8")

print(f"\nTESTS RUN: {ntests}, FAILURES: {len(fails)}")
for f in fails: print("  ", f)
