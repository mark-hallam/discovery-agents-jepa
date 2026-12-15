#!/usr/bin/env python3
# R1_check.py -- numerical test of the STATEMENT of R1 (population SIGReg on a k-dimensional subspace of R^d).
# Run: python3 -I R1_check.py      prints CHECK PASS and exits 0 iff every test passes.
import sys, math
import numpy as np
from scipy import integrate, special, optimize
import mpmath as mp

FAILS = []
def check(name, cond, info=""):
    print(("ok   " if cond else "FAIL ") + name + ("  " + info if info else ""))
    if not cond:
        FAILS.append(name)

SQ2PI = math.sqrt(2 * math.pi)
C3 = math.sqrt(2 * math.pi / 3)

# ---------- objects of the statement ----------
_VGRID = {}
def ell(x, k, d):
    """ell(x) = int_0^inf exp(-x y) y^(b-1) (1+y)^(-(a+b)) dy, a=(k-1)/2, b=(d-k)/2  (= Gamma(b) U(b,(3-k)/2,x)).
    Computed by the trapezoid rule after y = exp(v) (integrand analytic, doubly-exponentially small tails)."""
    a = (k - 1) / 2.0; b = (d - k) / 2.0
    hi = math.log(60.0 / x)
    lo = -90.0 / b
    n = int((hi - lo) / 0.04) + 2
    v = np.linspace(lo, hi, n)
    hstep = v[1] - v[0]
    ev = np.exp(v)
    f = np.exp(-x * ev + b * v - (a + b) * np.log1p(ev))
    return float(f.sum() * hstep)

def psi_star(s, k, d):
    s = abs(float(s))
    if s == 0.0:
        return 1.0
    return math.exp(-s * s / 2) * ell(s * s, k, d) / ell(s * s / 2, k, d)

def N_fun(s, k, d):   # N(s) = E[B^(-1/2) exp(-s^2/B)]
    return math.exp(-s * s) * ell(s * s, k, d) / special.beta(k / 2.0, (d - k) / 2.0)

def D_fun(s, k, d):   # D(s) = E[B^(-1/2) exp(-s^2/(2B))]
    return math.exp(-s * s / 2) * ell(s * s / 2, k, d) / special.beta(k / 2.0, (d - k) / 2.0)

PTS = [1e-6, 1e-4, 1e-2, 0.1, 0.5, 1, 2, 4, 8]
def quad0inf(f):
    tot = 0.0
    edges = [0.0] + PTS + [14.0]
    for lo, hi in zip(edges[:-1], edges[1:]):
        tot += integrate.quad(f, lo, hi, epsabs=1e-13, epsrel=1e-11, limit=200)[0]
    return tot

def S_star(k, d):
    return C3 - 2 * quad0inf(lambda s: N_fun(s, k, d) ** 2 / D_fun(s, k, d) if s > 0 else 0.0)

def beta_nodes(k, d, n=300):
    """Gauss-Jacobi nodes/weights for E f(B), B ~ Beta(k/2,(d-k)/2)."""
    b = (d - k) / 2.0
    x, w = special.roots_jacobi(n, b - 1, k / 2.0 - 1)
    return (1 + x) / 2, w / w.sum()

# direct population SIGReg (independent route: closed-form t-integral for each direction, then average over B)
def EB_inv_sqrt(c, k, d):
    """E (1 + c B)^(-1/2), B ~ Beta(k/2,(d-k)/2)  =  2F1(1/2, k/2; d/2; -c)."""
    return special.hyp2f1(0.5, k / 2.0, d / 2.0, -np.asarray(c, float))

def sigreg_mixture_direct(p, tau, k, d):
    """mu = sum_j p_j N(0, tau_j P_V). For a direction u with B=|P_V u|^2 the t-integral is elementary:
    S(u) = sum_ij p_i p_j sqrt(2pi/(1+B(tau_i+tau_j))) - 2 sum_j p_j sqrt(2pi/(2+B tau_j)) + sqrt(2pi/3);
    the average over u (B ~ Beta) is then a Gauss hypergeometric function."""
    p = np.asarray(p, float); tau = np.asarray(tau, float)
    T = tau[:, None] + tau[None, :]
    PP = p[:, None] * p[None, :]
    t1 = (PP * SQ2PI * EB_inv_sqrt(T, k, d)).sum()
    t2 = (p * SQ2PI / math.sqrt(2) * EB_inv_sqrt(tau / 2, k, d)).sum()
    return float(t1 - 2 * t2 + C3)

def excess_radial(psi_mu, k, d):
    return 2 * quad0inf(lambda s: D_fun(s, k, d) * abs(psi_mu(s) - psi_star(s, k, d)) ** 2 if s > 0 else 0.0)

rng = np.random.default_rng(12345)

# ---------- Test 0: the building blocks against independent definitions ----------
for (k, d, s) in [(1, 2, 0.7), (2, 3, 1.3), (3, 4, 0.2), (4, 9, 0.9), (1, 6, 2.0), (5, 6, 0.05)]:
    b = (d - k) / 2.0
    # direct Beta expectation with mpmath (handles endpoint singularities)
    dens = lambda Bv: Bv ** (mp.mpf(k) / 2 - 1) * (1 - Bv) ** (b - 1) / mp.beta(mp.mpf(k) / 2, b)
    Nd = mp.quad(lambda Bv: Bv ** -0.5 * mp.exp(-s * s / Bv) * dens(Bv), [0, 0.5, 1])
    Dd = mp.quad(lambda Bv: Bv ** -0.5 * mp.exp(-s * s / (2 * Bv)) * dens(Bv), [0, 0.5, 1])
    check("T0 N,D,psi* vs direct Beta expectation k=%d d=%d" % (k, d),
          abs(N_fun(s, k, d) - Nd) < 1e-8 and abs(D_fun(s, k, d) - Dd) < 1e-8 and abs(psi_star(s, k, d) - Nd / Dd) < 1e-8)
    Ud = mp.exp(-s * s / 2) * mp.hyperu(b, mp.mpf(3 - k) / 2, s * s) / mp.hyperu(b, mp.mpf(3 - k) / 2, s * s / 2)
    check("T0 Tricomi-U form of psi* k=%d d=%d" % (k, d), abs(psi_star(s, k, d) - Ud) < 1e-9)

# one-direction closed form against brute-force t-integration, and Monte Carlo over directions in R^d
k, d = 2, 5
p = np.array([0.3, 0.7]); tau = np.array([0.5, 4.0])
Q, _ = np.linalg.qr(rng.standard_normal((d, d))); Vb = Q[:, :k]          # random k-dim subspace V
U = rng.standard_normal((400000, d)); U /= np.linalg.norm(U, axis=1)[:, None]
Bs = ((U @ Vb) ** 2).sum(1)
def S_of_B(Bv):
    T = tau[:, None] + tau[None, :]; PP = p[:, None] * p[None, :]
    return (PP * SQ2PI / np.sqrt(1 + Bv * T)).sum() - 2 * (p * SQ2PI / np.sqrt(2 + Bv * tau)).sum() + C3
B0 = 0.37
brute = integrate.quad(lambda t: (p @ np.exp(-tau * B0 * t * t / 2) - math.exp(-t * t / 2)) ** 2 * math.exp(-t * t / 2), -np.inf, np.inf)[0]
check("T0 S(u) closed form vs brute t-integral", abs(brute - S_of_B(B0)) < 1e-9)
mc = np.mean([S_of_B(bv) for bv in Bs[:40000]])
dq = sigreg_mixture_direct(p, tau, k, d)
Bq, wq = beta_nodes(k, d)
check("T0 2F1 direction average vs Gauss-Jacobi quadrature over B", abs(dq - float((wq * np.array([S_of_B(bv) for bv in Bq])).sum())) < 1e-10)
check("T0 direction average: Monte Carlo over the sphere vs closed form", abs(mc - dq) < 2e-3, "%.5f vs %.5f" % (mc, dq))

# ---------- Test 1: part (i), the exact identity  SIGReg(mu) = S* + excess(mu) ----------
CASES = [(1, 2), (1, 3), (2, 3), (2, 4), (3, 4), (3, 7), (4, 8), (5, 10), (9, 10), (2, 30)]
SSTAR = {}
for (k, d) in CASES:
    SSTAR[(k, d)] = S_star(k, d)
    for trial in range(3):
        m = int(rng.integers(1, 4))
        p = rng.dirichlet(np.ones(m)); tau = np.exp(rng.uniform(-2, 3, size=m))
        direct = sigreg_mixture_direct(p, tau, k, d)
        ex = excess_radial(lambda s: float(p @ np.exp(-tau * s * s / 2)), k, d)
        check("T1 identity (Gaussian scale mixture) k=%d d=%d" % (k, d),
              abs(direct - (SSTAR[(k, d)] + ex)) < 2e-7 and direct > SSTAR[(k, d)],
              "direct=%.9f S*+excess=%.9f" % (direct, SSTAR[(k, d)] + ex))
# non-radial, non-symmetric laws for k=1: point mass at a (psi = exp(i a s)) and two-point law
for d in (2, 3, 6):
    k = 1
    B, w = beta_nodes(k, d)
    for a in (0.0, 0.8, 2.5):
        # delta_a: |psi_u|=1 ; S(u) = sqrt(2pi) - 2 sqrt(pi) exp(-B a^2/4) + sqrt(2pi/3)
        direct = float((w * (SQ2PI - 2 * math.sqrt(math.pi) * np.exp(-B * a * a / 4) + C3)).sum())
        # E_v over v=+-1 gives the same value for both signs: |e^{ias}-psi*|^2 integrated over all real s
        ex = 2 * quad0inf(lambda s: D_fun(s, k, d) * abs(complex(math.cos(a * s), math.sin(a * s)) - psi_star(s, k, d)) ** 2 if s > 0 else 0.0)
        check("T1 identity (point mass at %.1f) k=1 d=%d" % (a, d), abs(direct - (SSTAR.setdefault((1, d), S_star(1, d)) + ex)) < 2e-7,
              "direct=%.9f" % direct)
        # symmetric two-point law at +-a: psi = cos(a s); |psi_u|^2 = (1+cos(2 a t sqrtB))/2
        direct2 = float((w * (SQ2PI * (1 + np.exp(-2 * B * a * a)) / 2 - 2 * math.sqrt(math.pi) * np.exp(-B * a * a / 4) + C3)).sum())
        ex2 = excess_radial(lambda s: math.cos(a * s), k, d)
        check("T1 identity (two-point +-%.1f) k=1 d=%d" % (a, d), abs(direct2 - (SSTAR[(1, d)] + ex2)) < 2e-7)

# ---------- Test 2: the floor. No law tested goes below S*; optimised mixtures approach it; best Gaussian is strictly above ----------
for (k, d) in [(1, 2), (2, 3), (2, 4), (3, 4), (4, 8), (5, 10), (9, 10)]:
    Sst = SSTAR[(k, d)]
    def obj(theta, m):
        p = np.exp(theta[:m] - theta[:m].max()); p /= p.sum(); tau = np.exp(np.clip(theta[m:], -20, 20))
        return sigreg_mixture_direct(p, tau, k, d)
    g = optimize.minimize_scalar(lambda x: obj(np.array([0.0, x]), 1), bounds=(-3, 8), method="bounded", options=dict(xatol=1e-10))
    best_gauss = g.fun
    m = 6
    th0 = np.concatenate([np.zeros(m), g.x + np.linspace(-1.0, 4.0, m)])
    r = optimize.minimize(obj, th0, args=(m,), method="L-BFGS-B", options=dict(maxiter=400))
    check("T2 floor k=%d d=%d: S* < optimised 6-component mixture < best Gaussian" % (k, d),
          Sst - 1e-9 < r.fun < best_gauss - 1e-6 and best_gauss > Sst * 1.01 and (r.fun - Sst) < 0.35 * (best_gauss - Sst),
          "S*=%.7f mix=%.7f bestGauss=%.7f (lambda=%.4f)" % (Sst, r.fun, best_gauss, math.exp(g.x)))
    worst = min(obj(np.concatenate([rng.normal(size=4), rng.uniform(-4, 6, size=4)]), 4) for _ in range(200))
    check("T2 200 random mixtures never below S* k=%d d=%d" % (k, d), worst >= Sst - 1e-9)

# ---------- Test 3: part (ii), psi* is a Gaussian variance mixture with variances >= 1:
# phi(x) = exp(x/2) psi*(sqrt x) = ell(x)/ell(x/2) must be completely monotone with phi(0+)=1 ----------
mp.mp.dps = 40
def ell_mp(x, k, d):
    a = mp.mpf(k - 1) / 2; b = mp.mpf(d - k) / 2
    return mp.gamma(b) * x ** a * mp.hyperu(a + b, 1 + a, x)
for (k, d) in [(1, 2), (2, 3), (3, 4), (2, 6), (4, 6)]:
    phi = lambda x: ell_mp(x, k, d) / ell_mp(x / 2, k, d)
    ok = True
    for x0 in (mp.mpf("0.05"), mp.mpf("0.6"), mp.mpf(3)):
        hstep = x0 / 8
        vals = [phi(x0 + j * hstep) for j in range(8)]
        for n in range(8):   # n-th forward difference has sign (-1)^n for a completely monotone function
            dn = sum((-1) ** (n - j) * mp.binomial(n, j) * vals[j] for j in range(n + 1))
            if (-1) ** n * dn <= 0:
                ok = False
    check("T3 complete monotonicity (finite differences up to order 7) k=%d d=%d" % (k, d), ok)
    check("T3 phi(0+)=1 and phi<=1 k=%d d=%d" % (k, d), 0 < 1 - phi(mp.mpf("1e-30")) < (0.05 if k == 1 else 1e-6) and phi(mp.mpf(1)) < 1)
# positivity of the density for k=1 (inverse cosine transform of psi*), d=2,3
for d in (2, 3):
    ok = True
    for xval in (0.0, 0.5, 1.0, 2.0, 3.5):
        dens = (1 / math.pi) * sum(integrate.quad(lambda s: psi_star(s, 1, d) * math.cos(s * xval), lo, hi, limit=200)[0]
                                   for lo, hi in zip([0, 1e-4, 1e-2, 0.3, 2, 5], [1e-4, 1e-2, 0.3, 2, 5, 12]))
        ok = ok and dens > 0
    check("T3 density of mu* positive at sample points k=1 d=%d" % d, ok)

# ---------- Test 4: part (iii) ----------
# not Gaussian: psi*(s) exp(s^2/2) decreases from 1 to a positive limit 2^(-(d-k)/2)
for (k, d) in [(1, 2), (2, 3), (3, 6), (5, 10)]:
    q = lambda s: float(ell_mp(mp.mpf(s) ** 2, k, d) / ell_mp(mp.mpf(s) ** 2 / 2, k, d))
    lim = 2 ** (-(d - k) / 2.0)
    check("T4 non-Gaussian: q(s)=psi* e^{s^2/2} strictly between its limit and 1 k=%d d=%d" % (k, d),
          1 > q(0.5) > q(2.0) > q(40.0) > lim and abs(q(40.0) - lim) < 0.02 * lim)
# second moments: per-coordinate variance (d-3)/(k-3) for k>=4, infinite for k<=3<d... (k<d)
for (k, d) in [(4, 5), (4, 8), (5, 10), (7, 9), (10, 40)]:
    t = mp.mpf("1e-5")
    psi = mp.e ** (-t * t / 2) * ell_mp(t * t, k, d) / ell_mp(t * t / 2, k, d)
    var = 2 * (1 - psi) / t ** 2
    target = mp.mpf(d - 3) / (k - 3)
    check("T4 variance (d-3)/(k-3) k=%d d=%d" % (k, d), abs(var - target) < 2e-3 * target, "%s vs %s" % (mp.nstr(var, 8), mp.nstr(target, 8)))
    check("T4 variance exceeds d/k k=%d d=%d" % (k, d), target > mp.mpf(d) / k)
for (k, d) in [(1, 2), (1, 5), (2, 3), (2, 7), (3, 4), (3, 9)]:
    vs = []
    for t in (mp.mpf("1e-2"), mp.mpf("1e-4"), mp.mpf("1e-8"), mp.mpf("1e-16")):
        psi = mp.e ** (-t * t / 2) * ell_mp(t * t, k, d) / ell_mp(t * t / 2, k, d)
        vs.append(2 * (1 - psi) / t ** 2)
    check("T4 infinite second moment (2(1-psi*(t))/t^2 diverges) k=%d d=%d" % (k, d), vs[0] < vs[1] < vs[2] < vs[3] and vs[3] > 3 * vs[0], ' '.join(mp.nstr(v, 6) for v in vs))

# ---------- Test 5: part (iv), affine subspaces: Gaussians N(m, lam P_V) with m orthogonal to V ----------
for (k, d) in [(1, 3), (2, 4), (3, 4)]:
    g = rng.standard_normal((200000, d)); u = g / np.linalg.norm(g, axis=1)[:, None]
    Bv = (u[:, :k] ** 2).sum(1)
    for lam in (0.5, 1.0, d / k, 3.0 * d / k):
        for mnorm in (0.0, 0.7, 3.0):
            um = u[:, k] * mnorm      # m = mnorm * e_{k+1}, orthogonal to V = span(e_1..e_k)
            S = SQ2PI / np.sqrt(1 + 2 * lam * Bv) - 2 * SQ2PI / np.sqrt(2 + lam * Bv) * np.exp(-um ** 2 / (2 * (2 + lam * Bv))) + C3
            check("T5 affine lower bound k=%d d=%d lam=%.2f |m|=%.1f" % (k, d, lam, mnorm),
                  S.mean() - 4 * S.std() / math.sqrt(len(S)) > SSTAR[(k, d)], "%.5f > %.5f" % (S.mean(), SSTAR[(k, d)]))

# ---------- Test 6: edge case k=d: psi* is the N(0,I) characteristic function and S*=0 ----------
check("T6 k=d edge case", abs((C3 - 2 * integrate.quad(lambda s: math.exp(-1.5 * s * s), 0, np.inf)[0])) < 1e-12)

print("S* table (k,d): " + ", ".join("(%d,%d): %.6f" % (k, d, v) for (k, d), v in sorted(SSTAR.items())))
if FAILS:
    print("CHECK FAIL", FAILS)
    sys.exit(1)
print("CHECK PASS")
sys.exit(0)
