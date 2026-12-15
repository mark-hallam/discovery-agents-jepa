#!/usr/bin/env python3
"""Numerical test of R1: exact floor and exact (non-Gaussian) minimiser of population SIGReg
over all probability laws supported on a k-dimensional linear subspace of R^d.
Run: python3 -I R1_check.py   (prints CHECK PASS and exits 0 on success)."""
import sys, math
import numpy as np
import mpmath as mp
from scipy import special, optimize, integrate

FAILS = []
def check(cond, msg):
    if not cond:
        FAILS.append(msg); print("FAIL:", msg)

SQ2PI = math.sqrt(2 * math.pi)
C3 = math.sqrt(2 * math.pi / 3)

# ---------- quadrature helpers ----------
def gl(n, lo, hi):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (hi - lo) * x + 0.5 * (hi + lo), 0.5 * (hi - lo) * w

T_POS, W_POS = gl(240, 0.0, 12.0)          # t in (0,12); exp(-t^2/2) is < 1e-31 beyond
TH, WTH = gl(240, 0.0, math.pi / 2)        # r = sin(theta)

def radius_weights(d, k):
    """nodes r_j in (0,1) and probabilities p_j with sum_j p_j f(r_j) ~ E f(|P_V u|),
    using r^2 ~ Beta(k/2,(d-k)/2), i.e. density ∝ sin^(k-1) cos^(d-k-1) in theta."""
    dens = np.sin(TH) ** (k - 1) * np.cos(TH) ** (d - k - 1)
    p = WTH * dens * 2.0 / special.beta(k / 2, (d - k) / 2)
    return np.sin(TH), p

def sigreg_from_cf(cf, d, k):
    """DIRECT definition for a law on V whose cf along a ray is tau -> cf(tau), tau real (signed):
    E_r int_R |cf(r t) - exp(-t^2/2)|^2 exp(-t^2/2) dt.  (For k = 1 this covers every law on V;
    for k >= 2 it covers radial laws.)  Independent of the N, D algebra of the proof."""
    r, p = radius_weights(d, k)
    tot = 0.0
    for sgn in (1.0, -1.0):
        tau = sgn * np.outer(r, T_POS)
        g = np.exp(-T_POS ** 2 / 2)[None, :]
        tot += p @ ((np.abs(cf(tau) - g) ** 2 * g) @ W_POS)
    return tot

# ---------- objects of the statement ----------
V_NODES = np.arange(-85.0, 50.0 + 1e-9, 0.25)     # trapezoid rule in v = log y (spectrally accurate)

def N_exact(s, d, k):
    """N(s) = E[B^(-1/2) exp(-s^2/B)], B ~ Beta(a,b), a = k/2, b = (d-k)/2, s > 0.
    Computed from N(s) = e^{-s^2}/B(a,b) * int_0^inf e^{-s^2 y} y^{b-1} (1+y)^{-(a+b-1/2)} dy
    (substitution B = 1/(1+y)), which equals Gamma(d/2)/Gamma(k/2) e^{-s^2} U(b, 3/2-a, s^2)."""
    a, b = k / 2, (d - k) / 2
    s = np.asarray(s, float)
    x = (s * s).reshape(-1)
    logw = b * V_NODES - (a + b - 0.5) * np.logaddexp(0.0, V_NODES)
    ev = np.exp(V_NODES)
    out = np.empty_like(x)
    for i in range(0, len(x), 20000):
        xx = x[i:i + 20000, None]
        out[i:i + 20000] = 0.25 * np.exp(logw[None, :] - xx * ev[None, :]).sum(axis=1)
    out *= np.exp(-x) / special.beta(a, b)
    return out.reshape(s.shape)

def N_hyperu(s, d, k):
    a, b = k / 2, (d - k) / 2
    return math.exp(special.gammaln(a + b) - special.gammaln(a) - s * s) * special.hyperu(b, 1.5 - a, s * s)

_PSI_CACHE = {}
def psi_star(s, d, k):
    s = np.abs(np.asarray(s, float))
    key = (d, k, s.shape, float(s.sum()))
    if key in _PSI_CACHE:
        return _PSI_CACHE[key]
    out = np.ones_like(s)
    m = s > 1e-10
    out[m] = N_exact(s[m], d, k) / N_exact(s[m] / math.sqrt(2), d, k)
    if s.size > 10000:
        _PSI_CACHE[key] = out
    return out

def floor_m(d, k):
    f = lambda s: float(N_exact(np.array([s]), d, k)[0] ** 2 / N_exact(np.array([s / math.sqrt(2)]), d, k)[0])
    v = integrate.quad(f, 0, 12, points=[0.05, 0.25, 1, 3], limit=400, epsabs=1e-13, epsrel=1e-12)[0]
    return C3 - 2 * v

def gauss_iso(lam, d, k):
    a, b = k / 2, (d - k) / 2
    return SQ2PI * (special.hyp2f1(0.5, a, a + b, -2 * lam) - math.sqrt(2) * special.hyp2f1(0.5, a, a + b, -lam / 2) + 1 / math.sqrt(3))

def h(v):   # S(u) for a centred Gaussian projection of variance v
    return SQ2PI * (1 / np.sqrt(2 * v + 1) - 2 / np.sqrt(v + 2) + 1 / math.sqrt(3))

rng = np.random.default_rng(20261215)
PAIRS = [(2, 1), (3, 1), (3, 2), (4, 2), (5, 2), (5, 3), (5, 4), (8, 1), (8, 4), (8, 7), (16, 6), (32, 3)]
M = {}

# ---------- Test 0: the closed form for N and the (3,1) special case ----------
for (d, k) in PAIRS:
    r, p = radius_weights(d, k)
    for s in (0.4, 0.9, 1.7):
        nq = p @ (np.exp(-s * s / r ** 2) / r)
        ne = N_exact(np.array([s]), d, k)[0]
        nh = N_hyperu(s, d, k)
        check(abs(nq - ne) < 1e-8 * max(1, ne), f"N quadrature mismatch d={d} k={k} s={s}: {nq} vs {ne}")
        check(abs(nh - ne) < 1e-8 * max(1, ne), f"N Tricomi-U closed form mismatch d={d} k={k} s={s}: {nh} vs {ne}")
for s in (0.2, 0.8, 1.5):
    v1 = psi_star(np.array([s]), 3, 1)[0]; v2 = special.exp1(s * s) / special.exp1(s * s / 2)
    check(abs(v1 - v2) < 1e-10, f"(3,1) E1 formula mismatch at s={s}")

# ---------- Test 1: lower bound m(d,k) for many laws on V; equality only at Psi* ----------
def laws_1d():
    L = [("point mass at 0 (complete collapse)", lambda t: np.ones_like(t, dtype=complex))]
    for _ in range(6):
        mu, sg = rng.normal(0, 1.5), math.exp(rng.normal(0, 1.2))
        L.append((f"Gaussian(mu={mu:.2f},sd={sg:.2f})", lambda t, mu=mu, sg=sg: np.exp(1j * mu * t - sg * sg * t * t / 2)))
        c = math.exp(rng.normal(0.5, 1.0))
        L.append((f"Laplace({c:.2f})", lambda t, c=c: 1 / (1 + (c * t) ** 2) + 0j))
        L.append((f"Uniform(+-{c:.2f})", lambda t, c=c: np.sinc(c * t / np.pi) + 0j))
        L.append((f"Rademacher*{c:.2f}", lambda t, c=c: np.cos(c * t) + 0j))
        L.append((f"Cauchy({c:.2f})", lambda t, c=c: np.exp(-c * np.abs(t)) + 0j))
        L.append((f"shifted Exp({c:.2f})", lambda t, c=c: np.exp(-1j * c * t) / (1 - 1j * c * t)))
        q = rng.uniform(0.1, 0.9); x1 = rng.normal(0, 3); x2 = rng.normal(0, 3)
        L.append((f"two-point", lambda t, q=q, x1=x1, x2=x2: q * np.exp(1j * x1 * t) + (1 - q) * np.exp(1j * x2 * t)))
    return L

def laws_radial(k):
    L = [("point mass at 0", lambda t: np.ones_like(t, dtype=complex))]
    for _ in range(6):
        sg = math.exp(rng.normal(0.3, 1.0))
        L.append((f"N(0,{sg:.2f}^2 I_k)", lambda t, sg=sg: np.exp(-sg * sg * t * t / 2) + 0j))
        c = math.exp(rng.normal(0.5, 1.0))
        L.append((f"k-variate Cauchy({c:.2f})", lambda t, c=c: np.exp(-c * np.abs(t)) + 0j))
        nu = k / 2 - 1
        def sph(t, c=c, nu=nu):
            z = np.abs(c * t); z = np.where(z < 1e-8, 1e-8, z)
            return special.gamma(nu + 1) * (2 / z) ** nu * special.jv(nu, z) + 0j
        L.append((f"uniform on sphere radius {c:.2f}", sph))
        w = rng.dirichlet(np.ones(3)); sg3 = np.exp(rng.normal(0.3, 1.0, 3))
        L.append(("Gaussian scale mixture", lambda t, w=w, sg3=sg3: sum(wi * np.exp(-si * si * t * t / 2) for wi, si in zip(w, sg3)) + 0j))
    return L

for (d, k) in PAIRS:
    m = floor_m(d, k); M[(d, k)] = m
    check(m > 0, f"floor not positive d={d} k={k}")
    # attainment: the direct definition evaluated at Psi* reproduces m
    v_star = sigreg_from_cf(lambda t: psi_star(t, d, k) + 0j, d, k)
    check(abs(v_star - m) < 2e-7, f"SIGReg(Psi*) != m for d={d} k={k}: {v_star} vs {m}")
    laws = laws_1d() if k == 1 else laws_radial(k)
    worst = min(sigreg_from_cf(cf, d, k) - m for _, cf in laws)
    for name, cf in laws:
        v = sigreg_from_cf(cf, d, k)
        check(v > m + 1e-7, f"lower bound violated/not strict d={d} k={k} law={name}: {v} vs m={m}")
    # perturbations of the optimum by other cfs can only increase the value
    for eps in (0.3, 0.05):
        for name, cf in laws[:8]:
            v = sigreg_from_cf(lambda t: (1 - eps) * psi_star(t, d, k) + eps * cf(t), d, k)
            check(v >= m - 2e-7, f"perturbation below floor d={d} k={k} eps={eps} law={name}")
    # best isotropic-on-V Gaussian is strictly above the floor
    res = optimize.minimize_scalar(lambda x: gauss_iso(x, d, k), bounds=(1e-3, 60 * d), method="bounded", options={"xatol": 1e-10})
    check(res.fun > m * (1 + 1e-4), f"Gaussian not strictly above floor d={d} k={k}")
    # hypergeometric Gaussian value agrees with the direct definition
    lam = res.x
    vd = sigreg_from_cf(lambda t: np.exp(-lam * t * t / 2) + 0j, d, k)
    check(abs(vd - res.fun) < 2e-7, f"direct vs 2F1 Gaussian mismatch d={d} k={k}")
    print(f"d={d:2d} k={k:2d}  floor m={m:.8f}  SIGReg(Psi*)={v_star:.8f}  best Gaussian={res.fun:.8f} (lam={lam:.4f})  min gap of test laws={worst:.2e}")

# ---------- Test 2: ambient-space Monte Carlo over u on S^{d-1} (tests the reduction to r = |P_V u|) ----------
def mc_ambient(d, k, n=200000):
    Q, _ = np.linalg.qr(rng.normal(size=(d, k)))
    u = rng.normal(size=(n, d)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    return Q, u @ Q          # rows = Q^T u
for (d, k) in [(5, 2), (8, 4), (3, 1)]:
    m = M[(d, k)]
    Q, pu = mc_ambient(d, k)
    # (i) anisotropic Gaussians N(0, Q diag(lam) Q^T): S(u) = h(u^T C u)
    for _ in range(4):
        lam = np.exp(rng.normal(0.5, 1.0, k))
        vals = h((pu ** 2) @ lam)
        mean, se = vals.mean(), vals.std() / math.sqrt(len(vals))
        check(mean - 5 * se > m, f"MC anisotropic Gaussian below floor d={d} k={k} lam={lam}")
    # (ii) the optimal law: psi_u(t) = Psi*(|Q^T u| t); its MC value must reproduce m
    r = np.linalg.norm(pu[:20000], axis=1)
    rg = np.linspace(1e-4, 1, 400)
    tau = np.outer(rg, T_POS); g = np.exp(-T_POS ** 2 / 2)[None, :]
    G = 2 * (((psi_star(tau, d, k) - g) ** 2 * g) @ W_POS)
    vals = np.interp(r, rg, G)
    mean, se = vals.mean(), vals.std() / math.sqrt(len(vals))
    check(abs(mean - m) < 5 * se + 1e-4, f"MC value of optimal law != m d={d} k={k}: {mean} +- {se} vs {m}")
    # (iii) a non-radial, non-Gaussian law on V (independent Laplace coordinates), k >= 2
    if k >= 2:
        beta = np.exp(rng.normal(0.3, 0.6, k))
        sub = pu[:4000]
        tt = np.concatenate([-T_POS[::-1], T_POS]); ww = np.concatenate([W_POS[::-1], W_POS])
        cfv = np.ones((len(sub), len(tt)))
        for j in range(k):
            cfv /= 1 + (np.outer(sub[:, j], tt) * beta[j]) ** 2
        gg = np.exp(-tt ** 2 / 2)[None, :]
        vals = ((cfv - gg) ** 2 * gg) @ ww
        mean, se = vals.mean(), vals.std() / math.sqrt(len(vals))
        check(mean - 5 * se > m, f"MC product-Laplace below floor d={d} k={k}")

# ---------- Test 3: Psi* is a genuine characteristic function of a Gaussian scale mixture ----------
for (d, k) in [(2, 1), (3, 1), (8, 1), (3, 2), (5, 2), (5, 3), (8, 4), (8, 7), (16, 6), (32, 3)]:
    for dim in (k, k + 5):                   # scale mixtures are positive definite in every dimension
        X = rng.normal(size=(60, dim)) * rng.choice([0.3, 1.0, 3.0])
        Dm = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
        K = psi_star(Dm, d, k)
        ev = np.linalg.eigvalsh((K + K.T) / 2).min()
        check(ev > -1e-9, f"Psi* not positive definite d={d} k={k} dim={dim}: min eig {ev}")
mp.mp.dps = 30
def psi_x(x, d, k):                          # x -> Psi*(sqrt x), claimed completely monotone
    a, b = mp.mpf(k) / 2, mp.mpf(d - k) / 2
    return mp.exp(-x / 2) * mp.hyperu(b, mp.mpf(3) / 2 - a, x) / mp.hyperu(b, mp.mpf(3) / 2 - a, x / 2)
for (d, k) in [(3, 2), (5, 3), (8, 4), (16, 6)]:
    for x0 in (mp.mpf("0.05"), mp.mpf("0.7"), mp.mpf(4)):
        hh = x0 / 10
        f = [psi_x(x0 + j * hh, d, k) for j in range(7)]
        for n in range(7):                   # (-1)^n * n-th forward difference >= 0
            dn = sum((-1) ** (n - j) * mp.binomial(n, j) * f[j] for j in range(n + 1))
            check((-1) ** n * dn > 0, f"complete monotonicity fails d={d} k={k} x0={x0} n={n}")
        # T >= 1/2:  exp(x/2) Psi*(sqrt x) is still nonincreasing
        check(mp.exp((x0 + hh) / 2) * f[1] <= mp.exp(x0 / 2) * f[0], f"T>=1/2 fails d={d} k={k}")

# ---------- Test 4: covariance (d-3)/(k-3) for k >= 4, infinite second moment for k <= 3; non-Gaussianity ----------
def second_moment_proxy(s, d, k):            # 2 (1 - Psi*(s)) / s^2  ->  E[2T] as s -> 0
    return 2 * (1 - psi_x(mp.mpf(s) ** 2, d, k)) / mp.mpf(s) ** 2
for (d, k) in [(8, 4), (9, 5), (16, 6), (12, 9), (40, 10)]:
    v = second_moment_proxy("1e-4", d, k); tgt = mp.mpf(d - 3) / (k - 3)
    check(abs(v - tgt) / tgt < 2e-3, f"covariance factor d={d} k={k}: {v} vs {tgt}")
    check(tgt > mp.mpf(d) / k, "covariance factor not above d/k")
for (d, k) in [(3, 1), (8, 1), (3, 2), (5, 2), (5, 3), (32, 3)]:
    vs = [second_moment_proxy(s, d, k) for s in ("1e-1", "1e-2", "1e-3", "1e-4", "1e-5")]
    check(all(vs[i + 1] > vs[i] * 1.05 for i in range(4)), f"second moment does not diverge d={d} k={k}: {vs}")
for (d, k) in [(3, 2), (5, 3), (8, 4), (8, 7), (16, 6)]:
    e1 = -2 * mp.log(psi_x(mp.mpf("0.25"), d, k)) / mp.mpf("0.25")
    e2 = -2 * mp.log(psi_x(mp.mpf(4), d, k)) / 4
    check(abs(e1 - e2) > 1e-3 and e1 > 1 and e2 > 1, f"Psi* looks Gaussian d={d} k={k}: {e1} {e2}")

# ---------- Test 5: direct numerical optimisation over Gaussian scale mixtures approaches m from above ----------
def mixture_value(theta, d, k, J):
    a, b = k / 2, (d - k) / 2
    w = np.exp(theta[:J] - theta[:J].max()); w /= w.sum()
    v = np.exp(theta[J:])
    A = special.hyp2f1(0.5, a, a + b, -(v[:, None] + v[None, :]))
    Bc = special.hyp2f1(0.5, a, a + b, -v / 2) / math.sqrt(2)
    return SQ2PI * (w @ A @ w - 2 * (w @ Bc) + 1 / math.sqrt(3))
for (d, k) in [(5, 2), (8, 4), (16, 6)]:
    m = M[(d, k)]; J = 6
    gbest = optimize.minimize_scalar(lambda x: gauss_iso(x, d, k), bounds=(1e-3, 60 * d), method="bounded").fun
    best = np.inf
    for trial in range(3):
        th0 = np.concatenate([rng.normal(0, 0.3, J), np.log(d / k) + np.linspace(-1, 3, J) + rng.normal(0, 0.2, J)])
        res = optimize.minimize(mixture_value, th0, args=(d, k, J), method="L-BFGS-B")
        best = min(best, res.fun)
    check(best >= m - 1e-9, f"optimiser went below the floor d={d} k={k}: {best} < {m}")
    check(best < gbest - 0.3 * (gbest - m), f"optimiser did not beat Gaussians substantially d={d} k={k}: {best}, m={m}, gauss={gbest}")
    print(f"d={d} k={k}: optimised 6-component Gaussian scale mixture {best:.8f} >= floor {m:.8f}; best Gaussian {gbest:.8f}")

if FAILS:
    print(f"CHECK FAIL ({len(FAILS)} failures)"); sys.exit(1)
print("CHECK PASS"); sys.exit(0)
