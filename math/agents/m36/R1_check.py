#!/usr/bin/env python3
"""R1_check.py (agent m36): numerical test of the STATEMENT of R1.
Run: python3 -I R1_check.py   -> prints CHECK PASS and exits 0 iff all tests pass."""
import sys, math
import numpy as np
import mpmath as mp
from scipy import integrate, special, stats, linalg

mp.mp.dps = 40
FAILS = []
def check(name, ok, info=""):
    print(("ok   " if ok else "FAIL ") + name + ("  " + str(info) if info else ""))
    if not ok: FAILS.append(name)

# ---------- closed form of the theorem ----------
def F_mp(s):
    s = mp.mpf(s); v = s * s
    return mp.sqrt(2 * mp.pi) * ((1 + mp.exp(-2 * v / (3 - 2 * v))) / (2 * mp.sqrt(3 - 2 * v))
                                 - 2 * mp.exp(-v / (2 * (3 - v))) / mp.sqrt(3 - v) + 1 / mp.sqrt(3))
def G_mp(d, a):
    """G_d(a) = E_u F(a u_1), u uniform on S^{d-1}."""
    if d == 1: return F_mp(a)
    al = mp.mpf(d - 3) / 2
    Z = mp.beta(mp.mpf(1) / 2, mp.mpf(d - 1) / 2)          # int_{-1}^{1} (1-x^2)^al dx
    if d == 2:   # x = sin(theta) removes the endpoint singularity
        return mp.quad(lambda th: F_mp(a * mp.sin(th)), [0, mp.pi / 4, mp.pi / 2]) * 2 / mp.pi
    w = min(mp.mpf(1), 14 / mp.sqrt(d))
    pts = [0, w / 8, w / 4, w / 2, w] + ([1] if w < 1 else [])
    return 2 * mp.quad(lambda x: F_mp(a * x) * (1 - x * x) ** al, pts) / Z

# ---------- direct definition of population SIGReg for one direction ----------
def S_direct(means, variances, weights):
    """integral_R |psi(t) - e^{-t^2/2}|^2 e^{-t^2/2} dt for a 1-D Gaussian mixture, by quadrature."""
    def f(t):
        psi = sum(w * mp.exp(1j * t * m - var * t * t / 2) for m, var, w in zip(means, variances, weights))
        return abs(psi - mp.exp(-t * t / 2)) ** 2 * mp.exp(-t * t / 2)
    return mp.quad(f, [-mp.inf, -4, -1, 0, 1, 4, mp.inf])

rng = np.random.default_rng(20261215)

# T1: closed form F(s) against quadrature of the definition, in the canonical whitened 1-D family
for s in [0.0, 0.05, 0.2, 0.37, 0.5, 0.75, 0.9, 0.999, 1.0]:
    direct = S_direct([s, -s], [1 - s * s, 1 - s * s], [0.5, 0.5])
    cf = F_mp(s)
    check(f"T1 closed form s={s}", abs(direct - cf) <= mp.mpf(10) ** -18 + mp.mpf(10) ** -12 * abs(cf), f"{mp.nstr(cf, 12)}")

# T2: F(0)=0 and F strictly increasing on [0,1] (fine grid, 40-digit arithmetic)
grid = [mp.mpf(i) / 2000 for i in range(0, 2001)]
vals = [F_mp(s) for s in grid]
check("T2 F(0)=0", abs(vals[0]) < mp.mpf(10) ** -35)
check("T2 F strictly increasing on grid of 2001 points", all(vals[i + 1] > vals[i] for i in range(2000)))
check("T2 F(1) value", abs(vals[-1] - mp.sqrt(2 * mp.pi) * ((1 + mp.e ** -2) / 2 - mp.sqrt(2) * mp.e ** (-mp.mpf(1) / 4) + 1 / mp.sqrt(3))) < mp.mpf(10) ** -30, mp.nstr(vals[-1], 12))

# T3: general two-class model -> whitening -> per-direction identity S(u) = F(a <u,m>), and accuracy formula
def random_model(d):
    A = rng.normal(size=(d, d)); Sw = A @ A.T + 0.1 * np.eye(d)
    delta = rng.normal(size=d) * rng.uniform(0.05, 2.0); mu0 = rng.normal(size=d) * 3
    return mu0, delta, Sw
def whitened_params(mu0, delta, Sw):
    Sig = Sw + np.outer(delta, delta)
    R = np.real(linalg.inv(linalg.sqrtm(Sig)))              # Sigma^{-1/2}
    a = math.sqrt(delta @ np.linalg.solve(Sig, delta))
    return R, a
models = {}
for d in [1, 2, 3, 6]:
    for rep in range(2):
        mu0, delta, Sw = random_model(d); R, a = whitened_params(mu0, delta, Sw)
        models[(d, rep)] = (mu0, delta, Sw, R, a)
        mt = R @ delta; Ct = R @ Sw @ R.T                    # whitened class mean (+) and within covariance
        worst = 0.0
        for _ in range(3):
            u = rng.normal(size=d); u /= np.linalg.norm(u)
            direct = S_direct([u @ mt, -(u @ mt)], [u @ Ct @ u, u @ Ct @ u], [0.5, 0.5])
            cf = F_mp(u @ mt)                                # = F(a <u,m>)
            worst = max(worst, float(abs(direct - cf) / (abs(cf) + mp.mpf(10) ** -14)))
        check(f"T3 S(u)=F(a<u,m>) d={d} rep={rep} a={a:.3f}", worst < 1e-6 and abs(np.linalg.norm(mt) - a) < 1e-9, f"relerr={worst:.1e}")

# T4: linear-probe accuracy = Phi(a/sqrt(1-a^2)): Monte Carlo with the LDA rule, and a random-search over
#     linear rules never beats it (beyond MC noise)
for key in [(2, 0), (3, 1), (6, 0)]:
    mu0, delta, Sw, R, a = models[key]; d = key[0]; n = 400000
    y = rng.choice([-1.0, 1.0], size=n)
    z = mu0 + y[:, None] * delta + rng.multivariate_normal(np.zeros(d), Sw, size=n)
    w = np.linalg.solve(Sw, delta)
    acc_lda = np.mean(np.sign((z - mu0) @ w) == y)
    acc_th = stats.norm.cdf(a / math.sqrt(1 - a * a))
    best_rand = 0.0
    for _ in range(40):
        w2 = w + 0.3 * np.linalg.norm(w) * rng.normal(size=d); b2 = 0.1 * rng.normal()
        best_rand = max(best_rand, np.mean(np.sign((z - mu0) @ w2 + b2) == y))
    check(f"T4 accuracy formula d={d}", abs(acc_lda - acc_th) < 4e-3 and best_rand < acc_th + 4e-3, f"mc={acc_lda:.4f} th={acc_th:.4f} best_perturbed={best_rand:.4f}")

# T5: G_d strictly increasing in a, and full rank reversal on random pairs of encoders
for d in [1, 2, 3, 8, 64]:
    aa = [mp.mpf(i) / 40 for i in range(0, 41)]
    gg = [G_mp(d, a) for a in aa]
    check(f"T5 G_{d} strictly increasing (41 pts), G_d(0)=0", abs(gg[0]) < mp.mpf(10) ** -30 and all(gg[i + 1] > gg[i] for i in range(40)), f"G_d(1)={mp.nstr(gg[-1], 8)}")
ok = True
for d in [2, 5]:
    for _ in range(6):
        (m1, d1, S1), (m2, d2, S2) = random_model(d), random_model(d)
        a1 = whitened_params(m1, d1, S1)[1]; a2 = whitened_params(m2, d2, S2)[1]
        acc1, acc2 = (stats.norm.cdf(a / math.sqrt(1 - a * a)) for a in (a1, a2))
        W1, W2 = G_mp(d, a1), G_mp(d, a2)
        ok &= (acc1 < acc2) == (W1 < W2)
check("T5 ranking by whitened SIGReg == ranking by accuracy (lower loss <=> lower accuracy), 12 random pairs", ok)

# T6: Monte Carlo over directions and samples: empirical whitened statistic -> G_d(a); affine invariance
def sigreg_empirical(Z, U):
    """(1/N) EP_N averaged over the directions U (V-statistic form of the population integral)."""
    tot = 0.0; N = Z.shape[0]
    for u in U:
        yv = Z @ u; D = yv[:, None] - yv[None, :]
        tot += math.sqrt(2 * math.pi) * np.mean(np.exp(-D * D / 2)) - 2 * math.sqrt(math.pi) * np.mean(np.exp(-yv * yv / 4)) + math.sqrt(2 * math.pi / 3)
    return tot / len(U)
def whiten(Z):
    Zc = Z - Z.mean(0); C = np.cov(Zc.T).reshape(Z.shape[1], Z.shape[1])
    return Zc @ np.real(linalg.inv(linalg.sqrtm(C))).T
d = 2; N = 2500
delta = np.array([3.0, 0.0]); Sw = np.array([[0.4, 0.1], [0.1, 1.5]]); mu0 = np.array([1.0, -2.0])
a = math.sqrt(delta @ np.linalg.solve(Sw + np.outer(delta, delta), delta))
y = rng.choice([-1.0, 1.0], size=N); Z = mu0 + y[:, None] * delta + rng.multivariate_normal(np.zeros(d), Sw, size=N)
th = np.linspace(0, np.pi, 24, endpoint=False) + 0.01; U = np.stack([np.cos(th), np.sin(th)], 1)
emp = sigreg_empirical(whiten(Z), U); pop = float(G_mp(2, a))
check("T6 empirical whitened SIGReg (N=2500, 24 dirs) vs G_2(a)", abs(emp - pop) < 0.15 * pop + 2e-3, f"emp={emp:.5f} pop={pop:.5f} a={a:.3f}")
Aff = rng.normal(size=(2, 2)) * 5; Z2 = Z @ Aff.T + np.array([7.0, -3.0])
# whitening of an affine image is a rotation of the whitening: compare with many directions (rotation-averaged)
th2 = np.linspace(0, np.pi, 180, endpoint=False); U2 = np.stack([np.cos(th2), np.sin(th2)], 1)
e1 = sigreg_empirical(whiten(Z[:1200]), U2); e2 = sigreg_empirical(whiten(Z2[:1200]), U2)
check("T6 affine invariance of whitened SIGReg (same sample, 180 dirs)", abs(e1 - e2) < 1e-3 * abs(e1) + 1e-6, f"{e1:.6f} vs {e2:.6f}")
raw1 = sigreg_empirical(Z[:1200], U2); raw2 = sigreg_empirical(Z2[:1200], U2)
print(f"     (raw, unwhitened SIGReg of the same two probe-equivalent encoders: {raw1:.4f} vs {raw2:.4f})")

# T7: dimension law  d^4 G_d(a) -> (1225/1296) sqrt(2 pi/3) a^8
lim = mp.mpf(1225) / 1296 * mp.sqrt(2 * mp.pi / 3)
for a in [1.0, 0.6]:
    ratios = [float(mp.mpf(d) ** 4 * G_mp(d, a) / (lim * mp.mpf(a) ** 8)) for d in [100, 1000, 10000, 100000]]
    errs = [abs(r - 1) for r in ratios]
    check(f"T7 d^4 G_d({a}) / limit -> 1", errs[-1] < 2e-3 and all(errs[i + 1] < errs[i] for i in range(3)), [round(r, 5) for r in ratios])
# small-s constant: F(s)/s^8 -> (35/3888) sqrt(2 pi/3)
check("T7 F(s)/s^8 -> (35/3888)sqrt(2pi/3)", abs(F_mp(mp.mpf(1) / 1000) / mp.mpf(10) ** -24 / (mp.mpf(35) / 3888 * mp.sqrt(2 * mp.pi / 3)) - 1) < 1e-5)

# T8: ingredients quoted in the proof (Phi nondecreasing on [0,pi]; final numeric comparison)
h = lambda x: math.cos(x) * math.exp(x * x / 2) - 1
xs = np.linspace(0, math.pi, 20001); ph = np.array([h(x) ** 2 for x in xs])
check("T8 Phi nondecreasing on [0,pi]", bool(np.all(np.diff(ph) >= -1e-13)))
P1, P3 = h(1.0) ** 2, h(1 / math.sqrt(3)) ** 2
lhs = P3 * math.exp(6) * (math.pi / 3 + 2 / (9 * math.pi)) * math.exp(-1.5 * math.pi ** 2); rhs = (2 / 3) * (P1 - P3)
check("T8 tail comparison", lhs < rhs, f"{lhs:.3e} < {rhs:.3e}")

if FAILS:
    print("CHECK FAIL:", FAILS); sys.exit(1)
print("CHECK PASS"); sys.exit(0)
