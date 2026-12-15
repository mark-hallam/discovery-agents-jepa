"""Referee refF attack on m47/R1, written from SETTING+STATEMENT only (before reading proof / author's check).
Run: python3 -I attack.py
"""
import itertools, math, sys
sys.stdout.reconfigure(line_buffering=True)
import numpy as np
import mpmath as mp
from scipy import optimize

mp.mp.dps = 30
rng = np.random.default_rng(20261215)
tests = 0
fails = []

def note(ok, msg):
    global tests
    tests += 1
    if not ok:
        fails.append(msg)
        print("FAIL:", msg)

# ---------- independent definitions (from SETTING, not from the closed forms) ----------
def S_quad(al, be):
    al, be = mp.mpf(al), mp.mpf(be)
    def integrand(t):
        psi = (mp.e ** (1j * t * al) + mp.e ** (1j * t * be)) / 2
        g = mp.e ** (-t * t / 2)
        return abs(psi - g) ** 2 * g
    pts = [-40, -20, -10, -5, -2, 0, 2, 5, 10, 20, 40]
    return mp.quad(integrand, pts)

def RN_enum(al, be, N):
    """(1/N) E[EP_N] by exact enumeration over k = #samples equal to al."""
    al, be = mp.mpf(al), mp.mpf(be)
    tot = mp.mpf(0)
    for k in range(N + 1):
        w = mp.binomial(N, k) / mp.mpf(2) ** N
        def integrand(t, k=k):
            phi = (k * mp.e ** (1j * t * al) + (N - k) * mp.e ** (1j * t * be)) / N
            g = mp.e ** (-t * t / 2)
            return abs(phi - g) ** 2 * g
        tot += w * mp.quad(integrand, [-40, -20, -10, -5, -2, 0, 2, 5, 10, 20, 40])
    return tot  # = E integral = (1/N) E[EP_N]

def Lpred_enum(al, be, p):
    f = {1: al, -1: be}
    tot = 0
    for s in (1, -1):
        tot += 0.5 * ((1 - p) * (f[s] - f[s]) ** 2 + p * (f[s] - f[-s]) ** 2)
    return tot

# ---------- claimed closed forms ----------
A_ = mp.sqrt(2 * mp.pi) / 2
def S_claim(al, be):
    al, be = mp.mpf(al), mp.mpf(be)
    return A_ * (1 + mp.e ** (-(al - be) ** 2 / 2)) - mp.sqrt(mp.pi) * (mp.e ** (-al ** 2 / 4) + mp.e ** (-be ** 2 / 4)) + mp.sqrt(2 * mp.pi / 3)
def RN_claim(al, be, kappa):
    al, be = mp.mpf(al), mp.mpf(be)
    return A_ * (2 - kappa) + A_ * kappa * mp.e ** (-(al - be) ** 2 / 2) - mp.sqrt(mp.pi) * (mp.e ** (-al ** 2 / 4) + mp.e ** (-be ** 2 / 4)) + mp.sqrt(2 * mp.pi / 3)

# ===== (A) closed forms =====
STAGES = sys.argv[1:] or ['A', 'BCD']
RUN_A = 'A' in STAGES
if RUN_A:
    pts = [(0, 0), (1, -1), (0.3, 0.3), (5, -5), (12, 0), (-7.5, 3.25), (1e-6, -1e-6), (30, 29), (0, 2.5)]
    pts += [tuple(rng.normal(0, 3, 2)) for _ in range(25)]
    maxerrS = 0
    for al, be in pts:
        e = abs(S_quad(al, be) - S_claim(al, be))
        maxerrS = max(maxerrS, e)
        note(e < mp.mpf(10) ** -15, f"S closed form at {(al, be)} err {e}")
    print("A: S closed form, max abs err vs quadrature:", mp.nstr(maxerrS, 5), "on", len(pts), "points")
    maxerrR = 0
    for N in (2, 3, 5, 8):
        for al, be in pts[:5] + pts[9:11]:
            e = abs(RN_enum(al, be, N) - RN_claim(al, be, 1 - mp.mpf(1) / N))
            maxerrR = max(maxerrR, e)
            note(e < mp.mpf(10) ** -15, f"R_N closed form N={N} at {(al, be)} err {e}")
    print("A: R_N closed form (exact enumeration over batches), max abs err:", mp.nstr(maxerrR, 5))
    # Monte Carlo sanity of the batch statistic itself (genuinely sampled batches), N=6
    N = 6; al, be = 0.9, -0.4
    tgrid = np.linspace(-12, 12, 1201); g = np.exp(-tgrid ** 2 / 2)
    zs = np.where(rng.random((4000, N)) < 0.5, al, be)
    phi = np.exp(1j * zs[:, :, None] * tgrid[None, None, :]).mean(axis=1)
    vals = np.trapezoid(np.abs(phi - g) ** 2 * g, tgrid, axis=1)
    mc, se = vals.mean(), vals.std() / math.sqrt(len(vals))
    cl = float(RN_claim(al, be, 1 - 1 / 6))
    note(abs(mc - cl) < 5 * se, f"MC R_N mismatch {mc} vs {cl} se {se}")
    print(f"A: Monte Carlo R_6 = {mc:.5f} +- {se:.5f}, claim {cl:.5f}")
    for al, be, p in [(1, -1, 0.3), (2, 0.5, 0), (2, 0.5, 1), (-3, 4, 0.5)] + [tuple(rng.normal(0, 2, 2)) + (rng.random(),) for _ in range(10)]:
        note(abs(Lpred_enum(al, be, p) - p * (al - be) ** 2) < 1e-12, f"L_pred at {(al, be, p)}")
    print("A: L_pred closed form ok")

# ===== (B),(C),(D) global minimisation =====
SQPI = math.sqrt(math.pi); a = math.sqrt(2 * math.pi) / 2
def J_np(al, be, mu, nu, p, kappa):
    # objective up to the additive constant a(2-kappa)+sqrt(2pi/3) times nu (irrelevant for argmin)
    return mu * p * (al - be) ** 2 + nu * (a * kappa * np.exp(-(al - be) ** 2 / 2) - SQPI * (np.exp(-al ** 2 / 4) + np.exp(-be ** 2 / 4)))

def claim_min(mu, nu, p, kappa):
    """Return ('collapse', 0) or ('split', v*) with v* from high-precision root of 2sqrt2 kappa x^8 - x = r in (0,1)."""
    mu, nu, p, kappa = map(mp.mpf, (mu, nu, p, kappa))
    T = mp.sqrt(mp.pi) * nu * (2 * mp.sqrt(2) * kappa - 1)
    if 8 * mu * p >= T:
        return "collapse", mp.mpf(0)
    r = 8 * mu * p / (mp.sqrt(mp.pi) * nu)
    h = lambda x: 2 * mp.sqrt(2) * kappa * x ** 8 - x - r
    # count roots in (0,1) by sign changes on a fine grid (uniqueness claim)
    xs = [mp.mpf(i) / 1000 for i in range(1, 1000)]
    sg = [mp.sign(h(x)) for x in xs]
    changes = sum(1 for i in range(len(sg) - 1) if sg[i] != sg[i + 1])
    # root: bisection on [xmin_of_h, 1]
    xm = (1 / (16 * mp.sqrt(2) * kappa)) ** (mp.mpf(1) / 7)  # argmin of h
    lo, hi = min(xm, mp.mpf(1)), mp.mpf(1)
    assert h(hi) > 0 and h(lo) <= 0, (h(lo), h(hi))
    for _ in range(140):
        mid = (lo + hi) / 2
        if h(mid) > 0: hi = mid
        else: lo = mid
    x = (lo + hi) / 2
    return ("split", -4 * mp.log(x), changes)

M = np.linspace(-9, 9, 361)[:, None]       # m
D = np.linspace(0, 9, 361)[None, :]        # dl >= 0 (symmetry al<->be)
ALg, BEg = M + D, M - D

def global_numeric(mu, nu, p, kappa):
    Jg = J_np(ALg, BEg, mu, nu, p, kappa)
    order = np.argsort(Jg, axis=None)[:1]
    i, j = np.unravel_index(order[0], Jg.shape)
    x0 = np.array([ALg[i, j], BEg[i, j]])
    best = (Jg[i, j], x0)
    starts = [x0] + [rng.normal(0, 3, 2) for _ in range(3)] + [np.array([4.0, 0.0]), np.array([3.0, 3.0]), np.array([0.01, -0.01])]
    for s in starts:
        res = optimize.minimize(lambda z: J_np(z[0], z[1], mu, nu, p, kappa), s, method="Nelder-Mead",
                                options=dict(xatol=1e-11, fatol=1e-15, maxiter=4000))
        if res.fun < best[0]:
            best = (res.fun, res.x)
    return best, Jg

def check_instance(mu, nu, p, kappa, tag=""):
    c = claim_min(mu, nu, p, kappa)
    (Jbest, xbest), Jg = global_numeric(mu, nu, p, kappa)
    scale = nu
    if c[0] == "collapse":
        Jc = J_np(0.0, 0.0, mu, nu, p, kappa)
        note(Jbest >= Jc - 1e-10 * scale, f"{tag} collapse claimed but lower J found: {Jbest} < {Jc} at {xbest}; params {(mu, nu, p, kappa)}")
        # uniqueness: no other grid point within 1e-9*scale of the min, away from origin
        far = (np.abs(ALg) + np.abs(BEg) > 0.2)
        note(Jg[far].min() > Jc + 1e-9 * scale, f"{tag} collapse non-unique? params {(mu, nu, p, kappa)} gap {Jg[far].min() - Jc}")
        return "collapse", 0.0, xbest
    v = float(c[1]); sv = math.sqrt(v)
    note(c[2] == 1, f"{tag} root count in (0,1) = {c[2]} != 1; params {(mu, nu, p, kappa)}")
    Jc = J_np(sv, -sv, mu, nu, p, kappa)
    note(Jbest >= Jc - 1e-10 * scale, f"{tag} lower J than claimed min: {Jbest} < {Jc} at {xbest}; params {(mu, nu, p, kappa)}")
    # is collapse strictly worse?
    note(J_np(0.0, 0.0, mu, nu, p, kappa) > Jc or v < 1e-7, f"{tag} collapse not worse; params {(mu, nu, p, kappa)}")
    # exactly two minimisers: grid points with J within tiny tol must be near (+-sv, -+sv)
    tol = 1e-7 * scale
    near = Jg <= Jc + tol
    dist = np.minimum(np.hypot(ALg - sv, BEg + sv), np.hypot(ALg + sv, BEg - sv))
    note(dist[near].max(initial=0) < 0.1 + 3 * (tol / scale) ** 0.25, f"{tag} near-optimal grid point far from claimed minimisers; params {(mu, nu, p, kappa)} maxdist {dist[near].max(initial=0)}")
    # bound chain 0 < v* <= (4/7)ln(2sqrt2 kappa) <= (6/7)ln2 < 1
    ub = 4 / 7 * math.log(2 * math.sqrt(2) * kappa)
    note(0 < v <= ub + 1e-15 <= 6 / 7 * math.log(2) + 2e-15 < 1, f"{tag} bound chain; v={v} ub={ub}")
    return "split", v, xbest

n_inst = 0
# dense scan in the effective parameters (rho = mu p / nu, kappa)
kappas = [0.5, 2 / 3, 0.75, 0.8, 0.9, 0.99, 1 - 1e-6, 1.0]
for kappa in kappas:
    Tn = SQPI * (2 * math.sqrt(2) * kappa - 1)        # T / nu
    rhos = [0.0, 1e-9, 1e-4, 1e-2, 0.05, 0.1, 0.2, 0.3] + [Tn / 8 * f for f in (0.5, 0.9, 0.99, 0.999, 1 - 1e-6, 1.0, 1 + 1e-6, 1.001, 1.1, 2, 10, 1000)]
    for rho in rhos:
        check_instance(rho, 1.0, 1.0, kappa, tag="scan"); n_inst += 1
# random instances in the original parametrisation
for _ in range(150):
    mu = 0.0 if rng.random() < 0.1 else 10 ** rng.uniform(-3, 3)
    nu = 10 ** rng.uniform(-3, 3)
    p = rng.choice([0.0, 1.0, 0.5, rng.random(), rng.random() * 0.05])
    N = rng.choice([2, 3, 4, 5, 10, 100, 10 ** 6, 0])
    kappa = 1.0 if N == 0 else 1 - 1 / N
    check_instance(mu, nu, p, kappa, tag="rand"); n_inst += 1
print(f"B: {n_inst} parameter instances checked by 361x361 grid (step 0.05/0.025) + 7 Nelder-Mead starts each")

# high-precision behaviour exactly at / around the threshold 8 mu p = T (1-D centred slice AND off-centre probes)
def J_mp(al, be, mu, nu, p, kappa):
    al, be = mp.mpf(al), mp.mpf(be)
    return mu * p * (al - be) ** 2 + nu * (A_ * kappa * mp.e ** (-(al - be) ** 2 / 2) - mp.sqrt(mp.pi) * (mp.e ** (-al ** 2 / 4) + mp.e ** (-be ** 2 / 4)))
for kappa in [mp.mpf(1) / 2, mp.mpf(2) / 3, mp.mpf(9) / 10, mp.mpf(1)]:
    nu = mp.mpf(1); p = mp.mpf(1) / 2
    T = mp.sqrt(mp.pi) * nu * (2 * mp.sqrt(2) * kappa - 1)
    mu_c = T / (8 * p)
    J0 = J_mp(0, 0, mu_c, nu, p, kappa)
    for d in [mp.mpf(10) ** -k for k in (1, 2, 3, 5, 8, 12)]:
        note(J_mp(d, -d, mu_c, nu, p, kappa) > J0, f"at threshold, split d={d} not worse than collapse (kappa={kappa})")
        note(J_mp(d, d / 3, mu_c, nu, p, kappa) > J0, f"at threshold, offcentre d={d} not worse (kappa={kappa})")
    # just below threshold: collapse must NOT be optimal, claimed v* must beat it
    for eps in (mp.mpf(10) ** -3, mp.mpf(10) ** -8, mp.mpf(10) ** -15):
        mu = mu_c * (1 - eps)
        c = claim_min(mu, nu, p, kappa)
        note(c[0] == "split" and c[2] == 1, "below threshold should be split with unique root")
        sv = mp.sqrt(c[1])
        note(J_mp(sv, -sv, mu, nu, p, kappa) < J_mp(0, 0, mu, nu, p, kappa), f"below threshold eps={eps}: claimed min not better than collapse (kappa={kappa})")
        # stationarity of claimed point in both coordinates
        ga = mp.diff(lambda x: J_mp(x, -sv, mu, nu, p, kappa), sv)
        gb = mp.diff(lambda x: J_mp(sv, x, mu, nu, p, kappa), -sv)
        note(abs(ga) < mp.mpf(10) ** -18 and abs(gb) < mp.mpf(10) ** -18, f"claimed point not stationary: {ga},{gb}")
print("B: threshold behaviour checked at 40 digits")

# far-field / non-centred adversarial probes when mu p = 0 (J bounded at infinity, so a minimiser could escape)
for kappa in (0.5, 0.75, 1.0):
    c = claim_min(0, 1, 0.3, kappa); sv = math.sqrt(float(c[1]))
    Jc = J_np(sv, -sv, 0.0, 1.0, 0.3, kappa)
    probes = [(1e3, 0), (1e6, -1e6), (1e3, 1e3 + 1), (0, 50), (2.9, 0.0), (0.0, -3.1), (40, 40)]
    for al, be in probes:
        note(J_np(al, be, 0.0, 1.0, 0.3, kappa) > Jc, f"far probe {(al, be)} beats claim, kappa {kappa}")
    # 1-D: best m for each fixed dl (is the optimum really centred?)
    for dl in np.linspace(0, 8, 161):
        ms = np.linspace(-12, 12, 2401)
        note(J_np(ms + dl, ms - dl, 0.0, 1.0, 0.3, kappa).min() >= Jc - 1e-12, f"dl={dl} slice beats claim, kappa {kappa}")
print("B: far-field and per-dl slices ok")

# ===== (C) closed form =====
for N in [2, 3, 4, 5, 8, 16, 64, 1024, 10 ** 6, None]:
    kappa = mp.mpf(1) if N is None else 1 - mp.mpf(1) / N
    for (mu, p) in [(0, 0.3), (5, 0), (0, 0), (0, 1)]:
        c = claim_min(mu, 2.5, p, kappa)
        cf = mp.mpf(4) / 7 * mp.log(2 * mp.sqrt(2) * kappa)
        cf2 = mp.mpf(6) / 7 * mp.log(2) + mp.mpf(4) / 7 * mp.log(kappa)
        note(c[0] == "split" and abs(c[1] - cf) < mp.mpf(10) ** -22 and abs(cf - cf2) < mp.mpf(10) ** -25, f"C closed form N={N}")
        # independent 2-D numeric optimum agrees
        (Jb, xb), _ = global_numeric(float(mu), 2.5, float(p), float(kappa))
        note(abs(abs(xb[0]) - math.sqrt(float(cf))) < 1e-6 and abs(xb[0] + xb[1]) < 1e-6, f"C numeric argmin {xb} vs sqrt(v*)={math.sqrt(float(cf))} N={N}")
note(abs(mp.mpf(6) / 7 * mp.log(2) - mp.mpf("0.594126")) < mp.mpf("1e-6"), "6/7 ln 2 numeric value")
print("C: closed form ok; (6/7)ln2 =", mp.nstr(mp.mpf(6) / 7 * mp.log(2), 12))

# ===== (D) lam_c =====
def lam_c(p):
    p = mp.mpf(p)
    return 8 * p / (8 * p + mp.sqrt(mp.pi) * (2 * mp.sqrt(2) - 1))
note(abs(lam_c(0.5) - mp.mpf("0.5524")) < mp.mpf("1e-4"), f"lam_c(1/2) = {lam_c(0.5)}")
for p in [0, mp.mpf(1) / 1000, mp.mpf(1) / 10, mp.mpf(1) / 2, mp.mpf(9) / 10, 1]:
    lc = lam_c(p)
    lams = [lc * f for f in (mp.mpf("0.5"), 1 - mp.mpf(10) ** -12, 1, 1 + mp.mpf(10) ** -12, mp.mpf("1.3"))] + [mp.mpf(1), mp.mpf(10) ** -6]
    for lam in lams:
        if not (0 < lam <= 1): continue
        kind = claim_min(1 - lam, lam, p, 1)[0]
        note((kind == "collapse") == (lam <= lc), f"D mismatch p={p} lam={lam}")
        # numeric confirmation away from the knife edge
        if abs(lam / lc - 1) > 1e-3 if lc > 0 else True:
            (Jb, xb), _ = global_numeric(float(1 - lam), float(lam), float(p), 1.0)
            is_coll = abs(xb[0]) < 1e-4 and abs(xb[1]) < 1e-4
            note(is_coll == (lam <= lc), f"D numeric mismatch p={p} lam={lam} argmin {xb}")
print("D: lam_c(1/2) =", mp.nstr(lam_c(0.5), 10))

print("\nTOTAL tests:", tests, " failures:", len(fails))
for f in fails[:40]: print("  ", f)
