#!/usr/bin/env python3
"""Check of the STATEMENT of R1 (LeJEPA on a binary flip latent, scalar embedding).
Tests: (A) closed forms of population SIGReg and of E[EP_N]/N against quadrature and Monte Carlo;
(B) minimiser over ALL encoders (al, be) by direct numerical optimisation vs the claimed v*;
(C) exact collapse threshold; (D) special closed forms (6/7) ln 2 and (4/7) ln(2 sqrt2 (1-1/N)).
Run: python3 -I R1_check.py   (prints CHECK PASS, exit 0)."""
import sys, math
import numpy as np
import mpmath as mp
from scipy.optimize import minimize, brentq

rng = np.random.default_rng(20261215)
A = math.sqrt(2 * math.pi) / 2
SP = math.sqrt(math.pi)
C0 = math.sqrt(2 * math.pi / 3)
ok = True
def check(cond, msg):
    global ok
    if not cond:
        ok = False
        print("FAIL:", msg)

# ---------- objects defined from scratch (no closed form) ----------
def S_quad(al, be):
    """population SIGReg, d=1: int |psi(t)-exp(-t^2/2)|^2 exp(-t^2/2) dt by quadrature"""
    f = lambda t: abs((mp.e ** (1j * t * al) + mp.e ** (1j * t * be)) / 2 - mp.e ** (-t * t / 2)) ** 2 * mp.e ** (-t * t / 2)
    return float(mp.quad(f, [-14, -7, -3, -1, 0, 1, 3, 7, 14]))

def EPN_over_N_mc(al, be, N, reps, tgrid):
    """Monte Carlo of (1/N) E[EP_N] with iid batch of size N, integral by fine quadrature on tgrid"""
    w = np.exp(-tgrid ** 2 / 2)
    dt = tgrid[1] - tgrid[0]
    acc = 0.0
    B = 2000
    done = 0
    while done < reps:
        s = rng.integers(0, 2, size=(B, N))
        n1 = s.sum(axis=1)[:, None]                       # number of samples equal to al
        phi = (n1 * np.exp(1j * tgrid[None, :] * al) + (N - n1) * np.exp(1j * tgrid[None, :] * be)) / N
        val = (np.abs(phi - np.exp(-tgrid ** 2 / 2)[None, :]) ** 2 * w[None, :]).sum(axis=1) * dt
        acc += val.sum(); done += B
    return acc / done

# ---------- claimed closed forms ----------
def S_cf(al, be):
    return A * (1 + math.exp(-(al - be) ** 2 / 2)) - SP * (math.exp(-al ** 2 / 4) + math.exp(-be ** 2 / 4)) + C0

def J(al, be, mu, nu, p, kappa):
    """mu * L_pred + nu * (1/N) E[EP_N], kappa = 1 - 1/N (kappa = 1: population)"""
    return mu * p * (al - be) ** 2 + nu * (A * (2 - kappa) + A * kappa * math.exp(-(al - be) ** 2 / 2)
                                             - SP * (math.exp(-al ** 2 / 4) + math.exp(-be ** 2 / 4)) + C0)

def vstar(mu, nu, p, kappa):
    """claimed optimal embedding variance"""
    c = mu * p
    if 8 * c >= SP * nu * (2 * math.sqrt(2) * kappa - 1):
        return 0.0
    g = lambda x: 2 * math.sqrt(2) * kappa * x ** 8 - x - 8 * c / (SP * nu)
    lo = 1e-300 if c > 0 else 1e-6
    if c == 0:
        return 4 / 7 * math.log(2 * math.sqrt(2) * kappa)
    x = brentq(g, 1e-12, 1.0, xtol=1e-15, rtol=1e-15)
    return -4 * math.log(x)

# (A1) closed form of population SIGReg vs quadrature
for _ in range(25):
    al, be = rng.normal(0, 2, size=2)
    check(abs(S_quad(al, be) - S_cf(al, be)) < 1e-9, f"S closed form at {al},{be}")
for al, be in [(0, 0), (1, 1), (5, -5), (0.77, -0.77), (30, -30)]:
    check(abs(S_quad(al, be) - S_cf(al, be)) < 1e-8, f"S closed form edge {al},{be}")

# (A2) closed form of (1/N) E[EP_N] vs Monte Carlo
tgrid = np.linspace(-9, 9, 721)
for (al, be, N) in [(0.8, -0.6, 2), (1.5, 0.2, 4), (-0.3, 0.9, 8)]:
    mc = EPN_over_N_mc(al, be, N, 60000, tgrid)
    cf = J(al, be, 0.0, 1.0, 0.0, 1 - 1 / N)
    check(abs(mc - cf) < 6e-3, f"E EP_N closed form N={N}: mc={mc} cf={cf}")

# (A3) prediction term E (f(s)-f(s'))^2 = p (al-be)^2 by exact enumeration
for _ in range(5):
    al, be, p = rng.normal(), rng.normal(), rng.uniform()
    f = {1: al, -1: be}
    ex = sum(0.5 * ((1 - p) * (f[s] - f[s]) ** 2 + p * (f[s] - f[-s]) ** 2) for s in (1, -1))
    check(abs(ex - p * (al - be) ** 2) < 1e-12, "pred term")

# (B) global minimiser over all encoders (al, be) by multi-start optimisation of J
def num_min(mu, nu, p, kappa):
    best = None
    starts = [(0.5, -0.5), (0.1, 0.0), (2.0, -2.0), (3.0, 0.5), (-1.0, 2.5), (0.0, 0.0), (4.0, -4.0), (1.0, 0.9)]
    for st in starts:
        r = minimize(lambda z: J(z[0], z[1], mu, nu, p, kappa), st, method="Nelder-Mead",
                     options={"xatol": 1e-10, "fatol": 1e-15, "maxiter": 4000})
        if best is None or r.fun < best.fun:
            best = r
    return best

cases = [(0.0, 1.0, 0.0, 1.0), (0.0, 1.0, 0.3, 0.5), (0.0, 1.0, 0.3, 0.75), (0.95, 0.05, 0.02, 1.0),
         (0.5, 0.5, 0.1, 1.0), (0.5, 0.5, 0.5, 1.0), (0.9, 0.1, 0.5, 1.0), (0.3, 0.7, 0.25, 0.9),
         (0.8, 0.2, 0.01, 0.5), (0.0, 2.0, 1.0, 0.96875)]
for _ in range(14):
    lam = rng.uniform(0.02, 0.98); N = int(rng.choice([2, 3, 4, 8, 64, 10 ** 6]))
    cases.append((1 - lam, lam, rng.uniform(0, 0.5), 1 - 1 / N))
for (mu, nu, p, kappa) in cases:
    v = vstar(mu, nu, p, kappa)
    r = num_min(mu, nu, p, kappa)
    al, be = r.x
    Jstar = J(math.sqrt(v), -math.sqrt(v), mu, nu, p, kappa)
    check(r.fun >= Jstar - 1e-11, f"found a point below the claimed minimum: {(mu, nu, p, kappa)} {r.fun} {Jstar}")
    check(abs(r.fun - Jstar) < 1e-9, f"min value mismatch {(mu, nu, p, kappa)} {r.fun} {Jstar}")
    check(abs(al + be) < 2e-4 and abs(((al - be) / 2) ** 2 - v) < 2e-4,
          f"minimiser mismatch {(mu, nu, p, kappa)}: got {(al, be)}, claimed v*={v}")
    check(v <= 4 / 7 * math.log(2 * math.sqrt(2) * kappa) + 1e-12 if kappa > 1 / (2 * math.sqrt(2)) else v == 0, "v* upper bound")
    # random probes never beat the claimed minimum
    P = rng.normal(0, 2.5, size=(4000, 2))
    vals = np.array([J(x, y, mu, nu, p, kappa) for x, y in P])
    check(vals.min() >= Jstar - 1e-12, f"random probe beats claimed min {(mu, nu, p, kappa)}")

# (C) collapse threshold is sharp: just inside -> v*=0 is the numerical optimum, just outside -> not
for kappa in (1.0, 0.5, 0.75):
    for nu in (0.05, 0.5, 1.0):
        cthr = SP * nu * (2 * math.sqrt(2) * kappa - 1) / 8      # threshold value of mu*p
        for fac, collapsed in ((1.05, True), (1.0, True), (0.9, False)):
            mu, p = 1.0, cthr * fac
            r = num_min(mu, nu, p, kappa)
            is_col = abs(r.x[0] - r.x[1]) < 2e-3 and abs(r.x[0] + r.x[1]) < 2e-3
            if fac != 1.0:
                check(is_col == collapsed, f"collapse threshold kappa={kappa} nu={nu} fac={fac}: {r.x}")
            J0 = J(0, 0, mu, nu, p, kappa)
            if collapsed:
                check(r.fun >= J0 - 1e-12, "collapse should be global min")
            else:
                check(r.fun < J0 - 1e-9, "collapse should not be global min")

# (D) special closed forms
r = num_min(0.0, 1.0, 0.0, 1.0)
check(abs(((r.x[0] - r.x[1]) / 2) ** 2 - 6 / 7 * math.log(2)) < 1e-6, "(6/7) ln 2")
check(abs(4 / 7 * math.log(2 * math.sqrt(2)) - 6 / 7 * math.log(2)) < 1e-15, "identity")
for N in (2, 3, 5, 17, 256):
    r = num_min(0.0, 1.0, 0.0, 1 - 1 / N)
    target = 6 / 7 * math.log(2) + 4 / 7 * math.log(1 - 1 / N)
    check(abs(((r.x[0] - r.x[1]) / 2) ** 2 - target) < 1e-6, f"finite-N scale N={N}")
# high-precision stationarity of the population value
mp.mp.dps = 40
v = mp.mpf(6) / 7 * mp.log(2)
dS = -mp.sqrt(2 * mp.pi) * mp.e ** (-2 * v) + mp.sqrt(mp.pi) / 2 * mp.e ** (-v / 4)
check(abs(dS) < mp.mpf(10) ** (-35), "dS/dv at (6/7)ln2")
# population collapse threshold in the (1-lam, lam) parametrisation
for p in (0.05, 0.2, 0.5):
    lam_c = 8 * p / (8 * p + SP * (2 * math.sqrt(2) - 1))
    check(vstar(1 - lam_c * 0.999, lam_c * 0.999, p, 1.0) == 0.0 and vstar(1 - lam_c * 1.001, lam_c * 1.001, p, 1.0) > 0.0, "lambda_c")

if ok:
    print("CHECK PASS"); sys.exit(0)
print("CHECK FAIL"); sys.exit(1)
