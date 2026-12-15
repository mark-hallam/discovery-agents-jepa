#!/usr/bin/env python3
"""Referee refF attack on m17/R1, written from SETTING + STATEMENT only (proof not yet read).

Independent code.  Every test either compares two independently computed numbers
or looks for a probability measure on V (or m+V) whose S is below S*(k,d).
Run:  python3 -I attack.py            (everything, slow: about 30 min single core)
      python3 -I attack.py T2 1,2 2,3  (only section T2, only (k,d) = (1,2),(2,3)); see run_all.sh
"""
import sys, time
import mpmath as mp
import numpy as np
import scipy.optimize as so

mp.mp.dps = 20
T0 = time.time()
NT = 0          # tests run
FAILS = []      # failed tests
CEX = []        # genuine counterexamples to the statement
SEL = [a for a in sys.argv[1:] if a.startswith("T")]
KD = [tuple(int(v) for v in a.split(",")) for a in sys.argv[1:] if "," in a]


def on(name):
    return (not SEL) or name in SEL


def sub(cases):
    return [c for c in cases if (not KD) or tuple(c[:2]) in KD]


def check(name, ok, detail=""):
    global NT
    NT += 1
    tag = "ok  " if ok else "FAIL"
    print(f"[{tag}] {name} {detail}", flush=True)
    if not ok:
        FAILS.append((name, detail))


# ---------------------------------------------------------------- objects of the statement
class Obj:
    def __init__(self, k, d):
        self.k, self.d = k, d
        self.a = mp.mpf(k - 1) / 2
        self.b = mp.mpf(d - k) / 2
        self.beta = mp.beta(mp.mpf(k) / 2, self.b)
        self._S = None

    def ell(self, x):
        return mp.gamma(self.b) * mp.hyperu(self.b, mp.mpf(3 - self.k) / 2, x)

    def ell_direct(self, x):
        a, b = self.a, self.b
        return mp.quad(lambda y: mp.exp(-x * y) * y ** (b - 1) * (1 + y) ** (-(a + b)),
                       [0, 1, 10, mp.inf])

    def psi(self, s):
        if s == 0:
            return mp.mpf(1)
        if s * s > 400:   # mpmath hyperu fails to converge here; psi* < 2 exp(-s^2/2) < 1e-86 anyway
            return mp.exp(-s * s / 2) * mp.mpf(2) ** (-self.b)
        return mp.exp(-s * s / 2) * self.ell(s * s) / self.ell(s * s / 2)

    def D(self, s):
        return mp.exp(-s * s / 2) * self.ell(s * s / 2) / self.beta

    def R(self, x):          # claimed Laplace transform of (T-1)/2
        return self.ell(x) / self.ell(x / 2)

    def Sstar(self):
        if self._S is None:
            f = lambda s: mp.exp(-3 * s * s / 2) * self.ell(s * s) ** 2 / self.ell(s * s / 2)
            I = 2 * mp.quad(f, [0, 0.01, 0.1, 0.5, 1, 2, 4, 8, 14])
            self._S = mp.sqrt(2 * mp.pi / 3) - I / self.beta
        return self._S

    def EB(self, f, p=None, q=None):
        """E f(B), B ~ Beta(p,q) (default Beta(k/2,(d-k)/2))."""
        p = mp.mpf(self.k) / 2 if p is None else p
        q = self.b if q is None else q
        return mp.quad(lambda B: f(B) * B ** (p - 1) * (1 - B) ** (q - 1),
                       [0, 0.001, 0.05, 0.5, 0.95, 0.999, 1]) / mp.beta(p, q)

    def jv(self, x):
        """E_v cos(x v1), v uniform on unit sphere of R^k."""
        k = self.k
        if x == 0:
            return mp.mpf(1)
        if k == 1:
            return mp.cos(x)
        nu = mp.mpf(k) / 2 - 1
        return mp.gamma(nu + 1) * (2 / x) ** nu * mp.besselj(nu, x)


S2PI = mp.sqrt(2 * mp.pi)
rng = np.random.default_rng(12345)
GRID = [0, 0.01, 0.1, 0.5, 1, 2, 4, 8, 13]   # D(s) <= C exp(-s^2/2): tail beyond 13 is < 1e-36


def close(x, y, tol=1e-9):
    return abs(x - y) <= tol * (1 + abs(x) + abs(y))


CASES = [(1, 2), (1, 3), (2, 3), (3, 4), (1, 10), (2, 5), (3, 7), (4, 5), (4, 9), (5, 6), (7, 20), (16, 64)]

# ---------------------------------------------------------------- T1 definitions consistent
if on("T1"):
    print("== T1: ell = Gamma(b) U(b,(3-k)/2,x); probabilistic forms of psi*, D")
    for (k, d) in sub(CASES[:9]):
        o = Obj(k, d)
        for x in [mp.mpf("0.03"), mp.mpf("0.7"), mp.mpf(5)]:
            check(f"ell U-form k={k} d={d} x={x}", close(o.ell(x), o.ell_direct(x), 1e-10))
        for s in [mp.mpf("0.2"), mp.mpf("1.3")]:
            num = o.EB(lambda B: B ** (-0.5) * mp.exp(-s * s / B))
            den = o.EB(lambda B: B ** (-0.5) * mp.exp(-s * s / (2 * B)))
            check(f"prob form psi* k={k} d={d} s={s}", close(num / den, o.psi(s), 1e-8),
                  f"{mp.nstr(num/den, 12)} vs {mp.nstr(o.psi(s), 12)}")
            check(f"prob form D    k={k} d={d} s={s}", close(den, o.D(s), 1e-8))

# ---------------------------------------------------------------- T2 Pythagoras identity (i)
if on("T2"):
    print("== T2: Pythagoras identity (i), LHS computed from the raw definition")
    # LHS for laws whose E_u only involves q = one squared coordinate-type variable.
    for (k, d) in sub(CASES):
        o = Obj(k, d)
        Ss = o.Sstar()
        check(f"S* in (0, S(delta_0)) k={k} d={d}",
              0 < Ss < S2PI * (1 - mp.sqrt(2) + 1 / mp.sqrt(3)), f"S*={mp.nstr(Ss, 15)}")
        # (a) isotropic Gaussian N(0, sig^2 P): psi(tu) = exp(-t^2 sig^2 |Pu|^2/2), |Pu|^2 ~ Beta(k/2,(d-k)/2)
        for sig2 in [mp.mpf(0), mp.mpf("0.3"), mp.mpf(1), mp.mpf(d) / k, mp.mpf(7)]:
            lhs = S2PI * o.EB(lambda B: (2 * sig2 * B + 1) ** -0.5 - 2 * (sig2 * B + 2) ** -0.5 + 3 ** -0.5)
            rhs = Ss + 2 * mp.quad(lambda s: (mp.exp(-sig2 * s * s / 2) - o.psi(s)) ** 2 * o.D(s), GRID)
            check(f"Pythagoras N(0,{mp.nstr(sig2,4)}P) k={k} d={d}", close(lhs, rhs, 1e-8),
                  f"lhs={mp.nstr(lhs, 14)} rhs={mp.nstr(rhs, 14)}")
            if lhs < Ss - 1e-12:
                CEX.append(("gaussian below S*", k, d, sig2))
        if k <= 7:
            # (b) two-point law (delta_p + delta_-p)/2 and (c) point mass delta_p, p in V, |p| = rho.
            # <u,p> = rho*u_1 with u_1^2 ~ Beta(1/2,(d-1)/2): LHS does not use k at all.
            for rho in [mp.mpf("0.8"), mp.mpf("2.5")]:
                half, dm1 = mp.mpf(1) / 2, mp.mpf(d - 1) / 2
                lhs2 = o.EB(lambda B: S2PI * (1 + mp.exp(-2 * rho ** 2 * B)) / 2
                            - 2 * mp.sqrt(mp.pi) * mp.exp(-rho ** 2 * B / 4), half, dm1) + mp.sqrt(2 * mp.pi / 3)
                rhs2 = Ss + 2 * mp.quad(lambda s: ((1 + o.jv(2 * s * rho)) / 2 - 2 * o.psi(s) * o.jv(s * rho)
                                                   + o.psi(s) ** 2) * o.D(s), GRID)
                check(f"Pythagoras two-point rho={rho} k={k} d={d}", close(lhs2, rhs2, 1e-7),
                      f"lhs={mp.nstr(lhs2, 14)} rhs={mp.nstr(rhs2, 14)}")
                lhs1 = o.EB(lambda B: S2PI - 2 * mp.sqrt(mp.pi) * mp.exp(-rho ** 2 * B / 4), half, dm1) \
                    + mp.sqrt(2 * mp.pi / 3)
                rhs1 = Ss + 2 * mp.quad(lambda s: (1 - 2 * o.psi(s) * o.jv(s * rho) + o.psi(s) ** 2) * o.D(s), GRID)
                check(f"Pythagoras point mass (complex cf) rho={rho} k={k} d={d}", close(lhs1, rhs1, 1e-7),
                      f"lhs={mp.nstr(lhs1, 14)} rhs={mp.nstr(rhs1, 14)}")
                if min(lhs1, lhs2) < Ss - 1e-12:
                    CEX.append(("discrete below S*", k, d, rho))

    # raw Monte Carlo over u in S^{d-1} (no Beta reduction at all), anisotropic Gaussian on V
    print("== T2b: raw Monte Carlo over u on S^{d-1}, anisotropic Gaussian in V (k=2)")
    for (k, d, s1, s2) in sub([(2, 3, 0.5, 3.0), (2, 5, 2.0, 1.0)]):
        o = Obj(k, d)
        Ss = o.Sstar()
        u = rng.standard_normal((2_000_000, d))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        q = s1 * u[:, 0] ** 2 + s2 * u[:, 1] ** 2
        vals = np.sqrt(2 * np.pi) * ((2 * q + 1) ** -0.5 - 2 * (q + 2) ** -0.5 + 3 ** -0.5)
        lhs, se = vals.mean(), vals.std() / np.sqrt(len(vals))
        mp.mp.dps = 15
        inner = lambda s: mp.quad(lambda th: (mp.exp(-s * s * (s1 * mp.cos(th) ** 2 + s2 * mp.sin(th) ** 2) / 2)
                                              - o.psi(s)) ** 2, [0, mp.pi / 2]) / (mp.pi / 2)
        rhs = Ss + 2 * mp.quad(lambda s: inner(s) * o.D(s), GRID)
        mp.mp.dps = 20
        check(f"Pythagoras anisotropic N(0,diag({s1},{s2})) k={k} d={d} (MC)", abs(lhs - float(rhs)) < 5 * se + 1e-9,
              f"lhsMC={lhs:.7f}+-{se:.1e} rhs={float(rhs):.7f}")
        if lhs < float(Ss) - 6 * se:
            CEX.append(("aniso gaussian below S*", k, d))

# ---------------------------------------------------------------- T3 is psi* a characteristic function?
if on("T3"):
    print("== T3: is s -> psi*(|eta|) a characteristic function, T >= 1, atom, complete monotonicity")
    for (k, d) in sub(CASES[:11]):
        o = Obj(k, d)
        # R(x) = ell(x)/ell(x/2) must be completely monotone with R(0+) = 1
        ok = True
        worst = ""
        for x in [mp.mpf("0.02"), mp.mpf("0.3"), mp.mpf(1), mp.mpf(4), mp.mpf(15)]:
            for n in range(0, 7):
                dn = mp.diff(o.R, x, n)
                if (-1) ** n * dn < -mp.mpf(10) ** -12:
                    ok = False
                    worst = f"x={x} n={n} val={mp.nstr(dn, 8)}"
        check(f"(-1)^n R^(n) >= 0, n<=6, k={k} d={d}", ok, worst)
        lim0 = o.R(mp.mpf(10) ** -12)
        check(f"R(0+) -> 1 k={k} d={d}", abs(lim0 - 1) < (0.1 if k == 1 else 1e-4), f"R(1e-12)={mp.nstr(lim0, 10)}")
        # Bochner: random points of R^k, matrix psi*(|eta_i-eta_j|) must be PSD
        pts = rng.standard_normal((40, k)) * rng.choice([0.2, 1.0, 4.0], size=(40, 1))
        M = np.array([[float(o.psi(mp.mpf(float(np.linalg.norm(pts[i] - pts[j]))))) for j in range(40)]
                      for i in range(40)])
        ev = np.linalg.eigvalsh(M).min()
        check(f"Bochner PSD (40 random pts in R^{k}) d={d}", ev > -1e-9, f"min eig={ev:.3e}")

    # inverse Laplace of R(x) - 2^{-b}: density of (T-1)/2 away from the atom, must be >= 0
    print("== T3b: numerical inverse Laplace transform of R (density of (T-1)/2 must be >= 0)")
    for (k, d) in sub([(1, 2), (2, 3), (1, 3), (3, 7), (4, 5), (4, 9)]):
        o = Obj(k, d)
        atom = mp.mpf(2) ** (-o.b)
        r200, r800 = o.R(mp.mpf(200)), o.R(mp.mpf(800))
        check(f"R(x) -> 2^-b (atom of T at 1) k={k} d={d}", abs(r800 / atom - 1) < 0.02 and abs(r800 - atom) < abs(r200 - atom),
              f"R(200)={mp.nstr(r200, 8)} R(800)={mp.nstr(r800, 8)} 2^-b={mp.nstr(atom, 8)}")
        mp.mp.dps = 25
        vals = []
        for tau in [0.05, 0.2, 0.5, 1, 2, 5, 12]:
            try:
                vals.append(mp.invertlaplace(lambda x: o.R(x) - atom, tau, method="talbot"))
            except Exception as e:  # noqa
                vals.append(mp.nan)
        mp.mp.dps = 20
        good = [v for v in vals if not mp.isnan(v)]
        check(f"inverse Laplace density >= 0 k={k} d={d}", len(good) >= 5 and all(mp.re(v) > -1e-8 for v in good),
              " ".join(mp.nstr(mp.re(v), 5) for v in good))

# ---------------------------------------------------------------- T4 S(mu*) = S*, recomputed from the raw definition
if on("T4"):
    print("== T4: S(mu*) from the definition (E over |Pu|^2) equals the closed form S*")
    mp.mp.dps = 12
    for (k, d) in sub([(1, 2), (2, 3), (4, 9)]):
        o = Obj(k, d)
        inner = lambda B: 2 * mp.quad(lambda t: (o.psi(t * mp.sqrt(B)) - mp.exp(-t * t / 2)) ** 2 * mp.exp(-t * t / 2),
                                      [0, 0.5, 1, 2, 4, 9])
        val = o.EB(inner)
        check(f"S(mu*) = S* k={k} d={d}", close(val, o.Sstar(), 1e-7), f"{mp.nstr(val, 12)} vs {mp.nstr(o.Sstar(), 12)}")
    mp.mp.dps = 20


# ---------------------------------------------------------------- double precision quadrature for B = |Pu|^2
_GL = {}


def beta_nodes(k, d, n=3000):
    """B = sin^2(phi), density prop. to sin^{k-1} cos^{d-k-1} on [0,pi/2] (smooth)."""
    if n not in _GL:
        _GL[n] = np.polynomial.legendre.leggauss(n)
    x, w = _GL[n]
    phi = (x + 1) * np.pi / 4
    dens = np.sin(phi) ** (k - 1) * np.cos(phi) ** (d - k - 1)
    W = w * dens
    return np.sin(phi) ** 2, W / W.sum()


def simplex_qp(K, c, w0=None, iters=1500):
    """min w'Kw - 2c'w on the simplex.  Returns (value, w).  Value is exact for returned w."""
    n = len(c)
    w = np.full(n, 1.0 / n) if w0 is None else w0
    f = lambda w: w @ K @ w - 2 * c @ w
    g = lambda w: 2 * (K @ w) - 2 * c
    res = so.minimize(f, w, jac=g, method="SLSQP", bounds=[(0, 1)] * n,
                      constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)}],
                      options={"maxiter": iters, "ftol": 1e-15})
    w = np.clip(res.x, 0, None)
    w /= w.sum()
    return f(w), w


# ---------------------------------------------------------------- T5 try to beat S* with Gaussian scale mixtures
if on("T5"):
    print("== T5: QP over mixtures sum_i w_i N(0, tau_i P), tau grid includes tau < 1 (tests 'T >= 1' and the floor)")
    C3 = float(mp.sqrt(2 * mp.pi / 3))
    for (k, d) in sub([(1, 2), (1, 3), (2, 3), (3, 4), (1, 10), (2, 5), (3, 7), (4, 5), (4, 9), (5, 6), (7, 20), (16, 64),
                   (1, 200), (199, 200), (63, 64)]):
        B, W = beta_nodes(k, d)
        # k = 1: mu* has a log-heavy tail, so the scale grid must reach far (see extra_checks.py (b))
        tmax = 1e8 if k == 1 else 3000
        tau = np.concatenate([[0.0, 0.25, 0.5, 0.75, 0.9], 1 + np.concatenate([[0], np.geomspace(0.02, tmax, 80)])])
        Kq = np.sqrt(2 * np.pi) * np.einsum("m,mij->ij", W, (1 + B[:, None, None] * (tau[None, :, None] + tau[None, None, :])) ** -0.5)
        cq = np.sqrt(2 * np.pi) * ((2 + np.outer(B, tau)) ** -0.5 * W[:, None]).sum(0)
        val, w = simplex_qp(Kq, cq)
        Smix = val + C3
        Ss = float(Obj(k, d).Sstar()) if d <= 64 else None
        below1 = w[tau < 1].sum()
        at1 = w[np.isclose(tau, 1.0)].sum()
        if Ss is not None:
            check(f"mixture QP >= S* and close, k={k} d={d}", Ss - 1e-10 <= Smix <= Ss + 1e-3,
                  f"minQP={Smix:.10f} S*={Ss:.10f} gap={Smix-Ss:.2e} mass(tau<1)={below1:.1e} mass(tau=1)={at1:.4f} 2^-b={2**(-(d-k)/2):.4f}")
            if Smix < Ss - 1e-10:
                CEX.append(("mixture below S*", k, d, Smix, Ss))
        else:
            print(f"      (info, no S*) k={k} d={d} minQP={Smix:.10f} mass(tau<1)={below1:.1e} mass(tau=1)={at1:.4f}")
        # best single Gaussian must be strictly worse than the best mixture (claim iii)
        best_g = min(np.sqrt(2 * np.pi) * float((W * ((2 * t * B + 1) ** -0.5 - 2 * (t * B + 2) ** -0.5 + 3 ** -0.5)).sum())
                     for t in np.geomspace(0.01, 1000, 4000))
        if Ss is not None:
            check(f"best isotropic Gaussian strictly above S*, k={k} d={d}", best_g > Ss + 1e-9,
                  f"bestGauss={best_g:.10f} excess={best_g-Ss:.3e}")

# ---------------------------------------------------------------- T6 unstructured discrete measures on a line (k=1)
if on("T6"):
    print("== T6: QP over arbitrary discrete measures on a line V (k=1): atoms on a nonuniform grid, + shift m (claim iv)")
    for d in [2, 3, 6]:
        k = 1
        o = Obj(k, d)
        Ss = float(o.Sstar())
        B, W = beta_nodes(k, d, 3000)
        zpos = np.concatenate([[0.0], np.geomspace(0.05, 150, 70)])
        z = np.concatenate([-zpos[:0:-1], zpos])
        dz = z[:, None] - z[None, :]
        Kz = np.zeros_like(dz)
        for i0 in range(0, len(B), 200):
            Kz += np.tensordot(W[i0:i0 + 200], np.exp(-0.5 * B[i0:i0 + 200, None, None] * dz[None] ** 2), axes=1)
        Kz *= np.sqrt(2 * np.pi)
        for m in [0.0, 0.3, 1.0, 3.0]:
            if m == 0.0:
                cz = np.sqrt(np.pi) * (W[:, None] * np.exp(-0.25 * np.outer(B, z ** 2))).sum(0)
            else:
                # u = (sqrt(B) * sign, sqrt(1-B) * w), w unit in V^perp (dim d-1); <u,m> = |m| sqrt(1-B) w_1
                if d - 1 == 1:
                    c1, Wc = np.array([1.0]), np.array([1.0])            # w_1 = +-1, cos even
                else:
                    c1, Wc = beta_nodes(1, d - 1, 300)                   # w_1^2 ~ Beta(1/2,(d-2)/2)
                # E cos(t(a z + b m)) over independent signs = cos(t a z) cos(t b m); int cos cos e^{-t^2} dt
                A = np.sqrt(B)[:, None] * z[None, :]                                   # (nB, nz)
                cz = np.zeros(len(z))
                for jc in range(len(c1)):
                    Bm = (m * np.sqrt(1 - B) * np.sqrt(c1[jc]))[:, None]               # (nB, 1)
                    term = 0.5 * np.sqrt(np.pi) * (np.exp(-0.25 * (A - Bm) ** 2) + np.exp(-0.25 * (A + Bm) ** 2))
                    cz += Wc[jc] * (W[:, None] * term).sum(0)
            val, w = simplex_qp(Kz, cz)
            Sd = val + C3
            tol_close = 5e-3
            ok = Sd >= Ss - 1e-9 and (m > 0 or Sd <= Ss + tol_close)
            check(f"discrete QP on {'V' if m == 0 else f'm+V, |m|={m}'} (k=1,d={d}) >= S*", ok,
                  f"minQP={Sd:.9f} S*={Ss:.9f} gap={Sd-Ss:.2e}")
            if Sd < Ss - 1e-9:
                CEX.append(("discrete QP below S*", k, d, m, Sd, Ss))

# ---------------------------------------------------------------- T7 second moments (iii)
if on("T7"):
    print("== T7: covariance (d-3)/(k-3) P for k>=4; infinite second moment for k<=3")
    for (k, d) in [(4, 5), (4, 9), (5, 6), (7, 20), (16, 64), (6, 7)]:
        o = Obj(k, d)
        mp.mp.dps = 40
        # psi*(s) = E exp(-s^2 T/2)  =>  E T = lim 2(1-psi*(s))/s^2 ; use Richardson on tiny s (k=4,5: slow convergence)
        ET_claim = mp.mpf(d - 3) / (k - 3)
        # exact route: E(T-1) = -2 R'(0+) ; R'(0) via derivative at tiny x
        est = [2 * (1 - o.psi(s)) / s ** 2 for s in [mp.mpf("1e-3"), mp.mpf("1e-5"), mp.mpf("1e-7")]]
        mp.mp.dps = 20
        tol = 2e-2 if k <= 5 else 1e-4
        check(f"E T -> (d-3)/(k-3) k={k} d={d}", abs(est[-1] - ET_claim) < tol * ET_claim and ET_claim > mp.mpf(d) / k,
              f"2(1-psi*)/s^2 at s=1e-3,1e-5,1e-7: {[mp.nstr(e, 9) for e in est]} claim={mp.nstr(ET_claim, 9)} d/k={d/k:.4f}")
    for (k, d) in [(1, 2), (1, 5), (2, 3), (2, 8), (3, 4), (3, 10)]:
        o = Obj(k, d)
        mp.mp.dps = 40
        est = [2 * (1 - o.psi(s)) / s ** 2 for s in [mp.mpf("1e-2"), mp.mpf("1e-4"), mp.mpf("1e-8"), mp.mpf("1e-14")]]
        mp.mp.dps = 20
        check(f"second moment diverges k={k} d={d}", est[0] < est[1] < est[2] < est[3] and est[3] > 1.5 * est[0],
              f"2(1-psi*)/s^2: {[mp.nstr(e, 7) for e in est]}")

# ---------------------------------------------------------------- T8 affine subspaces (iv): Gaussians and point masses on m+V
if on("T8"):
    print("== T8: (iv) shifted laws on m + V, m perp V: N(m, tau P), delta_m, grid search for the smallest S")
    for (k, d) in [(1, 2), (1, 3), (2, 3), (2, 5), (4, 9), (3, 4), (8, 9)]:
        Ss = float(Obj(k, d).Sstar())
        B, W = beta_nodes(k, d, 3000)
        if d - k == 1:
            c1, Wc = np.array([1.0]), np.array([1.0])
        else:
            c1, Wc = beta_nodes(1, d - k, 300)
        um2 = (1 - B)[:, None] * c1[None, :]                    # <u, m/|m|>^2
        best = (np.inf, None)
        for tau in np.concatenate([[0.0], np.geomspace(0.05, 200, 60)]):
            al = 1 + tau * B / 2
            base = np.sqrt(2 * np.pi) * (W * (2 * tau * B + 1) ** -0.5).sum() + C3
            for m in [0.0, 0.05, 0.2, 0.5, 1.0, 2.0, 5.0]:
                cross = 2 * np.einsum("b,bc,c->", W * np.sqrt(np.pi / al), np.exp(-m * m * um2 / (4 * al[:, None])), Wc)
                S = base - cross
                if m > 0 and S < best[0]:
                    best = (S, (tau, m))
        check(f"shifted Gaussians N(m,tau P) on m+V >= S*, k={k} d={d}", best[0] >= Ss - 1e-10,
              f"min over grid={best[0]:.9f} at (tau,|m|)={best[1]} S*={Ss:.9f}")
        if best[0] < Ss - 1e-10:
            CEX.append(("shifted gaussian below S*", k, d, best))

print(f"\nTOTAL tests run: {NT}   failed: {len(FAILS)}   counterexamples: {len(CEX)}   time {time.time()-T0:.0f}s")
for f in FAILS:
    print("  FAILED:", f)
for c in CEX:
    print("  COUNTEREXAMPLE:", c)
sys.exit(0)
