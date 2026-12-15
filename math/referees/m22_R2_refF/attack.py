#!/usr/bin/env python3
"""Referee refF attack on m22/R2, written from SETTING+STATEMENT only (before reading proof / author check).

T1  high-precision (mpmath, 40 digits) finite-difference gradient of B -> L(f_B) at B=0 for random PSD (E,K),
    incl. singular K, K=0, d=1..7, extreme alpha/mu/nu; compare with the gradient implied by (i),(ii).
T2  exact symbolic check (sympy) of the gradient for d=2.
T3  'iff' both ways on realisable instances: actual (z,z') samples, E,K computed from data.
T4  genuine stationary points: f = A h(x) (h = identity, or fixed random tanh trunk), empirical distributions,
    exchangeable and non-exchangeable, d<p, d=p, d>p; minima via BFGS and saddles via root-finding on the
    A-gradient from random starts. Check (i)-(v) at each.
T5  jointly trained nonlinear trunk (A and W both stationary, numerical optimisation).
T6  collapse corollary: exchangeable data whose max directional correlation is below threshold; search for
    non-collapsed stationary points.
T7  boundary cases: r=1 direction, kappa=1 exactly, threshold exactly, psi monotonicity, bounds.
"""
import sys, itertools, math
import numpy as np
import mpmath as mp
import sympy as sp
from scipy import optimize, linalg

rng = np.random.default_rng(20261215)
TESTS = 0
FAILS = []

def record(ok, name, detail=""):
    global TESTS
    TESTS += 1
    if not ok:
        FAILS.append((name, detail))
        print("  FAIL", name, detail)

# ---------------------------------------------------------------- T1
mp.mp.dps = 40
def mp_rand_psd(d, rank):
    G = mp.matrix(d, rank)
    for i in range(d):
        for j in range(rank):
            G[i, j] = mp.mpf(float(rng.normal()))
    return G * G.T if rank > 0 else mp.zeros(d, d)

def L_cr_mp(E, K, mu, al):
    d = E.rows
    return sum(E[i, i] for i in range(d)) - mu / 2 * mp.log(mp.det(mp.eye(d) + al * K))
def L_mo_mp(E, K, nu):
    d = E.rows
    D = K - mp.eye(d)
    return sum(E[i, i] for i in range(d)) + nu * sum(D[i, j] ** 2 for i in range(d) for j in range(d))

def fd_grad(Lfun, E, K):
    d = E.rows
    h = mp.mpf(10) ** (-12)
    G = mp.zeros(d, d)
    for i in range(d):
        for j in range(d):
            vals = []
            for s in (+1, -1):
                T = mp.eye(d)
                T[i, j] += s * h
                vals.append(Lfun(T * E * T.T, T * K * T.T))
            G[i, j] = (vals[0] - vals[1]) / (2 * h)
    return G

def t1():
    worst = mp.mpf(0)
    for trial in range(60):
        d = int(rng.integers(1, 8))
        rk = int(rng.integers(0, d + 1))           # includes K = 0 and singular K
        K = mp_rand_psd(d, rk) * mp.mpf(10) ** int(rng.integers(-3, 3))
        E = mp_rand_psd(d, int(rng.integers(0, d + 1)))
        mu = mp.mpf(10) ** float(rng.uniform(-3, 3)); al = mp.mpf(10) ** float(rng.uniform(-3, 3))
        nu = mp.mpf(10) ** float(rng.uniform(-3, 3))
        I = mp.eye(d)
        Gcr = fd_grad(lambda e, k: L_cr_mp(e, k, mu, al), E, K)
        Gcr_claim = 2 * (E - mu * al / 2 * K * mp.inverse(I + al * K))
        Gmo = fd_grad(lambda e, k: L_mo_mp(e, k, nu), E, K)
        Gmo_claim = 2 * (E - 2 * nu * K * (I - K))
        for G, Gc, nm in ((Gcr, Gcr_claim, "cr"), (Gmo, Gmo_claim, "mo")):
            scale = 1 + mp.norm(Gc)
            err = mp.norm(G - Gc) / scale
            worst = max(worst, err)
            record(err < mp.mpf(10) ** (-15), "T1 grad " + nm, f"d={d} rk={rk} relerr={mp.nstr(err,5)}")
    print("T1 worst relative gradient error (40-digit FD):", mp.nstr(worst, 5))

# ---------------------------------------------------------------- T2
def t2():
    d = 2
    e11, e12, e22, k11, k12, k22, mu, al, nu = sp.symbols("e11 e12 e22 k11 k12 k22 mu alpha nu", real=True)
    E = sp.Matrix([[e11, e12], [e12, e22]]); K = sp.Matrix([[k11, k12], [k12, k22]])
    B = sp.Matrix(2, 2, sp.symbols("b0:4"))
    T = sp.eye(2) + B
    EB = T * E * T.T; KB = T * K * T.T
    Lcr = EB.trace() - mu / 2 * sp.log((sp.eye(2) + al * KB).det())
    D = KB - sp.eye(2)
    Lmo = EB.trace() + nu * sum(D[i, j] ** 2 for i in range(2) for j in range(2))
    zero = {b: 0 for b in B}
    Gcr = sp.Matrix(2, 2, lambda i, j: sp.diff(Lcr, B[i, j]).subs(zero))
    Gmo = sp.Matrix(2, 2, lambda i, j: sp.diff(Lmo, B[i, j]).subs(zero))
    Ccr = 2 * (E - mu * al / 2 * K * (sp.eye(2) + al * K).inv())
    Cmo = 2 * (E - 2 * nu * K * (sp.eye(2) - K))
    r1 = sp.simplify(Gcr - Ccr); r2 = sp.simplify(Gmo - Cmo)
    record(r1 == sp.zeros(2, 2), "T2 symbolic cr d=2", str(r1))
    record(r2 == sp.zeros(2, 2), "T2 symbolic mo d=2", str(r2))
    print("T2 symbolic d=2: cr residual", r1.tolist(), " mo residual", r2.tolist())

# ---------------------------------------------------------------- data helpers
def make_features(N, n, p, trunk, exch, mean_shift=True):
    """return H, Hp (N' x p) feature matrices for the two views."""
    X = rng.normal(size=(N, n)) @ rng.normal(size=(n, n))
    if mean_shift:
        X = X + rng.normal(size=(1, n))
    rho = rng.uniform(0.2, 0.98, size=n)
    Xp = X * rho + rng.normal(size=(N, n)) * np.sqrt(1 - rho ** 2) * rng.uniform(0.3, 2.0)
    if not exch and mean_shift:
        Xp = Xp + 0.3 * rng.normal(size=(1, n))     # non-exchangeable: different means too
    if exch:
        X, Xp = np.vstack([X, Xp]), np.vstack([Xp, X])  # symmetrised empirical law => exactly exchangeable
    if trunk == "id":
        H, Hp = X, Xp
    else:
        W = rng.normal(size=(n, p)) / np.sqrt(n); c = rng.normal(size=(1, p))
        H, Hp = np.tanh(X @ W + c), np.tanh(Xp @ W + c)
    return H, Hp

def moments(Z, Zp):
    N = Z.shape[0]
    Dm = Z - Zp
    E = Dm.T @ Dm / N
    Zc = Z - Z.mean(0)
    K = Zc.T @ Zc / N
    return E, K

class Lin:
    """L(A) for f = A h, losses 'cr' or 'mo' on the empirical distribution."""
    def __init__(self, H, Hp, d, loss, par):
        self.M, self.C = moments(H, Hp)
        self.H, self.Hp = H, Hp
        self.d, self.p, self.loss, self.par = d, H.shape[1], loss, par
    def EK(self, A):
        return A @ self.M @ A.T, A @ self.C @ A.T
    def val(self, a):
        A = a.reshape(self.d, self.p); E, K = self.EK(A); I = np.eye(self.d)
        if self.loss == "cr":
            mu, al = self.par
            return np.trace(E) - mu / 2 * np.linalg.slogdet(I + al * K)[1]
        nu, = self.par
        return np.trace(E) + nu * np.sum((K - I) ** 2)
    def grad(self, a):
        A = a.reshape(self.d, self.p); E, K = self.EK(A); I = np.eye(self.d)
        if self.loss == "cr":
            mu, al = self.par
            G = 2 * A @ self.M - mu * al * np.linalg.solve(I + al * K, A @ self.C)
        else:
            nu, = self.par
            G = 2 * A @ self.M + 4 * nu * (K - I) @ A @ self.C
        return G.ravel()

def check_claims(E, K, loss, par, exch, Z=None, Zp=None, tag="", tol=1e-7):
    d = K.shape[0]; I = np.eye(d)
    sc = 1 + np.linalg.norm(E) + np.linalg.norm(K)
    kap = np.clip(np.linalg.eigvalsh((K + K.T) / 2), 0, None)
    if loss == "cr":
        mu, al = par
        R = E - mu * al / 2 * K @ np.linalg.inv(I + al * K)
        record(np.linalg.norm(R) / sc < tol, "(i) identity " + tag, f"res={np.linalg.norm(R)/sc:.2e}")
        record(np.linalg.norm(E @ K - K @ E) / sc ** 2 < tol, "(iii) commute " + tag)
        ev_claim = np.sort(mu / 2 * al * kap / (1 + al * kap))
        record(np.allclose(np.sort(np.linalg.eigvalsh(E)), ev_claim, atol=tol * sc), "(iii) eig " + tag)
        record(np.all(np.linalg.eigvalsh(E) < mu / 2), "(iii) eig<mu/2 " + tag)
        Lp = np.trace(E)
        record(abs(Lp - ev_claim.sum()) < tol * sc and Lp < mu * d / 2, "(iii) Lpred " + tag)
        Lval = Lp - mu / 2 * np.linalg.slogdet(I + al * K)[1]
        psi = mu / 2 * (al * kap / (1 + al * kap) - np.log1p(al * kap))
        record(abs(Lval - psi.sum()) < tol * sc * 10, "(iii) Lcr=sum psi " + tag, f"{Lval} vs {psi.sum()}")
    else:
        nu, = par
        R = E - 2 * nu * K @ (I - K)
        record(np.linalg.norm(R) / sc < tol, "(ii) identity " + tag, f"res={np.linalg.norm(R)/sc:.2e}")
        record(np.linalg.norm(E @ K - K @ E) / sc ** 2 < tol, "(iv) commute " + tag)
        record(kap.max() <= 1 + 1e-6, "(iv) kappa<=1 " + tag, f"kmax={kap.max()}")
        Lp = np.trace(E)
        record(abs(Lp - 2 * nu * np.sum(kap * (1 - kap))) < tol * sc * 10 and Lp <= nu * d / 2 + 1e-7, "(iv) Lpred " + tag)
        Lval = Lp + nu * np.sum((K - I) ** 2)
        record(abs(Lval - nu * (d - np.sum(K ** 2))) < tol * sc * 10, "(iv) Lmo value " + tag)
    if exch and Z is not None:
        w, V = np.linalg.eigh((K + K.T) / 2)
        for k_, u in zip(w, V.T):
            if k_ < 1e-5:
                continue
            y, yp = Z @ u, Zp @ u
            r = np.mean((y - y.mean()) * (yp - yp.mean())) / np.sqrt(y.var() * yp.var())
            if loss == "cr":
                mu, al = par
                ok = (1 - mu * al / 4 < r + 1e-9) and (r < 1) and abs(k_ - (mu / (4 * (1 - r)) - 1 / al)) < 1e-5 * (1 + k_) / max(1 - r, 1e-3)
            else:
                nu, = par
                ok = (r > 1 - nu - 1e-9) and abs(k_ - (1 - (1 - r) / nu)) < 1e-5 / min(nu, 1)
            record(ok, "(v) level law " + tag, f"kappa={k_:.6g} r={r:.6g} par={par}")

# ---------------------------------------------------------------- T3
def t3():
    for trial in range(40):
        d = int(rng.integers(1, 6)); N = int(rng.integers(3, 40))
        Z = rng.normal(size=(N, d)); Zp = Z + rng.normal(size=(N, d)) * rng.uniform(0, 2)
        E, K = moments(Z, Zp); I = np.eye(d)
        mu, al, nu = rng.uniform(0.1, 5, 3)
        # direction "<=": plug E from the formula into gradient => 0 (already T1); direction "=>": a random
        # realisable (E,K) violates the identity and the FD gradient of the *data-level* loss is non-zero.
        def Ldata(b, loss):
            T = I + b.reshape(d, d)
            e, k = moments(Z @ T.T, Zp @ T.T)
            if loss == "cr":
                return np.trace(e) - mu / 2 * np.linalg.slogdet(I + al * k)[1]
            return np.trace(e) + nu * np.sum((k - I) ** 2)
        for loss, claim in (("cr", 2 * (E - mu * al / 2 * K @ np.linalg.inv(I + al * K))), ("mo", 2 * (E - 2 * nu * K @ (I - K)))):
            g = optimize.approx_fprime(np.zeros(d * d), lambda b: Ldata(b, loss), 1e-6).reshape(d, d)
            record(np.linalg.norm(g - claim) < 2e-4 * (1 + np.linalg.norm(claim)), "T3 data-level gradient " + loss,
                   f"{np.linalg.norm(g-claim):.2e}")
    print("T3 done")

# ---------------------------------------------------------------- T4
def find_stationary(obj, n_starts, method):
    out = []
    for s in range(n_starts):
        a0 = rng.normal(size=obj.d * obj.p) * rng.choice([0.05, 0.5, 2.0])
        try:
            if method == "min":
                res = optimize.minimize(obj.val, a0, jac=obj.grad, method="BFGS", options={"gtol": 1e-11, "maxiter": 5000})
                a = res.x
            else:
                res = optimize.least_squares(obj.grad, a0, xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=4000)
                a = res.x
        except Exception as ex:
            continue
        # polish with a few Newton-like LSQ steps
        gn = np.linalg.norm(obj.grad(a))
        if gn > 1e-9:
            try:
                a = optimize.least_squares(obj.grad, a, xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=2000).x
            except Exception:
                pass
            gn = np.linalg.norm(obj.grad(a))
        if gn < 1e-9 and np.all(np.isfinite(a)):
            out.append(a.reshape(obj.d, obj.p))
    return out

def t4():
    nstat = 0; ranks = {}; ncoll = 0
    configs = list(itertools.product(["cr", "mo"], [True, False], ["id", "tanh"], [(1, 3), (2, 2), (2, 4), (3, 5), (4, 3), (6, 4)]))
    for loss, exch, trunk, (d, p) in configs:
        H, Hp = make_features(N=int(rng.integers(30, 200)), n=p, p=p, trunk=trunk, exch=exch)
        par = (float(rng.uniform(1, 8)), float(rng.uniform(0.5, 6))) if loss == "cr" else (float(rng.uniform(0.3, 4)),)
        obj = Lin(H, Hp, d, loss, par)
        pts = find_stationary(obj, 4, "min") + find_stationary(obj, 8, "root")
        for A in pts:
            Z, Zp = H @ A.T, Hp @ A.T
            E, K = moments(Z, Zp)
            rk = int(np.sum(np.linalg.eigvalsh(K) > 1e-6)); ranks[rk] = ranks.get(rk, 0) + 1
            ncoll += (rk == 0)
            check_claims(E, K, loss, par, exch, Z, Zp, tag=f"{loss} exch={exch} {trunk} d={d} p={p} rk={rk}")
            nstat += 1
    print(f"T4 stationary points examined: {nstat}; rank(K) histogram {ranks}")

# ---------------------------------------------------------------- T5
def t5():
    cnt = 0
    for loss in ("cr", "mo"):
        for exch in (True, False):
            n, p, d = 3, 3, 2
            X = rng.normal(size=(40, n)); Xp = 0.8 * X + 0.6 * rng.normal(size=(40, n))
            if exch:
                X, Xp = np.vstack([X, Xp]), np.vstack([Xp, X])
            par = (4.0, 2.0) if loss == "cr" else (1.5,)
            I = np.eye(d)
            def L(theta):
                A = theta[:d * p].reshape(d, p); W = theta[d * p:d * p + n * p].reshape(n, p); c = theta[d * p + n * p:]
                Z, Zp = np.tanh(X @ W + c) @ A.T, np.tanh(Xp @ W + c) @ A.T
                E, K = moments(Z, Zp)
                wd = 1e-3 * np.sum(W ** 2)        # penalty not depending on A (allowed by the Remark)
                if loss == "cr":
                    return np.trace(E) - par[0] / 2 * np.linalg.slogdet(I + par[1] * K)[1] + wd
                return np.trace(E) + par[0] * np.sum((K - I) ** 2) + wd
            best = None
            for rs in range(6):
                th = rng.normal(size=d * p + n * p + p) * 0.7
                for rep in range(4):
                    th = optimize.minimize(L, th, method="BFGS", options={"gtol": 1e-10, "maxiter": 4000}).x
                g_ = np.linalg.norm(optimize.approx_fprime(th, L, 1e-7))
                if best is None or g_ < best[0]:
                    best = (g_, th)
                if g_ < 1e-5:
                    break
            th = best[1]
            A = th[:d * p].reshape(d, p); W = th[d * p:d * p + n * p].reshape(n, p); c = th[d * p + n * p:]
            Z, Zp = np.tanh(X @ W + c) @ A.T, np.tanh(Xp @ W + c) @ A.T
            E, K = moments(Z, Zp)
            gn = np.linalg.norm(optimize.approx_fprime(th, L, 1e-7))
            if gn < 1e-4:
                check_claims(E, K, loss, par, exch, Z, Zp, tag=f"T5 joint {loss} exch={exch}", tol=1e-4)
                cnt += 1
            else:
                print("  T5: optimiser did not converge (|grad|=%.2e), skipped" % gn)
    print("T5 jointly-trained nonlinear stationary points examined:", cnt)

# ---------------------------------------------------------------- T6
def t6():
    found_noncollapsed = 0; examined = 0
    for loss in ("cr", "mo"):
        for d, p in ((1, 2), (2, 3), (3, 3)):
            H, Hp = make_features(N=120, n=p, p=p, trunk="id", exch=True, mean_shift=False)
            M, C = moments(H, Hp)
            Hc, Hpc = H - H.mean(0), Hp - Hp.mean(0)
            Cx = (Hc.T @ Hpc + Hpc.T @ Hc) / (2 * H.shape[0])
            rmax = linalg.eigh(Cx, C, eigvals_only=True).max()       # max over ALL linear directions of Corr(a.h, a.h')
            for margin in (0.0, 1e-6, 0.05):                         # threshold exactly at rmax, and above it
                thr = min(rmax + margin, 1.0)
                if loss == "cr":
                    al = 1.7; par = (4 * (1 - thr) / al, al)         # 1 - mu*al/4 = thr
                else:
                    par = (1 - thr,)                                 # 1 - nu = thr
                obj = Lin(H, Hp, d, loss, par)
                for A in find_stationary(obj, 3, "min") + find_stationary(obj, 6, "root"):
                    E, K = obj.EK(A); examined += 1
                    kmax = np.linalg.eigvalsh(K).max()
                    # at margin 0 kappa -> 0 with a degenerate (quartic) landscape, so allow a looser tolerance there
                    coll = kmax < (1e-3 if margin == 0.0 else 1e-6)
                    record(coll, f"(v) collapse corollary {loss} d={d} margin={margin}", f"kmax={kmax:.3e} rmax={rmax:.4f}")
                    found_noncollapsed += (not coll)
            # control: threshold BELOW rmax must admit a non-collapsed stationary point with the predicted level
            thr = rmax - 0.05
            par = (4 * (1 - thr) / 1.7, 1.7) if loss == "cr" else (1 - thr,)
            obj = Lin(H, Hp, d, loss, par)
            pts = find_stationary(obj, 4, "min")
            anynon = any(np.linalg.eigvalsh(obj.EK(A)[1]).max() > 1e-4 for A in pts)
            record(anynon, f"control: non-collapsed point exists below threshold {loss} d={d}")
            for A in pts:
                E, K = obj.EK(A)
                check_claims(E, K, loss, par, True, H @ A.T, Hp @ A.T, tag=f"T6 control {loss} d={d}")
    print(f"T6 collapse corollary: {examined} stationary points examined at/above threshold, non-collapsed found: {found_noncollapsed}")

# ---------------------------------------------------------------- T7
def t7():
    # psi strictly decreasing, psi(0)=0, high precision incl. tiny and huge arguments
    mp.mp.dps = 200   # NOTE: first run used 50 digits and 2 cases 'failed' by cancellation (psi ~ -(al k)^2/2 ~ 1e-60..1e-78
                      # below the 50-digit resolution of log(1+al k)); that was a referee precision artefact, see report.
    for mu, al in ((mp.mpf(1), mp.mpf(1)), (mp.mpf("1e-6"), mp.mpf("1e6")), (mp.mpf(37), mp.mpf("1e-9"))):
        psi = lambda k: mu / 2 * (al * k / (1 + al * k) - mp.log(1 + al * k))
        ks = [mp.mpf(0)] + [mp.mpf(10) ** e for e in range(-30, 31, 3)]
        vals = [psi(k) for k in ks]
        record(vals[0] == 0 and all(vals[i + 1] < vals[i] for i in range(len(vals) - 1)), "(iii) psi strictly decreasing", str(mu))
    mp.mp.dps = 50
    kk, mm, aa = sp.symbols("k mu alpha", positive=True)
    dpsi = sp.simplify(sp.diff(mm / 2 * (aa * kk / (1 + aa * kk) - sp.log(1 + aa * kk)), kk) + mm * aa ** 2 * kk / (2 * (1 + aa * kk) ** 2))
    record(dpsi == 0, "(iii) psi' = -mu alpha^2 k / (2 (1+alpha k)^2) symbolically", str(dpsi))
    # r = 1 direction (z = z' along a direction, exchangeable). cr: no stationary point with kappa>0 exists
    # (E_u = 0 forces kappa = 0), consistent with strict r<1. mo: kappa = 1 exactly.
    N = 50; x = rng.normal(size=(N, 1)); x = (x - x.mean()) / x.std()
    H, Hp = x, x.copy()
    for nu in (0.01, 1.0, 50.0):
        obj = Lin(H, Hp, 1, "mo", (nu,))
        for A in find_stationary(obj, 3, "min") + find_stationary(obj, 3, "root"):
            E, K = obj.EK(A)
            record(abs(K[0, 0]) < 1e-8 or abs(K[0, 0] - 1) < 1e-8, "(v) mo r=1 => kappa in {0,1}", f"{K[0,0]}")
    obj = Lin(H, Hp, 1, "cr", (2.0, 3.0))
    g_far = [obj.grad(np.array([a]))[0] for a in (1e-3, 1.0, 1e3, 1e6)]
    record(all(g < 0 for g in g_far), "(v) cr r=1: gradient never vanishes for a>0 (no stationary kappa>0)", str(g_far))
    # d=1 closed form across the whole (rho, mu, alpha) boundary region, 50 digits: stationary a^2 from solving
    # dL/da = 0 directly (independent derivation) vs claimed level law.
    for _ in range(200):
        rho = mp.mpf(float(rng.uniform(-0.999, 0.999999))); mu = mp.mpf(float(10 ** rng.uniform(-2, 2))); al = mp.mpf(float(10 ** rng.uniform(-2, 2)))
        nu = mp.mpf(float(10 ** rng.uniform(-2, 2)))
        # z = a x, z' = a x', Var x = Var x' = 1, Corr = rho, equal means:  E = 2 a^2 (1-rho), K = a^2
        dLcr = lambda a: 4 * a * (1 - rho) - mu * al * a / (1 + al * a * a)
        dLmo = lambda a: 4 * a * (1 - rho) + 4 * nu * (a * a - 1) * a
        k_cr = mu / (4 * (1 - rho)) - 1 / al
        k_mo = 1 - (1 - rho) / nu
        if k_cr > 0:
            record(abs(dLcr(mp.sqrt(k_cr))) < mp.mpf(10) ** (-40) and rho > 1 - mu * al / 4, "(v) d=1 cr level")
        else:
            # claim: only a=0 is stationary; sign of dL/da must be constant for a>0
            record(all(dLcr(mp.mpf(10) ** e) > 0 for e in range(-20, 21)) or k_cr == 0, "(v) d=1 cr collapse")
        if k_mo > 0:
            record(abs(dLmo(mp.sqrt(k_mo))) < mp.mpf(10) ** (-40) and rho > 1 - nu, "(v) d=1 mo level")
        else:
            record(all(dLmo(mp.mpf(10) ** e) > 0 for e in range(-20, 21)) or k_mo == 0, "(v) d=1 mo collapse")
    # non-exchangeable K=0: z constant c, z' has different mean -> E != 0, so K=0 is NOT output-stationary;
    # the statement only claims collapse-stationarity under exchangeability. Check consistency of (i) at K=0.
    E = np.array([[0.3]]); K = np.zeros((1, 1))
    record(not np.allclose(E, 0.5 * 2 * 3 * K / (1 + 3 * K)), "K=0, E!=0 correctly classified non-stationary by (i)")
    print("T7 done")

if __name__ == "__main__":
    for t in (t1, t2, t3, t4, t5, t6, t7):
        t()
    print("\nTOTAL TESTS:", TESTS, " FAILURES:", len(FAILS))
    for f in FAILS[:40]:
        print("  ", f)
