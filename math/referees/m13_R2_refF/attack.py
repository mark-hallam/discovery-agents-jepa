#!/usr/bin/env python3
"""Referee refF attack on m13/R2, written from SETTING+STATEMENT only (before reading proof / author's check).
Everything is computed from explicit finite (discrete, non-Gaussian) distributions or exact second moments."""
import numpy as np, scipy.linalg as sla, scipy.optimize as so, mpmath as mp, sys
rng = np.random.default_rng(20261215)
TESTS = 0; FAILS = []
def check(cond, name, detail=""):
    global TESTS
    TESTS += 1
    if not cond:
        FAILS.append((name, detail))
        print("FAIL", name, detail)

def sqrtm_pd(S):
    w, U = np.linalg.eigh(S); return (U*np.sqrt(w))@U.T, (U/np.sqrt(w))@U.T

def random_contraction(n, opnorm, symmetric=False):
    A = rng.standard_normal((n, n))
    if symmetric: A = (A + A.T)/2
    U, s, Vt = np.linalg.svd(A)
    s = s/s.max()*opnorm if s.max() > 0 else s
    if symmetric:
        w, Q = np.linalg.eigh(A); w = w/np.abs(w).max()*opnorm; return (Q*w)@Q.T
    return (U*s)@Vt

def make_instance(n, opnorm=None, symmetric=False, cond=None, K=None):
    """returns Sigma, C, K with joint covariance [[Sigma,C],[C^T,Sigma]] PSD."""
    if K is None:
        if opnorm is None: opnorm = rng.uniform(0, 1)
        K = random_contraction(n, opnorm, symmetric)
    A = rng.standard_normal((n, n)); S = A@A.T + 0.1*np.eye(n)
    if cond is not None:
        w, U = np.linalg.eigh(S); w = np.logspace(0, np.log10(cond), n); S = (U*w)@U.T
    Sh, Sih = sqrtm_pd(S)
    return S, Sh@K@Sh, K, Sh, Sih

def L_mom(W, P, S, C):
    PW = P@W
    return np.trace(PW@S@PW.T) - 2*np.trace(PW@C@W.T) + np.trace(W@S@W.T)

def FB(W, P, S, C, mu, al):
    d = W.shape[0]
    return L_mom(W, P, S, C) - 0.5*mu*np.linalg.slogdet(np.eye(d) + al*W@S@W.T)[1]
def FV(W, P, S, C, lam):
    d = W.shape[0]
    return L_mom(W, P, S, C) + lam*np.linalg.norm(W@S@W.T - np.eye(d), 'fro')**2

def Qmat(P, K):
    """matrix of Q_P on vec(V) (column stacking): Q = |PV|^2 + |V|^2 - 2 tr(P V K V^T)"""
    d = P.shape[0]; n = K.shape[0]
    M = np.kron(np.eye(n), P.T@P + np.eye(d)) - np.kron(K.T, P) - np.kron(K, P.T)
    return (M + M.T)/2
def kappa(P, K, vec=False):
    w, U = np.linalg.eigh(Qmat(P, K))
    if vec: return w[0], U[:, 0].reshape((P.shape[0], K.shape[0]), order='F')
    return w[0]

# ---------- 0. sanity: moment formulas vs an explicit discrete non-Gaussian distribution ----------
for trial in range(30):
    n = rng.integers(1, 5); d = rng.integers(1, 5); N = 40
    X = rng.exponential(size=(N, n))*rng.choice([-1, 1], size=(N, n))   # skewed heavy-ish
    Xp = X[rng.permutation(N)] * 1.0                                    # same second moment exactly
    mix = rng.uniform(0, 1)
    # blend so that views are correlated but marginal 2nd moments still equal: pick x' = x w.p. via duplicate rows
    k = int(mix*N); Xp[:k] = X[:k]; Xp[k:] = X[k:][rng.permutation(N-k)]
    S = X.T@X/N; C = X.T@Xp/N
    check(np.allclose(S, Xp.T@Xp/N), "equal marginals")
    Sh, Sih = sqrtm_pd(S); K = Sih@C@Sih
    check(np.linalg.norm(K, 2) <= 1 + 1e-9, "||K||<=1 always")
    W = rng.standard_normal((d, n)); P = rng.standard_normal((d, d))
    Lemp = np.mean(np.sum((X@W.T@P.T - Xp@W.T)**2, axis=1))
    check(abs(Lemp - L_mom(W, P, S, C)) < 1e-8*(1+abs(Lemp)), "L empirical vs moments")
    V = W@Sh; Xi = X@Sih; Xip = Xp@Sih
    Qemp = np.mean(np.sum((Xi@V.T@P.T - Xip@V.T)**2, axis=1))
    v = V.reshape(-1, order='F')
    check(abs(Qemp - v@Qmat(P, K)@v) < 1e-8*(1+abs(Qemp)), "Q_P matrix vs empirical (nonsymmetric K)", f"{Qemp} {v@Qmat(P,K)@v}")
    check(abs(Qemp - Lemp) < 1e-8*(1+abs(Lemp)), "L(W,P)=Q_P(W Sigma^1/2)")

# ---------- 1. global inequalities ----------
def item1_once(n, d, S, C, K, Sh, mu, al, lam, W, P):
    tau = np.trace(W@S@W.T); kap = kappa(P, K)
    fb = FB(W, P, S, C, mu, al); fv = FV(W, P, S, C, lam)
    sc = 1 + abs(fb) + abs(kap)*tau + mu*al*tau
    check(fb >= (kap - mu*al/2)*tau - 1e-8*sc, "item1 F_B", f"n={n} d={d} slack={fb-(kap-mu*al/2)*tau}")
    sc = 1 + abs(fv) + abs(kap)*tau + lam*tau
    check(fv >= lam*d + (kap - 2*lam)*tau - 1e-8*sc, "item1 F_V", f"n={n} d={d} slack={fv-lam*d-(kap-2*lam)*tau}")
    gam = 1 - np.linalg.norm(K, 2)
    smin = np.linalg.svd(P, compute_uv=False).min()
    check(kap >= gam*(1+smin**2) - 1e-9*(1+abs(kap)), "item1 kappa bound", f"kap={kap} bound={gam*(1+smin**2)}")
    return fb - (kap - mu*al/2)*tau

for trial in range(1500):
    n = int(rng.integers(1, 7)); d = int(rng.integers(1, 7))
    mode = trial % 6
    if mode == 0: inst = make_instance(n)
    elif mode == 1: inst = make_instance(n, opnorm=1.0)               # ||K||=1 boundary
    elif mode == 2: inst = make_instance(n, symmetric=True)
    elif mode == 3: inst = make_instance(n, cond=1e8)
    elif mode == 4: inst = make_instance(n, K=np.zeros((n, n)))        # independent views
    else: inst = make_instance(n, K=rng.choice([-1.0, 1.0])*np.eye(n)) # x' = +-x
    S, C, K, Sh, Sih = inst
    mu, al, lam = np.exp(rng.uniform(-6, 6, 3))
    sW = np.exp(rng.uniform(-8, 4)); sP = np.exp(rng.uniform(-8, 6))
    W = sW*rng.standard_normal((d, n)) @ (Sih if mode != 3 else np.eye(n)); P = sP*rng.standard_normal((d, d))
    if trial % 7 == 0: P = np.zeros((d, d))
    if trial % 11 == 0: P[0] = 0   # singular P
    item1_once(n, d, S, C, K, Sh, mu, al, lam, W, P)

# adversarial: minimise slack of item 1 over (W,P) with scipy
minslackB = np.inf; minslackV = np.inf; minslackK = np.inf
for trial in range(30):
    n = int(rng.integers(1, 4)); d = int(rng.integers(1, 4))
    S, C, K, Sh, Sih = make_instance(n, symmetric=(trial % 2 == 0))
    mu, al, lam = np.exp(rng.uniform(-2, 2, 3))
    def unpack(z): return z[:d*n].reshape(d, n), z[d*n:].reshape(d, d)
    def slackB(z):
        W, P = unpack(z); return FB(W, P, S, C, mu, al) - (kappa(P, K) - mu*al/2)*np.trace(W@S@W.T)
    def slackV(z):
        W, P = unpack(z); return FV(W, P, S, C, lam) - lam*d - (kappa(P, K) - 2*lam)*np.trace(W@S@W.T)
    def slackK(p):
        P = p.reshape(d, d); return kappa(P, K) - (1-np.linalg.norm(K, 2))*(1+np.linalg.svd(P, compute_uv=False).min()**2)
    z0 = rng.standard_normal(d*n + d*d)
    for f, nm in ((slackB, "B"), (slackV, "V")):
        r = so.minimize(f, z0, method="Nelder-Mead", options=dict(maxiter=1500, xatol=1e-10, fatol=1e-14))
        check(r.fun >= -1e-8, "item1 adversarial slack "+nm, f"{r.fun}")
        if nm == "B": minslackB = min(minslackB, r.fun)
        else: minslackV = min(minslackV, r.fun)
    r = so.minimize(slackK, rng.standard_normal(d*d), method="Nelder-Mead", options=dict(maxiter=1500, xatol=1e-10, fatol=1e-14))
    check(r.fun >= -1e-9, "item1 adversarial kappa bound", f"{r.fun}"); minslackK = min(minslackK, r.fun)
print("item1 adversarial min slacks  B,V,kappa:", minslackB, minslackV, minslackK)

# ---------- 2. sharp criterion ----------
def best_descent(F, d, n, P0, base, radius, tries=4):
    """search for a point within `radius` of (0,P0) with F < base. returns (min F - base, P at that point)."""
    best = np.inf; bestP = P0
    for t in range(tries):
        z0 = rng.standard_normal(d*n + d*d); z0 *= radius*rng.uniform(0, 1)/np.linalg.norm(z0)
        def proj(z):
            nz = np.linalg.norm(z)
            return z*radius/nz if nz > radius else z
        def f(z):
            z = proj(z)
            return F(z[:d*n].reshape(d, n), P0 + z[d*n:].reshape(d, d)) - base
        r = so.minimize(f, z0, method="Nelder-Mead", options=dict(maxiter=800, xatol=1e-13, fatol=1e-18))
        if r.fun < best: best = r.fun; bestP = P0 + proj(r.x)[d*n:].reshape(d, d)
    return best, bestP

nloc = 0; nnon = 0; BIGRAD = []
for trial in range(40):
    n = int(rng.integers(1, 4)); d = int(rng.integers(1, 4))
    S, C, K, Sh, Sih = make_instance(n, opnorm=rng.uniform(0, 0.98), symmetric=(trial % 3 == 0))
    P0 = rng.standard_normal((d, d))*np.exp(rng.uniform(-1, 1.5))
    kap, V = kappa(P0, K, vec=True)
    for which in ("B", "V"):
        for side in (+1, -1):
            # put theta just on either side of kappa(P0): relative margin 1e-3 .. 0.3
            m = 10**rng.uniform(-3, -0.5)
            theta = kap*(1 - side*m)
            if theta <= 0: continue
            if which == "B":
                al = np.exp(rng.uniform(-2, 2)); mu = 2*theta/al
                F = lambda W, P: FB(W, P, S, C, mu, al); base = 0.0
            else:
                lam = theta/2; F = lambda W, P: FV(W, P, S, C, lam); base = lam*d
            if side > 0:   # kappa > theta : claimed local min (indeed F>=base for all W, P near P0)
                # neighbourhood: P with kappa(P)>theta. Search in small ball where kappa stays > theta (check), plus W unrestricted
                # NOTE (fix of my own first test): the statement only asserts SOME neighbourhood exists, so a fixed
                # radius is not a fair test. (a) any descent point found must have kappa(P)<=theta (else item 1 broken);
                # (b) at a radius scaled to the margin there must be no descent at all.
                got, Pg = best_descent(F, d, n, P0, base, 1e-2)
                if got < -1e-13:
                    check(kappa(Pg, K) <= theta*(1+1e-9), f"item2 descent point must have kappa<=theta {which}", f"got={got} kap={kappa(Pg,K)} theta={theta}")
                    BIGRAD.append(m)
                rad = 1e-3*m*kap/(1 + np.linalg.norm(P0, 2))
                got, Pg = best_descent(F, d, n, P0, base, rad)
                check(got >= -1e-13*(1+abs(base)), f"item2 local-min {which} (margin-scaled radius; tol 1e-13 = float64 roundoff of logdet / lam*d cancellation)", f"found descent {got} margin={m} rad={rad}")
                # 'for all W': large W, P = P0 + small perturbation
                for _ in range(20):
                    dP = rng.standard_normal((d, d)); dP *= 1e-4/np.linalg.norm(dP)
                    if kappa(P0+dP, K) <= theta: continue
                    W = rng.standard_normal((d, n))@Sih*np.exp(rng.uniform(-6, 5))
                    check(F(W, P0+dP) >= base - 1e-9*(1+abs(base)), f"item2 all-W {which}")
                nloc += 1
            else:          # kappa < theta : claimed NOT local min -> exhibit points arbitrarily close with F<base
                ok = True
                for t in (1e-1, 1e-2, 1e-3, 1e-4):
                    W = t*V@Sih
                    # high precision evaluation along the ray to avoid cancellation
                    tau = t*t  # ||V||_F=1
                    if which == "B":
                        ev = np.linalg.eigvalsh(V@V.T)
                        val = mp.mpf(kap)*tau - mp.mpf(mu)/2*sum(mp.log1p(mp.mpf(al)*tau*mp.mpf(max(e, 0))) for e in ev)
                    else:
                        val = mp.mpf(kap)*tau + mp.mpf(lam)*(tau**2*np.linalg.norm(V@V.T, 'fro')**2 - 2*tau)
                    if t <= 1e-3: ok = ok and (val < 0)
                check(ok, f"item2 not-local-min {which}", f"margin={m} kap={kap} theta={theta}")
                nnon += 1
print("item2: local-min cases", nloc, "not-local-min cases", nnon, "| descent found at fixed radius 1e-2 (all with kappa(P)<=theta):", len(BIGRAD))

# 'consequently' bullet: (0, sO), s^2 > theta/gamma - 1, incl. boundary +eps and non-symmetric K
for trial in range(2000):
    n = int(rng.integers(1, 6)); d = int(rng.integers(1, 6))
    S, C, K, Sh, Sih = make_instance(n, opnorm=1 - 10**rng.uniform(-6, 0), symmetric=(trial % 4 == 0))
    gam = 1 - np.linalg.norm(K, 2)
    theta = np.exp(rng.uniform(-5, 5))
    s2 = max(theta/gam - 1, 0)*(1 + 10**rng.uniform(-8, 0)) + (1e-12 if theta/gam - 1 > -1e-9 else 0)
    if theta/gam - 1 < 0 and trial % 2 == 0: s2 = 0.0     # s=0 allowed when theta<gamma
    O = sla.qr(rng.standard_normal((d, d)))[0]
    kap = kappa(np.sqrt(s2)*O, K)
    check(kap > theta*(1 - 1e-9), "item2 consequently kappa(sO)>theta", f"kap={kap} theta={theta} gam={gam} s2={s2}")
# sign of s: s negative
for trial in range(200):
    n = int(rng.integers(1, 5)); d = int(rng.integers(1, 5))
    S, C, K, Sh, Sih = make_instance(n, opnorm=rng.uniform(0, .99))
    gam = 1 - np.linalg.norm(K, 2); theta = np.exp(rng.uniform(-3, 3))
    s = -np.sqrt(max(theta/gam - 1, 0)*1.001 + 1e-9); O = sla.qr(rng.standard_normal((d, d)))[0]
    check(kappa(s*O, K) > theta, "item2 consequently negative s")

# ---------- 3. non-global ----------
for trial in range(1500):
    n = int(rng.integers(1, 6)); d = int(rng.integers(1, 6))
    S, C, K, Sh, Sih = make_instance(n, opnorm=rng.uniform(0.05, 1.0), symmetric=True)
    w, U = np.linalg.eigh(K); j = rng.integers(0, n); rho = w[j]; v = U[:, j]
    if abs(rho) >= 1: continue
    m = 10**rng.uniform(-9, 0)
    theta = (1 - rho**2)*(1 + m)                       # 1-rho^2 < theta (barely)
    mpS = None
    # explicit witness: P = rho I, W = t e1 v^T Sigma^{-1/2}; evaluate exactly in mp
    okB = okV = False
    al = np.exp(rng.uniform(-2, 2)); mu = 2*theta/al; lam = theta/2
    for t in (1e-1, 1e-2, 1e-3, 1e-5):
        tau = mp.mpf(t)**2
        q = (1 - mp.mpf(rho)**2)
        valB = q*tau - mp.mpf(mu)/2*mp.log1p(mp.mpf(al)*tau)
        valV = q*tau + mp.mpf(lam)*(tau**2 - 2*tau)      # minus lam d
        okB = okB or valB < 0; okV = okV or valV < 0
    check(okB, "item3 inf F_B<0", f"rho={rho} m={m}"); check(okV, "item3 inf F_V<lam d", f"rho={rho} m={m}")
    # cross-check witness with float formula at t where margin is visible
    if m > 1e-3:
        t = 0.05*np.sqrt(m/ max(al*(1+m), 1)) ; e1 = np.zeros(d); e1[0] = 1
        W = t*np.outer(e1, v)@Sih; P = rho*np.eye(d)
        check(FB(W, P, S, C, mu, al) < 0, "item3 float witness B", f"{FB(W,P,S,C,mu,al)}")
        t = 0.5*np.sqrt(m/(1+m))
        W = t*np.outer(e1, v)@Sih
        check(FV(W, P, S, C, lam) < lam*d, "item3 float witness V", f"{FV(W,P,S,C,lam)-lam*d}")

# ---------- 4. identity predictor ----------
for trial in range(60):
    n = int(rng.integers(1, 5)); d = int(rng.integers(1, 5))
    S, C, K, Sh, Sih = make_instance(n, opnorm=rng.uniform(0, 1.0), symmetric=(trial % 3 == 0))
    Ks = (K + K.T)/2; w, U = np.linalg.eigh(Ks); rho1 = w[-1]; v = U[:, -1]
    check(abs(kappa(np.eye(d), K) - 2*(1 - rho1)) < 1e-9, "kappa(I)=2(1-rho1)")
    if 1 - rho1 < 1e-9: continue
    for which in ("B", "V"):
        for rel in (1.0, 1 + 10**rng.uniform(-6, 0), 1 - 10**rng.uniform(-6, -0.3)):
            theta = 2*(1 - rho1)*rel          # rel=1: exact threshold; rel>1: theta bigger -> not local; rel<1 -> global
            al = np.exp(rng.uniform(-2, 2)); mu = 2*theta/al; lam = theta/2
            if which == "B": F = lambda W: FB(W, np.eye(d), S, C, mu, al); base = 0.0
            else: F = lambda W: FV(W, np.eye(d), S, C, lam); base = lam*d
            if rel <= 1:     # claimed global minimiser: try hard to beat it
                best = np.inf
                for r in range(3):
                    W0 = rng.standard_normal((d, n))@Sih*np.exp(rng.uniform(-4, 3))
                    res = so.minimize(lambda z: F(z.reshape(d, n)), W0.ravel(), method="BFGS")
                    best = min(best, res.fun - base)
                    # also along top eigvec
                    e1 = np.zeros(d); e1[0] = 1
                    for t in np.logspace(-6, 3, 19):
                        best = min(best, F(t*np.outer(e1, v)@Sih) - base)
                check(best >= -1e-8*(1+abs(base)), f"item4 global {which} rel={rel}", f"best={best}")
            else:            # claimed not local: exact mp evaluation along top eigvec, rank one
                ok = False
                for t in (1e-2, 1e-4, 1e-6):
                    tau = mp.mpf(t)**2; q = mp.mpf(2*(1 - rho1))
                    val = q*tau - mp.mpf(mu)/2*mp.log1p(mp.mpf(al)*tau) if which == "B" else q*tau + mp.mpf(lam)*(tau**2 - 2*tau)
                    ok = ok or val < 0
                check(ok, f"item4 not local {which}", f"rel={rel}")
# item 4 exact threshold, mp, 1-d : F_A(w) = 2(1-rho) w^2 - mu/2 log(1+alpha w^2), theta = 2(1-rho) exactly
mp.mp.dps = 60
for rho in (mp.mpf('0.9'), mp.mpf('-0.5'), mp.mpf(0), mp.mpf('0.999999')):
    al = mp.mpf(4); mu = 2*(2*(1 - rho))/al
    vals = [2*(1 - rho)*w**2 - mu/2*mp.log1p(al*w**2) for w in [mp.mpf(10)**k for k in range(-20, 6)]]
    check(all(v >= 0 for v in vals), "item4 exact threshold B nonneg", str(min(vals)))
    lam = (1 - rho)
    vals = [2*(1 - rho)*w**2 + lam*(w**2 - 1)**2 - lam for w in [mp.mpf(10)**k for k in range(-20, 6)]]
    check(all(v >= -mp.mpf(10)**-50 for v in vals), "item4 exact threshold V nonneg (60-digit roundoff tol)", str(min(vals)))

# ---------- 5. explicit instance ----------
rho = mp.mpf('0.9'); mu = mp.mpf(1); al = mp.mpf(4)
FBs = lambda w, p: w**2*(p**2 - 2*rho*p + 1) - mu/2*mp.log(1 + al*w**2)
t_star = (2/(1 - rho**2) - 1)/4; h = (1 - rho**2)*t_star - mp.log(1 + 4*t_star)/2
print("explicit: w^2* =", mp.nstr(t_star, 12), " h =", mp.nstr(h, 12), " sqrt(1.81)=", mp.nstr(mp.sqrt(mp.mpf('1.81')), 12))
check(abs(t_star - mp.mpf('2.3816')) < 1e-4 and abs(h + mp.mpf('0.7244')) < 1e-4, "explicit numbers")
# global min by brute force grid + local refine (2-d problem)
best = min(FBs(mp.mpf(w), mp.mpf(p)) for w in np.linspace(0, 6, 241) for p in np.linspace(-3, 5, 321))
check(best >= h - mp.mpf('1e-12'), "explicit h is global min on grid", mp.nstr(best, 12))
# analytic: for fixed p min over t=w^2>=0 of k t - 0.5 log(1+4t), k=kappa(p)>=0.19 ; decreasing in k => min at p=.9
# local minimality at p0=3 and just outside threshold; non-minimality just inside
thr = mp.sqrt(mp.mpf('1.81'))
for p0, expect in ((mp.mpf(3), True), (rho + thr*(1 + mp.mpf('1e-6')), True), (rho - thr*(1 + mp.mpf('1e-6')), True),
                   (rho + thr*(1 - mp.mpf('1e-6')), False), (mp.mpf(1), False)):
    mn = min(FBs(mp.mpf(10)**(-a)*sg, p0 + dp) for a in range(3, 15) for sg in (1, -1) for dp in (0, mp.mpf('1e-9'), -mp.mpf('1e-9')))
    check((mn >= 0) == expect, "explicit local-min status", f"p0={mp.nstr(p0,10)} min={mp.nstr(mn,5)} expect={expect}")

print("TESTS RUN:", TESTS, " FAILURES:", len(FAILS))
for f in FAILS[:20]: print("  ", f)
