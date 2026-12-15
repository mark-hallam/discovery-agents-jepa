#!/usr/bin/env python3
# Referee refF attack on m63/R2, written from SETTING + STATEMENT only (before reading proof / author check).
import sys, math, random
import numpy as np
import mpmath as mp
mp.mp.dps = 30
rng = np.random.default_rng(20261215)
random.seed(7)
tests = 0; fails = []
def rec(ok, msg):
    global tests
    tests += 1
    if not ok:
        fails.append(msg); print("COUNTEREXAMPLE?", msg)

SQ2PI = mp.sqrt(2*mp.pi)
def SG(s):  s = mp.mpf(s); return SQ2PI*((1+2*s)**mp.mpf(-0.5) - 2*(2+s)**mp.mpf(-0.5) + mp.mpf(3)**mp.mpf(-0.5))
def SGp(s): s = mp.mpf(s); return SQ2PI*((2+s)**mp.mpf(-1.5) - (1+2*s)**mp.mpf(-1.5))
c0 = SQ2PI*(1-mp.mpf(2)**mp.mpf(-1.5)); S0 = SG(0)

# ---------- 0. closed forms ----------
def S_direct(s):
    f = lambda t: (mp.e**(-s*t*t/2) - mp.e**(-t*t/2))**2*mp.e**(-t*t/2)
    return 2*mp.quad(f, [0, 1, 3, 10, mp.inf])
for s in [0, 1e-6, 0.3, 1, 1.7918, 5, 100, 1e6]:
    rec(abs(S_direct(mp.mpf(s)) - SG(s)) < mp.mpf(10)**-18, f"closed form S_G at s={s}")
rec(abs(c0 - mp.mpf('1.62040134')) < 1e-8 and abs(S0 - mp.mpf('0.40892308')) < 1e-8 and abs(SGp(0) + c0) < 1e-25, "constants")
print("c0 =", mp.nstr(c0, 15), " S0 =", mp.nstr(S0, 15), " c0/2 =", mp.nstr(c0/2, 15))
# key scalar fact a referee would expect: inf_{s>=0} S_G'(s) = S_G'(0) = -c0, attained only at 0
mn = min(SGp(mp.mpf(10)**k) + c0 for k in np.linspace(-25, 12, 2000))
rec(mn > 0, "S_G'(s) > -c0 for s>0 on log grid"); print("min_{s in grid}(S_G'(s)+c0) =", mp.nstr(mn, 6))

# ---------- exact F in any dimension (1-D integral via Gaussian/Gamma representation) ----------
def E_invsqrt(lams):       # E_u (u^T A u)^(-1/2), A with eigenvalues lams > 0, u uniform on S^{d-1}
    d = len(lams)
    if d == 1: return mp.mpf(lams[0])**mp.mpf(-0.5)
    K = mp.sqrt(2)*mp.gamma(mp.mpf(d)/2)/(mp.gamma(mp.mpf(d-1)/2)*mp.sqrt(mp.pi))
    f = lambda x: 2/mp.sqrt(mp.fprod(1+2*x*x*l for l in lams))
    brk = sorted(set([mp.mpf(0)] + [1/mp.sqrt(2*l) for l in lams] + [mp.mpf(1)]))
    return K*mp.quad(f, brk + [mp.inf])
def F_eigs(eigs):          # F(C) from eigenvalues of C
    eigs = [mp.mpf(max(e, 0)) for e in eigs]
    return SQ2PI*(E_invsqrt([1+2*e for e in eigs]) - 2*E_invsqrt([2+e for e in eigs]) + mp.mpf(3)**mp.mpf(-0.5))
def F(C):
    C = mp.matrix(C); d = C.rows
    if d == 1: return SG(C[0,0])
    ev = mp.eigsy(C, eigvals_only=True)
    return F_eigs([ev[i] for i in range(d)])
def F_mc(Cnp, N=400000):
    d = Cnp.shape[0]; u = rng.standard_normal((N, d)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    s = np.einsum('ni,ij,nj->n', u, Cnp, u)
    v = math.sqrt(2*math.pi)*((1+2*s)**-0.5 - 2*(2+s)**-0.5 + 3**-0.5)
    return v.mean(), v.std()/math.sqrt(N)
for d in [2, 3, 5, 9]:
    A = rng.standard_normal((d, d)); C = A@A.T*rng.uniform(0.1, 3)
    m, se = F_mc(C); ex = float(F(C.tolist()))
    rec(abs(m-ex) < 5*se, f"F exact vs MC d={d}: {ex} vs {m}+-{se}")
rec(abs(F([[0,0],[0,0]]) - S0) < 1e-20, "F(0)=S0")

# ---------- A. drop rule ----------
def msqrt(S):
    w, V = np.linalg.eigh(S); return (V*np.sqrt(w))@V.T, (V/np.sqrt(w))@V.T
def L_exact(W, Sigma, D, lam):
    C = W@Sigma@W.T; C = (C+C.T)/2
    return (1-lam)*mp.mpf(float(np.trace(W@D@W.T))) + lam*F(C.tolist())
def run_A(n, d, lam, mode, scale):
    A = rng.standard_normal((n, n)); Sigma = A@A.T + 0.05*np.eye(n)
    Sh, Shi = msqrt(Sigma)
    theta = float(lam*c0/((1-lam)*d))
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    if mode == 'generic':  mu = rng.uniform(0, 4, n)
    elif mode == 'near':   mu = theta*(1+rng.uniform(-0.2, 0.2, n))
    elif mode == 'exact':  mu = np.where(rng.random(n) < 0.6, theta, rng.uniform(0, 2*theta, n)); mu[0] = theta
    elif mode == 'allabove': mu = theta + rng.uniform(0, 3, n)
    M = (Q*mu)@Q.T; D = Sh@M@Sh
    keep = mu < theta
    if mode == 'exact': keep = ~np.isclose(mu, theta) & (mu < theta)
    Pi = (Q[:, ~keep])@(Q[:, ~keep]).T
    W = rng.standard_normal((d, n))*scale
    Wo = W@Sh@(np.eye(n)-Pi)@Shi
    # work in whitened coords for accuracy: V = W Sh
    V = W@Sh; Vo = V@(np.eye(n)-Pi)
    def Lw(V):
        C = V@V.T; C = (C+C.T)/2
        tr = sum(mp.mpf(float(mu[j]))*mp.mpf(float(np.sum((V@Q[:, j])**2))) for j in range(n))
        return (1-mp.mpf(lam))*tr + mp.mpf(lam)*F(C.tolist())
    diff = Lw(V) - Lw(Vo)
    same = np.allclose(V@Pi, 0)
    return diff, same, float(np.linalg.norm(V@Pi))
nA = 0
for (n, d) in [(1,1),(2,1),(1,3),(2,2),(3,2),(4,3),(3,5),(6,4)]:
    for lam in [0.02, 0.3, 0.5, 0.9, 0.995]:
        for mode in ['generic', 'near', 'exact', 'allabove']:
            for scale in [1e-3, 0.3, 1.0, 30.0]:
                diff, same, nb = run_A(n, d, lam, mode, scale)
                nA += 1
                # double-precision inputs: allow relative slack 1e-12 only when W°==W
                if same: rec(abs(diff) < 1e-10, f"A same n={n} d={d}")
                else:    rec(diff > 0, f"A: L(W)-L(W°)={mp.nstr(diff,8)} n={n} d={d} lam={lam} mode={mode} scale={scale} |V Pi|={nb}")
print("A: random instances run:", nA)
# A at the exact threshold, pure high precision, tiny W (difference is O(eps^4)):
for d in [1, 2, 3, 6]:
    for eps in ['1e-2', '1e-4', '1e-6']:
        lam = mp.mpf(1)/3; theta = lam*c0/((1-lam)*d); e = mp.mpf(eps)
        # n=1, Sigma=1, mu=theta, W = eps*f: L(W)-L(0) = (1-lam) theta eps^2 + lam (F(eps^2 f f^T) - S0)
        diff = (1-lam)*theta*e*e + lam*(F_eigs([e*e] + [0]*(d-1)) - S0)
        rec(diff > 0, f"A threshold d={d} eps={eps}: {mp.nstr(diff, 8)}")
        print(f"  threshold mu=theta, d={d}, eps={eps}: L(W)-L(W°) = {mp.nstr(diff, 8)}  (ratio to eps^4: {mp.nstr(diff/e**4, 8)})")
# rank consequence is linear algebra; and brute-force optimisation check in d=n=2: minimiser kills dropped direction
from scipy.optimize import minimize
th = np.linspace(0, 2*np.pi, 512, endpoint=False); c2, s2 = np.cos(th)**2, np.sin(th)**2; cs = np.cos(th)*np.sin(th)
def SGn(s): return math.sqrt(2*math.pi)*((1+2*s)**-0.5 - 2*(2+s)**-0.5 + 3**-0.5)
def F2(C): return SGn(C[0,0]*c2 + C[1,1]*s2 + 2*C[0,1]*cs).mean()
for trial in range(6):
    lam = rng.uniform(0.2, 0.8); theta = lam*float(c0)/((1-lam)*2)
    mu = np.array([rng.uniform(0, theta), theta*rng.uniform(1.0, 1.5)])
    obj = lambda w: (1-lam)*(mu[0]*(w[0]**2+w[2]**2) + mu[1]*(w[1]**2+w[3]**2)) + lam*F2(np.array([[w[0],w[1]],[w[2],w[3]]])@np.array([[w[0],w[1]],[w[2],w[3]]]).T)
    best = min((minimize(obj, rng.standard_normal(4)*2, method='BFGS', options={'gtol':1e-10}) for _ in range(8)), key=lambda r: r.fun)
    rec(abs(best.x[1]) < 1e-4 and abs(best.x[3]) < 1e-4, f"A optimiser uses stable dir: {best.x}")

# ---------- B. competition inequality ----------
def dF(Cnp, e, c):   # d/dc F(C + c e e^T), exact 1-D integral
    d = Cnp.shape[0]
    Cc = Cnp + c*np.outer(e, e)
    if d == 1: return SGp(Cc[0,0])
    w, V = np.linalg.eigh((Cc+Cc.T)/2); w = np.maximum(w, 0); p = (V.T@e)**2
    K = mp.sqrt(2)*mp.gamma(mp.mpf(d)/2)/(mp.gamma(mp.mpf(d-1)/2)*mp.sqrt(mp.pi))
    def E32(al, be):  # E_u[(u.e)^2 (u^T(al I + be Cc)u)^(-3/2)]
        ls = [mp.mpf(al + be*float(x)) for x in w]
        f = lambda x: 2*x*x*mp.fsum(mp.mpf(float(p[i]))/(1+2*x*x*ls[i]) for i in range(d))/mp.sqrt(mp.fprod(1+2*x*x*l for l in ls))
        brk = sorted(set([mp.mpf(0)] + [1/mp.sqrt(2*l) for l in ls] + [mp.mpf(1)]))
        return K*mp.sqrt(mp.pi)*mp.quad(f, brk + [mp.inf])/mp.gamma(mp.mpf(1.5))   # K already contains 1/Gamma(1/2); undo it
    return SQ2PI*(E32(2, 1) - E32(1, 2))
# sanity of dF against finite difference of F
C = np.array([[0.7, 0.2, 0.0],[0.2, 0.3, 0.1],[0.0, 0.1, 0.05]]); e = np.array([0.6, 0.0, 0.8])
fd = (F((C+ (0.4+1e-6)*np.outer(e,e)).tolist()) - F((C+(0.4-1e-6)*np.outer(e,e)).tolist()))/2e-6
rec(abs(fd - dF(C, e, 0.4)) < 1e-8, f"dF formula vs finite difference: {fd} vs {dF(C,e,0.4)}")
rec(abs(dF(np.zeros((4,4)), np.array([1.,0,0,0]), 0.0) + c0/4) < 1e-20, "B value at (0,0) = -c0/d")
nB = 0; minmargin = mp.inf
for d in [1, 2, 3, 4, 7, 12]:
    for kind in ['generic', 'tiny', 'rank1_orth', 'rank1_par', 'Czero', 'huge', 'mixed']:
        for rep in range(4):
            e = rng.standard_normal(d); e /= np.linalg.norm(e)
            A = rng.standard_normal((d, d)); c = float(rng.uniform(0, 2))
            if kind == 'generic': C = A@A.T
            elif kind == 'tiny': C = A@A.T*10.0**rng.uniform(-14, -6); c = 10.0**rng.uniform(-14, -6)*(rep % 2)
            elif kind == 'rank1_orth':
                if d == 1: continue
                v = rng.standard_normal(d); v -= (v@e)*e; C = np.outer(v, v)*10.0**rng.uniform(-8, 1); c = 0.0
            elif kind == 'rank1_par': C = np.outer(e, e)*10.0**rng.uniform(-8, 1); c = 0.0
            elif kind == 'Czero': C = np.zeros((d, d)); c = 10.0**rng.uniform(-12, 2)
            elif kind == 'huge': C = A@A.T*10.0**rng.uniform(2, 8)
            elif kind == 'mixed': C = (A*10.0**rng.uniform(-6, 3, d))@(A*10.0**rng.uniform(-6, 3, d)).T if False else (A@np.diag(10.0**rng.uniform(-8, 4, d))@A.T)
            if not (np.linalg.norm(C) > 0 or c > 0): continue
            val = dF(C, e, c); margin = val + c0/d
            nB += 1; minmargin = min(minmargin, margin)
            rec(margin > 0, f"B: d={d} kind={kind} c={c} margin={mp.nstr(margin, 8)}")
print("B: instances run:", nB, " smallest margin dF + c0/d =", mp.nstr(minmargin, 8))

# ---------- C. counterexample ----------
# concrete instance check: lam=1/2, x'_1=x_1, x'_2=0.6x_2+0.8xi
rec(abs(0.6**2+0.8**2-1) < 1e-15 and abs(2*(1-0.6)-0.8) < 1e-15, "C instance: Var x'_2=1, mu_2=0.8")
X = rng.standard_normal((2000000, 3)); xp2 = 0.6*X[:,1] + 0.8*X[:,2]
rec(abs(np.mean((X[:,1]-xp2)**2) - 0.8) < 5e-3 and abs(xp2.var()-1) < 5e-3, "C instance MC")
rec(mp.mpf('0.81') < c0/2, "0.81 < c0/2")
# G(p,q): eigenvalues of C=WW^T (d=2). L/lam = a|We_2|^2 + G(p,q);  min over W with given C of |We_2|^2 is q (smaller eigenvalue).
TH = np.linspace(0, np.pi, 400, endpoint=False); CC, SS = np.cos(TH)**2, np.sin(TH)**2
def G(p, q):
    p = np.asarray(p, float); q = np.asarray(q, float)
    if p.ndim < 2: return SGn(np.multiply.outer(p, CC) + np.multiply.outer(q, SS)).mean(axis=-1)
    out = np.empty(p.shape)            # chunk rows to keep memory small
    for i in range(p.shape[0]): out[i] = SGn(np.multiply.outer(p[i], CC) + np.multiply.outer(q[i], SS)).mean(axis=-1)
    return out
def Gmp(p, q): return mp.quad(lambda t: SG(p*mp.cos(t)**2 + q*mp.sin(t)**2), mp.linspace(0, mp.pi, 9))/mp.pi
g1 = lambda c: Gmp(c, 0)
cstar = mp.findroot(lambda c: mp.diff(g1, c), 1.79)
Gstar = g1(cstar)
tau = -mp.quad(lambda t: SGp(cstar*mp.cos(t)**2)*mp.sin(t)**2, mp.linspace(0, mp.pi, 9))/mp.pi
print("C: rank-one optimum c1* =", mp.nstr(cstar, 10), " G* =", mp.nstr(Gstar, 12), " tau = -dG/dq(c1*,0) =", mp.nstr(tau, 10))
rec(abs(cstar - mp.mpf('1.7918')) < 1e-3 and abs(tau - mp.mpf('0.3284')) < 2e-4, "c1*, tau as stated")
# is c1* the global min of G(.,0)?
pg = np.concatenate([np.linspace(0, 60, 60001), np.logspace(2, 8, 200)])
rec(abs(pg[np.argmin(G(pg, 0*pg))] - float(cstar)) < 2e-3, "global min of rank-one profile")
# (i) descent at W=0 in both data directions for every unit f
for a in [0.77, 0.8, 0.81]:
    for eps in [1e-1, 1e-2, 1e-3]:
        d1 = Gmp(mp.mpf(eps)**2, 0) - S0                 # j=1: no prediction cost
        d2 = a*mp.mpf(eps)**2 + Gmp(mp.mpf(eps)**2, 0) - S0   # j=2
        rec(d1 < 0 and d2 < 0, f"C(i) descent a={a} eps={eps}: {d1},{d2}")
# (ii) global search over eigenvalues p>=q>=0 of C
worst = {}
for a in [0.77, 0.78, 0.79, 0.80, 0.81]:
    p = np.concatenate([np.linspace(0, 12, 1201), np.logspace(np.log10(12.5), 6, 120)])
    q = np.concatenate([[0], np.logspace(-10, -2, 60), np.linspace(0.011, 12, 1200), np.logspace(np.log10(12.5), 6, 120)])
    P, Q = np.meshgrid(p, q, indexing='ij')
    H = a*Q + G(P, Q) - float(Gstar)
    mask = (Q > 0)             # symmetric in (p,q) as eigenvalues, cost a*min(p,q) <= a*q, so test both a*q and a*min
    Hm = a*np.minimum(P, Q) + G(P, Q) - float(Gstar)
    gap = Hm[mask & (np.minimum(P,Q) > 0)].min()
    # normalised gap: (H - G*)/q must stay positive as q -> 0
    ratio = (Hm/np.where(np.minimum(P,Q) > 0, np.minimum(P,Q), np.nan))
    worst[a] = (gap, np.nanmin(ratio))
    rec(gap > 0 and np.nanmin(ratio) > 0, f"C(ii) a={a}: min gap {gap}, min gap/q {np.nanmin(ratio)}")
    print(f"C(ii) a={a}: min over q>0 of [a q + G(p,q) - G*] = {gap:.3e};  min of gap/q = {np.nanmin(ratio):.4f}  (predicted a - tau = {a-float(tau):.4f})")
# (ii) directly on random W, including adversarial families (tiny We_2, We_2 parallel/orthogonal to We_1, near optimum)
def Lc(W, a):
    C = W@W.T; ev = np.linalg.eigvalsh(C); return a*float(W[:,1]@W[:,1]) + float(G(max(ev[1],0), max(ev[0],0)))
nC = 0
for a in [0.77, 0.80, 0.81]:
    for k in range(4000):
        r = k % 4
        if r == 0: W = rng.standard_normal((2, 2))*10.0**rng.uniform(-3, 1.5)
        elif r == 1: W = np.array([[math.sqrt(float(cstar)), 0],[0, 10.0**rng.uniform(-8, 0)]])
        elif r == 2: W = np.array([[math.sqrt(float(cstar))*rng.uniform(0.5,1.5), 10.0**rng.uniform(-8, 0)],[0, 0]])
        else: W = np.array([[10.0**rng.uniform(-6,-1), 0],[0, math.sqrt(rng.uniform(0.5, 4))]])   # x_2 carries the signal instead
        nC += 1
        rec(Lc(W, a) > float(Gstar) - 1e-15 and (Lc(W, a) - float(Gstar)) > 0.2*W[:,1]@W[:,1]*0 , f"C(ii) random W a={a} W={W.tolist()} gap={Lc(W,a)-float(Gstar)}")
    # numerical optimiser from many starts: does it ever end with We_2 != 0 ?
    obj = lambda w: Lc(np.array([[w[0], w[1]],[w[2], w[3]]]), a)
    for _ in range(12):
        r = minimize(obj, rng.standard_normal(4)*1.5, method='Nelder-Mead', options={'xatol':1e-10,'fatol':1e-14,'maxiter':20000})
        nC += 1
        rec(r.fun > float(Gstar) - 1e-12, f"C(ii) optimiser beat rank-one: {r.fun} vs {float(Gstar)} at {r.x}")
        rec(abs(r.fun - float(Gstar)) > 1e-7 or (abs(r.x[1]) < 1e-3 and abs(r.x[3]) < 1e-3), f"C(ii) optimum uses x_2: {r.x}")
print("C: direct W tests run:", nC)
# unclaimed remark: for which a does the rank-one optimum stop being global? (scan)
for a in [0.30, 0.32, 0.33, 0.34, 0.40, 0.60]:
    p = np.linspace(0, 8, 801); q = np.linspace(1e-4, 8, 800); P, Q = np.meshgrid(p, q, indexing='ij')
    print(f"  remark scan a={a}: min_(q>0) a*min(p,q)+G-G* = {(a*np.minimum(P,Q)+G(P,Q)-float(Gstar)).min():.3e}")

print("\nTOTAL tests:", tests, " failures:", len(fails))
for f in fails[:20]: print("  FAIL:", f)
