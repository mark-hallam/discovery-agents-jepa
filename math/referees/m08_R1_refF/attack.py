#!/usr/bin/env python3
# Referee refF attack on m08/R1, written from SETTING+STATEMENT only (before reading proof / author's check).
import sys, math, itertools
import numpy as np
import mpmath as mp
from scipy import special, optimize

mp.mp.dps = 20
SEL = set(sys.argv[1:])
def want(t): return (not SEL) or (t in SEL)
rng = np.random.default_rng(20261215)
TESTS = 0
FAILS = []
def record(name, ok, info=""):
    global TESTS
    TESTS += 1
    print(("ok   " if ok else "FAIL ") + name + ("  " + info if info else ""))
    if not ok: FAILS.append((name, info))
    sys.stdout.flush()

# ---------- objects from the statement ----------
def N_mp(s, a, b):            # N(s) via Tricomi U formula from SETTING
    s = mp.mpf(s)
    return mp.gamma(a+b)/mp.gamma(a) * mp.exp(-s*s) * mp.hyperu(b, mp.mpf(3)/2 - a, s*s)
def N_direct(s, a, b):        # N(s) = E[B^{-1/2} exp(-s^2/B)] by direct quadrature (definition)
    s = mp.mpf(s)
    f = lambda B: B**(a-mp.mpf(3)/2) * (1-B)**(b-1) * mp.exp(-s*s/B)
    return mp.quad(f, mp.linspace(0, 1, 9)) / mp.beta(a, b)
def Psi(s, a, b):
    if s == 0: return mp.mpf(1)
    return N_mp(s, a, b) / N_mp(s/mp.sqrt(2), a, b)
def m_dk(d, k):
    a, b = mp.mpf(k)/2, mp.mpf(d-k)/2
    f = lambda s: N_mp(s, a, b)**2 / N_mp(s/mp.sqrt(2), a, b)
    I = mp.quad(f, [0, mp.mpf('1e-6'), mp.mpf('1e-3'), 0.05, 0.3, 1, 2, 4, 8, 14])
    return mp.sqrt(2*mp.pi/3) - 2*I

PAIRS = [(2,1),(3,1),(3,2),(4,1),(4,2),(4,3),(5,3),(5,4),(6,4),(7,5),(8,1),(8,2),(16,1),(16,8),(16,15),(64,3),(64,32),(64,63),(512,16),(512,511)]
if SEL: PAIRS = [(2,1),(3,1),(3,2),(5,4),(8,2),(16,8)]

# T1: U-formula vs definition of N; E_1 example
for (d,k) in [(2,1),(3,1),(3,2),(5,4),(7,3),(16,8)]:
    a, b = mp.mpf(k)/2, mp.mpf(d-k)/2
    err = max(abs(N_mp(s,a,b)/N_direct(s,a,b)-1) for s in [0.05,0.3,1,2.5])
    record(f"N formula vs definition d={d},k={k}", err < 1e-10, f"relerr={mp.nstr(err,3)}")
err = max(abs(Psi(s, mp.mpf(1)/2, mp.mpf(1)) - mp.e1(s*s)/mp.e1(s*s/2)) for s in [0.01,0.4,1.3,3])
record("E1 example (3,1)", err < 1e-12, f"err={mp.nstr(err,3)}")

# T2: m(d,k) values, positivity, m < value at point mass and < best Gaussian
MV = {}
pm0 = math.sqrt(2*math.pi)*(1-math.sqrt(2)+1/math.sqrt(3))   # SIGReg_pop of delta_0, any d,k
for (d,k) in PAIRS:
    MV[(d,k)] = m_dk(d,k)
    record(f"m({d},{k})>0 and < pointmass", 0 < MV[(d,k)] < pm0, f"m={mp.nstr(MV[(d,k)],12)}  delta0={pm0:.6f}")

# ---------- Beta quadrature (independent of U) ----------
def beta_nodes(a, b, n=200):
    # E f(B), B~Beta(a,b): Gauss-Jacobi on x in(-1,1), B=(1+x)/2, weight (1-x)^{b-1}(1+x)^{a-1}
    x, w = special.roots_jacobi(n, b-1, a-1)
    return (1+x)/2, w/w.sum()

# T3: Gaussian scale-mixture QP. mu = sum p_i N(0, v_i P_V).  SIGReg_pop exact (given Beta quad):
#   sum p_i p_j E sqrt(2pi/(1+B(v_i+v_j)/1 ... )) etc.
def scale_mix_QP(d, k, vgrid):
    a, b = k/2, (d-k)/2
    B, w = beta_nodes(a, b)
    V = np.asarray(vgrid)
    # psi_u(t)=sum p_i exp(-v_i B t^2/2)
    K = np.einsum('q,ijq->ij', w, np.sqrt(2*np.pi/(1 + B[None,None,:]*(V[:,None,None]+V[None,:,None]))))
    c = np.einsum('q,iq->i', w, np.sqrt(2*np.pi/(2 + B[None,:]*V[:,None])))
    c0 = math.sqrt(2*math.pi/3)
    f = lambda p: p@K@p - 2*c@p + c0
    g = lambda p: 2*K@p - 2*c
    n = len(V)
    # Frank-Wolfe / away-free: use SLSQP from several starts
    best = None
    for start in range(3):
        p0 = rng.dirichlet(np.ones(n)) if start else np.ones(n)/n
        r = optimize.minimize(f, p0, jac=g, method='SLSQP', bounds=[(0,1)]*n,
                              constraints=[{'type':'eq','fun':lambda p: p.sum()-1,'jac':lambda p: np.ones(n)}],
                              options={'maxiter':2000,'ftol':1e-15})
        if best is None or r.fun < best.fun: best = r
    return best.fun, best.x, f
for (d,k) in ([(2,1),(3,1),(3,2),(4,2),(5,4),(6,4),(8,2),(16,8),(16,15),(64,3)] if want('T3') else []):
    vg = np.concatenate([[0,0.25,0.5,0.75,0.9], np.geomspace(1,1e5,70)])
    val, p, f = scale_mix_QP(d,k,vg)
    MV[(d,k)] = MV.get((d,k)) or m_dk(d,k); m = float(MV[(d,k)])
    below1 = p[vg<1].sum(); at1 = p[np.isclose(vg,1)].sum()
    record(f"scale-mix QP >= m  d={d},k={k}", val >= m - 1e-9, f"QPmin={val:.10f} m={m:.10f} gap={val-m:.2e} mass(v<1)={below1:.2e} mass(v=1)={at1:.4f} 2^-b={2**(-(d-k)/2):.4f}")
    # best single Gaussian N(0,v P_V)
    B, w = beta_nodes(k/2,(d-k)/2)
    def gauss_val(v): return float(w@(np.sqrt(2*np.pi/(1+2*B*v)) - 2*np.sqrt(2*np.pi/(2+B*v))) + math.sqrt(2*math.pi/3))
    r = optimize.minimize_scalar(gauss_val, bounds=(0,1e4), method='bounded', options={'xatol':1e-10})
    record(f"best centred isotropic Gaussian strictly above m d={d},k={k}", r.fun > m + 1e-7, f"best v={r.x:.4f} val={r.fun:.8f} excess={r.fun-m:.3e}")

# T4: k=1 general (non-symmetric, atomic) laws: QP over atoms on a grid of R; and random atomic laws
def k1_funcs(d):
    a, b = 0.5, (d-1)/2
    B, w = beta_nodes(a, b, 300)
    def val(y, p):
        D = y[:,None]-y[None,:]
        K = np.einsum('q,ijq->ij', w, math.sqrt(2*math.pi)*np.exp(-B[None,None,:]*D[:,:,None]**2/2))
        c = np.einsum('q,iq->i', w, math.sqrt(math.pi)*np.exp(-B[None,:]*y[:,None]**2/4))
        return p@K@p - 2*c@p + math.sqrt(2*math.pi/3), K, c
    return val
for d in ([2,3,4,16] if want('T4') else []):
    val = k1_funcs(d); MV[(d,1)] = MV.get((d,1)) or m_dk(d,1); m = float(MV[(d,1)])
    worst = 1e9
    for trial in range(300):
        n = rng.integers(1,12)
        scale = 10**rng.uniform(-2,2.5)
        y = rng.standard_cauchy(n)*scale if trial%2 else rng.normal(size=n)*scale + rng.normal()*scale
        p = rng.dirichlet(np.ones(n)*10**rng.uniform(-1,1))
        v,_,_ = val(y,p); worst = min(worst, v-m)
    record(f"k=1 random atomic laws >= m  d={d}", worst > 0, f"min excess={worst:.3e}")
    # QP on atoms grid (symmetric geometric grid + 0)
    g = np.geomspace(0.05, 3e3, 90); y = np.concatenate([-g[::-1],[0],g])
    _, K, c = val(y, np.ones(len(y))/len(y))
    n = len(y); f = lambda p: p@K@p - 2*c@p + math.sqrt(2*math.pi/3)
    r = optimize.minimize(f, np.ones(n)/n, jac=lambda p: 2*K@p-2*c, method='SLSQP', bounds=[(0,1)]*n,
                          constraints=[{'type':'eq','fun':lambda p: p.sum()-1,'jac':lambda p: np.ones(n)}], options={'maxiter':3000,'ftol':1e-15})
    record(f"k=1 atomic-grid QP >= m d={d}", r.fun >= m - 1e-9, f"QPmin={r.fun:.9f} m={m:.9f} gap={r.fun-m:.2e}")

# T5: exact identity (a) for k=1 atomic non-symmetric laws:  SIGReg - m = 2 E_w int_0^inf N(s/sqrt2)|Phi(sw)-Psi*(s)|^2 ds
def identity_k1(d, y, p):
    a, b = mp.mpf(1)/2, mp.mpf(d-1)/2
    val = k1_funcs(d); lhs = val(np.array(y,float), np.array(p,float))[0] - float(MV[(d,1)])
    def integrand(s):
        ph = sum(pj*mp.exp(1j*s*yj) for pj,yj in zip(p,y))
        ps = Psi(s,a,b)
        # E_w over w=+-1: |Phi(s)-Psi|^2 and |conj Phi - Psi|^2 are equal since Psi real
        return N_mp(s/mp.sqrt(2),a,b)*abs(ph-ps)**2
    rhs = 2*mp.quad(integrand, [0,1e-6,1e-3,0.05,0.3,1,2,3,4,6,8,11,14])
    return lhs, float(rhs)
for d,(y,p) in itertools.product([2,3,5] if want('T5') else [],[([0.0],[1.0]),([1.7],[1.0]),([-0.6,0.3,2.0],[0.2,0.5,0.3]),([-3.0,0.1,0.7,5.0],[0.1,0.4,0.4,0.1])]):
    if (d,1) not in MV: MV[(d,1)] = m_dk(d,1)
    lhs, rhs = identity_k1(d,y,p)
    record(f"identity (a) k=1 d={d} atoms={y}", abs(lhs-rhs) < 2e-7, f"lhs={lhs:.9f} rhs={rhs:.9f}")

# T6: Monte Carlo over the actual sphere and a random subspace (no Beta reduction): k=2,d=5 and k=3,d=4, atomic mu on V
for (d,k) in ([(5,2),(4,3),(3,1)] if want('T6') else []):
    Q,_ = np.linalg.qr(rng.normal(size=(d,k)))
    n = 4; Y = rng.normal(size=(n,k))*1.5 + 0.5; p = rng.dirichlet(np.ones(n)); Z = Y@Q.T
    U = rng.normal(size=(200000,d)); U /= np.linalg.norm(U,axis=1,keepdims=True)
    proj = U@Z.T                                   # (M,n)
    Dm = proj[:,:,None]-proj[:,None,:]
    S = math.sqrt(2*math.pi)*np.einsum('i,j,mij->m',p,p,np.exp(-Dm**2/2)) - 2*math.sqrt(math.pi)*(np.exp(-proj**2/4)@p) + math.sqrt(2*math.pi/3)
    mc, se = S.mean(), S.std()/math.sqrt(len(S))
    # RHS of (a): m + 2 E_w int N(s/sqrt2)|Phi(sw)-Psi*(s)|^2 ds, E_w by MC over w on S^{k-1}, s by Gauss-Legendre
    a, b = mp.mpf(k)/2, mp.mpf(d-k)/2
    if (d,k) not in MV: MV[(d,k)] = m_dk(d,k)
    xs, ws = np.polynomial.legendre.leggauss(100)
    segs = [(1e-9,0.5),(0.5,2),(2,5),(5,12)]
    sv = np.concatenate([(hi-lo)/2*xs+(hi+lo)/2 for lo,hi in segs]); wv = np.concatenate([(hi-lo)/2*ws for lo,hi in segs])
    Nh = np.array([float(N_mp(s/mp.sqrt(2),a,b)) for s in sv]); Ps = np.array([float(Psi(mp.mpf(s),a,b)) for s in sv])
    W = rng.normal(size=(4000,k)); W /= np.linalg.norm(W,axis=1,keepdims=True)
    ph = np.einsum('j,wsj->ws', p, np.exp(1j*sv[None,:,None]*(W@Y.T)[:,None,:]))
    rhsw = 2*(np.abs(ph-Ps[None,:])**2*Nh[None,:])@wv
    rhs = float(MV[(d,k)]) + rhsw.mean(); se2 = rhsw.std()/math.sqrt(len(rhsw))
    record(f"sphere-MC SIGReg vs identity (a) d={d},k={k}", abs(mc-rhs) < 5*(se+se2)+1e-4, f"MC={mc:.5f}+-{se:.5f} formula={rhs:.5f}+-{se2:.5f}")

# T7: (b) complete monotonicity of x -> E exp(-xT') = e^{x/2} N(sqrt x)/N(sqrt(x/2)) = U(b,c,x)/U(b,c,x/2); limits 1 at 0, 2^-b at inf
mp.mp.dps = 50
def h(x, a, b):
    c = mp.mpf(3)/2 - a
    return mp.hyperu(b, c, x)/mp.hyperu(b, c, x/2)
for (d,k) in ([(2,1),(3,1),(3,2),(4,1),(4,3),(5,4),(8,2),(16,1),(16,15),(64,3),(64,63),(200,1)] if want('T7') else []):
    a, b = mp.mpf(k)/2, mp.mpf(d-k)/2
    bad = []
    for x in [mp.mpf('0.003'), mp.mpf('0.05'), mp.mpf('0.5'), 2, 7, 25]:
        for n in range(0, 7):
            v = (-1)**n * mp.diff(lambda t: h(t,a,b), x, n)
            if v < 0: bad.append((float(x), n, mp.nstr(v,5)))
    lim0 = h(mp.mpf('1e-40'), a, b); liminf = h(mp.mpf('1e7'), a, b)
    # Hankel/exponentially-convex test: [h(x_i+x_j)] PSD
    xs = [mp.mpf(i)*mp.mpf('0.35')+mp.mpf('0.01') for i in range(9)]
    M = mp.matrix(9,9)
    for i in range(9):
        for j in range(9): M[i,j] = h(xs[i]+xs[j], a, b)
    ev = mp.eigsy(M, eigvals_only=True); mineig = min(ev)
    record(f"T' Laplace transform CM d={d},k={k}", not bad and mineig > -mp.mpf('1e-35') and abs(liminf-2**(-b))<1e-4 and (abs(lim0-1)<0.05),
           f"bad={bad[:3]} mineig={mp.nstr(mineig,3)} h(0+)={mp.nstr(lim0,6)} h(inf)={mp.nstr(liminf,8)} 2^-b={mp.nstr(2**(-b),8)}")
# inverse Laplace of h - 2^-b : density of T' on (0,inf) should be >= 0
mp.mp.dps = 30
for (d,k) in ([(2,1),(3,1),(3,2),(5,4),(8,2),(16,8),(16,1)] if want('T7b') else []):
    a, b = mp.mpf(k)/2, mp.mpf(d-k)/2
    F = lambda p: h(p,a,b) - 2**(-b)
    vals = []
    for t in [0.02,0.1,0.3,1,3,10,40]:
        try: vals.append(mp.invertlaplace(F, t, method='talbot', degree=24))
        except Exception as e: vals.append(mp.nan)
    ok = all((v > -mp.mpf('1e-8')) for v in vals if not mp.isnan(v))
    record(f"density of T' (inverse Laplace) >= 0 d={d},k={k}", ok, "f(t)=" + ",".join(mp.nstr(mp.re(v),4) for v in vals))

# T8: (c2) Cov scalar = 2 E T = -2 d/dx [N(sqrt x)/N(sqrt(x/2))] at 0 ;  (c3) divergence for k<=3
mp.mp.dps = 40
def phiT(x, a, b): return mp.exp(-x/2)*h(x, a, b)
for (d,k) in ([(5,4),(6,4),(6,5),(9,7),(16,8),(64,63),(64,4)] if want('T8') else []):
    a, b = mp.mpf(k)/2, mp.mpf(d-k)/2
    x = mp.mpf('1e-9')
    ET2 = 2*(1-phiT(x,a,b))/x
    target = mp.mpf(d-3)/(k-3)
    tol = 2e-3 if k == 4 else 1e-4      # k=4: slow sqrt(x)-type convergence expected
    xs = [mp.mpf(10)**(-j) for j in (6,10,14,18)]
    seq = [mp.nstr(2*(1-phiT(t,a,b))/t, 10) for t in xs]
    record(f"(c2) 2E[T]=(d-3)/(k-3) d={d},k={k}", abs(2*(1-phiT(xs[-1],a,b))/xs[-1]-target) < tol*target and target > mp.mpf(d)/k, f"target={mp.nstr(target,10)} seq={seq}")
for (d,k) in ([(2,1),(3,1),(3,2),(4,3),(16,1),(16,2),(16,3)] if want('T8') else []):
    a, b = mp.mpf(k)/2, mp.mpf(d-k)/2
    seq = [2*(1-phiT(mp.mpf(10)**(-j),a,b))/mp.mpf(10)**(-j) for j in (4,8,16,32)]
    record(f"(c3) E T diverges d={d},k={k}", all(seq[i+1] > seq[i]*1.2 for i in range(3)), "seq=" + ",".join(mp.nstr(v,6) for v in seq))

# T9: direct (B,t)-space evaluation of SIGReg_pop(mu*) using psi_u(t)=Psi*(|t| sqrt B)  vs m
mp.mp.dps = 15
for (d,k) in ([(3,2),(5,4),(3,1),(8,2)] if want('T9') else []):
    a, b = mp.mpf(k)/2, mp.mpf(d-k)/2
    def inner(Bv):
        f = lambda t: (Psi(t*mp.sqrt(Bv),a,b) - mp.exp(-t*t/2))**2*mp.exp(-t*t/2)
        return 2*mp.quad(f, [0,0.5,1.5,3,6,10])
    Bn, wn = beta_nodes(float(a), float(b), 24)
    val = sum(float(wi)*inner(mp.mpf(float(Bi))) for Bi,wi in zip(Bn,wn))
    record(f"SIGReg_pop(mu*) computed from definition = m  d={d},k={k}", abs(val-MV[(d,k)]) < 2e-6, f"val={mp.nstr(val,10)} m={mp.nstr(MV[(d,k)],10)}")

print("\nTESTS_RUN", TESTS, "FAILS", len(FAILS))
for f in FAILS: print("  FAILED:", f)
