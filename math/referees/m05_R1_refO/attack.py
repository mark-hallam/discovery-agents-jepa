# Independent attack on m05/R1, written from SETTING+STATEMENT only.
import numpy as np, mpmath as mp, sympy as sp
mp.mp.dps = 40
rng = np.random.default_rng(1)
fails = []; n = 0
def g(v): return 1/mp.sqrt(2*v+1) - 2/mp.sqrt(v+2) + 1/mp.sqrt(3)
def rho(v):
    p,q,s = mp.sqrt(2*v+1), mp.sqrt(v+2), mp.sqrt(3)
    return 2*s*(p+q+s)/(3*p*q*(p+s)*(q+s)*(p+q))
def S_quad(v):  # S(u) by direct numerical integration, y ~ N(0,v)
    f = lambda t: (mp.exp(-v*t**2/2) - mp.exp(-t**2/2))**2 * mp.exp(-t**2/2)
    return mp.quad(f, [-mp.inf, 0, mp.inf])
# (a)
for v in [0, mp.mpf('1e-12'), 0.3, 1, 2, 7.5, 100, 1e6]:
    n += 1; v = mp.mpf(v)
    if abs(S_quad(v) - mp.sqrt(2*mp.pi)*g(v)) > mp.mpf('1e-25')*(1+S_quad(v)): fails.append(('a', v))
# (b) symbolic identity
v = sp.symbols('v', nonnegative=True)
p,q,s = sp.sqrt(2*v+1), sp.sqrt(v+2), sp.sqrt(3)
gs = 1/p - 2/q + 1/s; rs = 2*s*(p+q+s)/(3*p*q*(p+s)*(q+s)*(p+q))
for val in [sp.Rational(0), sp.Rational(1,3), 1, 2, 5, sp.Rational(97,7)]:
    n += 1
    d_ = sp.N(gs.subs(v,val) - rs.subs(v,val)*(val-1)**2, 50)
    if abs(d_) > 1e-40: fails.append(('b-identity', val, d_))
# monotonicity of rho on a dense grid incl. large v
grid = [mp.mpf(x) for x in np.concatenate([np.linspace(0,5,2001), np.logspace(0.7,12,500)])]
vals = [rho(x) for x in grid]; n += 1
if any(vals[i+1] > vals[i] for i in range(len(vals)-1)): fails.append('rho not monotone')
if any(x <= 0 for x in vals): fails.append('rho not positive')
n += 1
if abs(rho(1) - 1/(12*mp.sqrt(3))) > 1e-30 or abs(rho(0)-g(0))>1e-30: fails.append('constants')
# (c),(d) via Monte Carlo-free exact sphere average? use MC with many directions + also exact for d=1,2
def sig_pop_mc(Sig, N=200000):
    d = Sig.shape[0]; U = rng.standard_normal((N,d)); U /= np.linalg.norm(U,axis=1,keepdims=True)
    vv = np.einsum('ij,jk,ik->i',U,Sig,U)
    gv = 1/np.sqrt(2*vv+1) - 2/np.sqrt(vv+2) + 1/np.sqrt(3)
    return np.sqrt(2*np.pi)*gv.mean(), np.sqrt(2*np.pi)*gv.std()/np.sqrt(N)
def bounds(Sig):
    d = Sig.shape[0]; lam = np.linalg.eigvalsh(Sig); tau = lam.mean(); V = ((lam-tau)**2).mean()
    M = (tau-1)**2 + 2*V/(d+2)
    return float(mp.sqrt(2*mp.pi)*rho(max(lam.max(),0)))*M, float(mp.sqrt(2*mp.pi)*rho(0))*M
for trial in range(300):
    n += 1
    d = int(rng.choice([1,2,3,5,10,40]))
    kind = trial % 5
    if kind == 0: A = rng.standard_normal((d,d)); Sig = A@A.T*rng.uniform(0,3)
    elif kind == 1: Sig = np.diag(rng.exponential(1,d)**3)
    elif kind == 2: lam = np.zeros(d); lam[0] = rng.uniform(0,50); Sig = np.diag(lam)  # rank 1
    elif kind == 3: Sig = np.eye(d)*rng.uniform(0,3)
    else: Sig = np.diag(1+rng.uniform(-1e-3,1e-3,d))
    val, se = sig_pop_mc(Sig, 100000)
    lo, hi = bounds(Sig)
    if val < lo - 5*se - 1e-12 or val > hi + 5*se + 1e-12: fails.append(('c', d, kind, lo, val, hi))
    if np.trace(Sig) > 1e-9:
        tau = np.trace(Sig)/d; St = Sig/tau; PR = np.trace(Sig)**2/np.trace(Sig@Sig)
        lam = np.linalg.eigvalsh(Sig)
        c0 = float(mp.sqrt(2*mp.pi))*(2/(d+2))*(d/PR-1)
        lo2, hi2 = c0*float(rho(lam.max()/tau)), c0*float(rho(0))
        val2, se2 = sig_pop_mc(St, 100000)
        if val2 < lo2-5*se2-1e-12 or val2 > hi2+5*se2+1e-12: fails.append(('d', d, lo2, val2, hi2))
# exact d=1 and d=2 check of identity E(v-1)^2 = M with quadrature over angle
for lam1, lam2 in [(0,0),(3,0),(0.2,5),(1,1)]:
    n += 1
    vals = mp.quad(lambda th: g(lam1*mp.cos(th)**2+lam2*mp.sin(th)**2), [0, 2*mp.pi])/(2*mp.pi)*mp.sqrt(2*mp.pi)
    Sig = np.diag([lam1,lam2]).astype(float); lo,hi = bounds(Sig)
    if not (lo - 1e-12 <= vals <= hi + 1e-12): fails.append(('c-exact2d', lam1, lam2, lo, vals, hi))
# Sigma = 0 equality with collapse constant
n += 1
lo,hi = bounds(np.zeros((4,4)))
if abs(hi - float(mp.sqrt(2*mp.pi)*g(0))) > 1e-12: fails.append('Sigma=0 eq')
# (e) thresholds: c=sqrt2, every 14<=r<d
g2 = g(2); r0 = rho(0)
for d in list(range(15, 400)) + [10**4, 10**6, 10**9]:
    for r in ([14, 15, d-1, d//2] if d > 15 else [14]):
        if not (14 <= r < d): continue
        n += 1
        if not (2*r0*(d-r)/(r*(d+2)) < g2): fails.append(('e-threshold', d, r))
# show r=13 fails for large d (so 14 is the edge)
print('r=13,d=1e6 condition:', 2*r0*(10**6-13)/(13*(10**6+2)) < g2)
# (e) actual SIGReg comparison by exact formula (Sigma diag): MC + exact M for B_r
for d, r in [(15,14),(40,14),(200,14),(200,199)]:
    n += 1
    Sig = np.diag([d/r]*r + [0]*(d-r)); vB, se = sig_pop_mc(Sig, 200000)
    vA = float(mp.sqrt(2*mp.pi)*g2)
    if not vB + 5*se < vA: fails.append(('e-ranking', d, r, vB, vA))
# probe risks for B_r and A_c by sampling
d, r = 20, 14; Ns = 200000; s_ = rng.standard_normal((Ns,d))
for name, Z in [('A', np.sqrt(2)*s_), ('B', np.sqrt(d/r)*np.concatenate([s_[:,:r], np.zeros((Ns,d-r))],1))]:
    X = np.c_[Z, np.ones(Ns)]; w,*_ = np.linalg.lstsq(X, s_[:,-1], rcond=None)
    print('probe risk', name, np.mean((s_[:,-1]-X@w)**2))
n += 1
print('tests_run', n, 'failures', fails)
