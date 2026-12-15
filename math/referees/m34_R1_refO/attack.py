# Independent attack on m34/R1, written from SETTING+STATEMENT only.
import numpy as np, mpmath as mp
from scipy.optimize import minimize
from scipy.integrate import quad
rng=np.random.default_rng(1)
SQ=np.sqrt(2*np.pi); c0=SQ*(1-2**-1.5); S0=SQ*(1-np.sqrt(2)+1/np.sqrt(3))
results=[]
def S_discrete(x,p):
    # closed form: S = sqrt(2pi) E exp(-(Z1-Z2)^2/2) - 2 sqrt(pi) E exp(-Z^2/4) + sqrt(2pi/3)
    D=x[:,None]-x[None,:]
    return SQ*(p@np.exp(-D**2/2)@p) - 2*np.sqrt(np.pi)*(p@np.exp(-x**2/4)) + np.sqrt(2*np.pi/3)
def S_numeric(x,p):
    f=lambda t: abs(np.sum(p*np.exp(1j*t*x))-np.exp(-t*t/2))**2*np.exp(-t*t/2)
    return quad(f,-np.inf,np.inf,limit=400)[0]
# 0. constants and closed form check
assert abs(c0-1.62040134917)<1e-10 and abs(S0-0.40892308193)<1e-10
for k in range(20):
    m=rng.integers(2,6); x=rng.normal(size=m)*rng.uniform(.1,3); p=rng.dirichlet(np.ones(m)); x-=p@x
    assert abs(S_discrete(x,p)-S_numeric(x,p))<1e-7
print(flush=True) or results.append("closed form for S matches direct integration on 20 laws")
# 1. (T): S(P) >= S0 - c0 v, random + adversarial discrete laws
def gap(x,p): v=p@x**2; return S_discrete(x,p)-S0+c0*v, v
worst=np.inf; ntest=0
for k in range(5000):
    m=rng.integers(2,12); scale=10**rng.uniform(-3,2)
    x=rng.standard_t(rng.uniform(.5,5),size=m)*scale; p=rng.dirichlet(np.ones(m)*rng.uniform(.05,3)); x-=p@x
    g,v=gap(x,p); ntest+=1
    if v>0: worst=min(worst,g/v)
print(flush=True) or results.append(f"(T) random: {ntest} laws, min (S-S0+c0 v)/v = {worst:.3e}")
def obj(th,m):
    x=th[:m]; p=np.exp(np.clip(th[m:],-50,50)); p/=p.sum(); x=x-p@x; g,v=gap(x,p); return g/max(v,1e-300)
best=np.inf
for k in range(150):
    m=rng.integers(2,8); th=np.r_[rng.normal(size=m)*10**rng.uniform(-2,1),rng.normal(size=m)]
    r=minimize(obj,th,args=(m,),method='Nelder-Mead',options={'maxiter':2000,'xatol':1e-12,'fatol':1e-14})
    best=min(best,r.fun); ntest+=1
print(flush=True) or results.append(f"(T) adversarial Nelder-Mead 400 runs: min ratio = {best:.3e} (should be >=0, approaching 0 only as v->0)")
# continuous laws: Gaussian, uniform, Laplace, mixtures
mp.mp.dps=30
def s_gauss(v): return SQ*((2*v+1)**-.5-2*(v+2)**-.5+3**-.5)
vs=np.r_[np.logspace(-8,4,200)]
print(flush=True) or results.append(f"(T) Gaussian min gap/v over v in[1e-8,1e4]: {min((s_gauss(v)-S0+c0*v)/v for v in vs):.3e}")
# 1b sharpness: (S(eps Z)-S0)/(eps^2 v) -> -c0, high precision
def S_mp(x,p,eps):
    x=[mp.mpf(a)*eps for a in x]; p=[mp.mpf(a) for a in p]
    A=sum(pi*pj*mp.e**(-(xi-xj)**2/2) for xi,pi in zip(x,p) for xj,pj in zip(x,p))
    B=sum(pi*mp.e**(-xi**2/4) for xi,pi in zip(x,p))
    return mp.sqrt(2*mp.pi)*A-2*mp.sqrt(mp.pi)*B+mp.sqrt(2*mp.pi/3)
x=[-1,0,3]; p=[0.5,0.3,0.2]; mu=sum(a*b for a,b in zip(x,p)); x=[a-mu for a in x]; v=sum(b*a*a for a,b in zip(x,p))
S0m=mp.sqrt(2*mp.pi)*(1-mp.sqrt(2)+1/mp.sqrt(3))
for e in [mp.mpf('1e-2'),mp.mpf('1e-4'),mp.mpf('1e-6')]:
    print(flush=True) or results.append(f"sharpness eps={e}: ratio={mp.nstr((S_mp(x,p,e)-S0m)/(e**2*v),15)} vs -c0={-c0:.12f}")
# 2. (a)/(b) on random discrete worlds, d=1, n=2 or 3, G_meas computed exactly for discrete (x,x')
def world(n,m):
    X=rng.normal(size=(m,n)); # support points of x; x' = one of two futures
    A=rng.normal(size=(n,n))*rng.uniform(0,1.5)
    fut=np.stack([X@A.T, -X@A.T+rng.normal(size=(m,n))*rng.uniform(0,1)],1) # (m,2,n)
    Xall=np.repeat(X,2,0); Yall=fut.reshape(-1,n); q=np.ones(2*m)/(2*m); Xall=Xall-q@Xall; Yall=Yall-q@Yall
    # enforce stationarity loosely not needed for inequality (a); for threshold we just compute kappa from data
    return Xall,Yall,q
def kappa_meas_ratio(w,X,Y,q):
    z=X@w; zp=Y@w; v=q@z**2
    # conditional variance of zp given z (group identical z)
    keys=np.round(z,12); u=0
    for k in np.unique(keys):
        I=keys==k; qq=q[I]; m=(qq@zp[I])/qq.sum(); u+=qq@(zp[I]-m)**2
    return u,v
viol=0; nw=0
for trial in range(300):
    n=rng.integers(1,4); X,Y,q=world(n,rng.integers(2,6))
    lam=rng.uniform(0.01,0.99)
    for j in range(20):
        w=rng.normal(size=n)*10**rng.uniform(-3,1); z=X@w; zc=z-q@z
        # inequality (a) with best measurable g (no stationarity needed for this bound)
        u,v=kappa_meas_ratio(w,X,Y,q)
        Sz=S_discrete(z-q@z*0,q)  # law of z (mean not forced 0 here, so use centred version)
        zc_mean=q@z
        if abs(zc_mean)>1e-12:
            X=X-q@X; Y=Y-q@Y; continue
        L=(1-lam)*u+lam*S_discrete(z,q)
        rhs=lam*S0+(1-lam)*u-lam*c0*v; nw+=1
        if L<rhs-1e-12: viol+=1
print(flush=True) or results.append(f"(a) inequality L >= lam S0 + (1-lam)u - lam c0 v: {nw} checks, violations={viol}")
ntest+=nw
# 3. stationary Gaussian-like / two-future world: threshold iff, scalar n=1
# x in {+-1}, x' = x w.p. a, -x w.p. 1-a ... plus future ambiguity; stationary since x' symmetric
def scan(n_pts, a):
    # n=1: x = +-1 ; x' = s*x where s=+1 w.p. a else -1  -> rho = 2a-1
    rho=2*a-1; kap={'id':2*(1-rho),'lin':1-rho**2,'meas':1-rho**2}
    out={}
    for G,k in kap.items():
        ls=k/(k+c0)
        for lam,expect in [(ls*(1-1e-6),False),(ls*(1+1e-6) if ls*(1+1e-6)<1 else None,True)]:
            if lam is None: continue
            # minimise over scale c of z = c x (+-c), u = k c^2
            f=lambda c: (1-lam)*k*c*c+lam*S_discrete(np.array([c,-c]),np.array([.5,.5]))-lam*S0
            cs=np.r_[np.logspace(-5,2,800)]
            mn=min(f(c) for c in cs)
            out[(G,expect)]=mn
    return out
for a in [0.5,0.6,0.9,0.99,1.0]:
    o=scan(2,a); print(flush=True) or results.append(f"two-future world a={a}: "+", ".join(f"{G}{'>' if e else '<'}thr min(L-lamS0)={m:.2e}" for (G,e),m in o.items()))
# 4. (c) Gaussian exact optimum
from scipy.optimize import brentq
for k in range(200):
    kap=rng.uniform(0,3); ls=kap/(kap+c0); lam=rng.uniform(ls,1)
    rhs=(1-lam)*kap/(lam*SQ)
    F=lambda v:(2*v+1)**-1.5-(v+2)**-1.5-rhs
    vstar=1.0 if kap==0 else brentq(F,0,1)
    h=lambda v:(1-lam)*kap*v+lam*s_gauss(v)
    grid=np.r_[np.linspace(0,50,50001)]
    vg=grid[np.argmin(h(grid))]
    assert abs(vg-vstar)<1e-3, (kap,lam,vg,vstar)
    assert h(vstar)<lam*S0
    ntest+=1
print(flush=True) or results.append("(c) 200 random (kappa,lam): v* from equation matches grid argmin of (1-lam)kappa v+lam s(v) on [0,50], value < lam S0")
# kappa=0 case
lam=0.3; h=lambda v:lam*s_gauss(v); grid=np.linspace(0,50,50001); print(flush=True) or results.append(f"(c) kappa=0: argmin v={grid[np.argmin(h(grid))]:.5f} (claim 1)")
print("\n".join(results)); print("total tests ~",ntest)
