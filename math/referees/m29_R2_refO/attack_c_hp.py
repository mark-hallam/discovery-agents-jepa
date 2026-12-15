# Re-check of (c) negative ratios from attack.py: double-precision cancellation vs real violation.
# Optimise in float with var floor, then re-evaluate the best points at 60 digits.
import numpy as np, mpmath as mp
from scipy.optimize import minimize
mp.mp.dps=60; rng=np.random.default_rng(5)
def gap_mp(vals,p,N):
    vals=[mp.mpf(float(v)) for v in vals]; p=[mp.mpf(float(q)) for q in p]; s=sum(p); p=[q/s for q in p]
    m=sum(a*b for a,b in zip(vals,p)); var=sum(b*(a-m)**2 for a,b in zip(vals,p))
    # T_N(Y)-T_N(0) via the exact decomposition from (a) (closed form verified in attack.py)
    EV=mp.fsum(pi*pj*(1-mp.e**(-(vi-vj)**2/2)) for vi,pi in zip(vals,p) for vj,pj in zip(vals,p))
    EY=mp.fsum(pi*(1-mp.e**(-vi**2/4)) for vi,pi in zip(vals,p))
    c=mp.sqrt(mp.pi)*((N-1)*mp.sqrt(2)-mp.mpf(N)/2)
    d=-(N-1)*mp.sqrt(2*mp.pi)*EV+2*N*mp.sqrt(mp.pi)*EY
    return d+c*var, var
def gap_f(vals,p,N):
    m=p@vals; var=p@(vals-m)**2
    V=vals[:,None]-vals[None,:]
    EV=p@(-np.expm1(-V**2/2))@p; EY=p@(-np.expm1(-vals**2/4))
    c=np.sqrt(np.pi)*((N-1)*np.sqrt(2)-N/2)
    return -(N-1)*np.sqrt(2*np.pi)*EV+2*N*np.sqrt(np.pi)*EY+c*var, var
tests=0
for N in [2,3,4,10,100,1000,10**5]:
    worst=mp.inf; wpt=None
    for _ in range(40):
        k=int(rng.integers(2,6))
        def obj(x):
            vals=x[:k]; w=np.exp(np.clip(x[k:],-30,30)); p=w/w.sum()
            g,v=gap_f(vals,p,N); return g/(v+1e-8)
        x0=np.r_[rng.normal(0,rng.choice([.01,.3,1,3,10]),k),rng.normal(0,1,k)]
        r=minimize(obj,x0,method='Nelder-Mead',options={'maxiter':6000,'xatol':1e-12,'fatol':1e-15})
        x=r.x; w=np.exp(np.clip(x[k:],-30,30)); g,v=gap_mp(x[:k],w,N); tests+=1
        if v>0 and g/v<worst: worst=g/v; wpt=(x[:k],w/w.sum(),float(v))
    print(f"N={N}: min high-precision gap/Var over optimised points = {mp.nstr(worst,8)} (var at worst {wpt[2]:.2e})")
print("tests",tests)
