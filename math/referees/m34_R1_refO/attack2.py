# Recheck in 50-digit arithmetic every (T) instance whose float64 gap ratio was negative.
import numpy as np, mpmath as mp
from scipy.optimize import minimize
mp.mp.dps=50
rng=np.random.default_rng(1)
SQ=np.sqrt(2*np.pi); c0=SQ*(1-2**-1.5); S0=SQ*(1-np.sqrt(2)+1/np.sqrt(3))
def S_f(x,p):
    D=x[:,None]-x[None,:]
    return SQ*(p@np.exp(-D**2/2)@p)-2*np.sqrt(np.pi)*(p@np.exp(-x**2/4))+np.sqrt(2*np.pi/3)
def ratio_mp(x,p):
    x=[mp.mpf(float(a)) for a in x]; p=[mp.mpf(float(a)) for a in p]; s=sum(p); p=[a/s for a in p]
    mu=sum(a*b for a,b in zip(x,p)); x=[a-mu for a in x]; v=sum(b*a*a for a,b in zip(x,p))
    if v==0: return None
    A=sum(pi*pj*mp.e**(-(xi-xj)**2/2) for xi,pi in zip(x,p) for xj,pj in zip(x,p))
    B=sum(pi*mp.e**(-xi**2/4) for xi,pi in zip(x,p))
    S=mp.sqrt(2*mp.pi)*A-2*mp.sqrt(mp.pi)*B+mp.sqrt(2*mp.pi/3)
    S0m=mp.sqrt(2*mp.pi)*(1-mp.sqrt(2)+1/mp.sqrt(3)); c0m=mp.sqrt(2*mp.pi)*(1-mp.mpf(2)**-1.5)
    return (S-S0m+c0m*v)/v, v
neg=0; mn=mp.inf; cnt=0
for k in range(5000):
    m=rng.integers(2,12); scale=10**rng.uniform(-3,2)
    x=rng.standard_t(rng.uniform(.5,5),size=m)*scale; p=rng.dirichlet(np.ones(m)*rng.uniform(.05,3)); x-=p@x
    v=p@x**2; g=S_f(x,p)-S0+c0*v
    if v>0 and g/v<1e-6:
        r=ratio_mp(x,p); cnt+=1
        if r: mn=min(mn,r[0]); neg+= r[0]<0
print("random: rechecked",cnt,"near-zero/negative float instances in mp; negatives in mp:",neg,"min mp ratio",mp.nstr(mn,5))
def obj(th,m):
    x=th[:m]; p=np.exp(np.clip(th[m:],-50,50)); p/=p.sum(); x=x-p@x; v=p@x**2; return (S_f(x,p)-S0+c0*v)/max(v,1e-300)
neg=0; mn=mp.inf
for k in range(150):
    m=rng.integers(2,8); th=np.r_[rng.normal(size=m)*10**rng.uniform(-2,1),rng.normal(size=m)]
    r=minimize(obj,th,args=(m,),method='Nelder-Mead',options={'maxiter':2000})
    x=r.x[:m]; p=np.exp(np.clip(r.x[m:],-50,50)); p/=p.sum()
    rr=ratio_mp(x,p)
    if rr: mn=min(mn,rr[0]); neg+=rr[0]<0
print("adversarial NM: float min possibly negative from cancellation; mp recheck of 150 optima: negatives",neg,"min mp ratio",mp.nstr(mn,5))
