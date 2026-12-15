# Re-run the (i) attack recording absolute gaps; recheck the most negative ones with mpmath (d=1) / adaptive quad (d=2,3)
import numpy as np, sys
sys.argv=['x']; src=open('attack.py').read().split("tests=0")[0]; exec(src)
import mpmath as mp; mp.mp.dps=40
def Smp(v): v=mp.mpf(v); return mp.sqrt(2*mp.pi)*((1+2*v)**-0.5-2*(2+v)**-0.5+mp.mpf(3)**-0.5)
rec=[]
for trial in range(400):
    n=int(rng.integers(1,4)); d=int(rng.integers(1,4))
    Sig,Delta,mus,P=randinst(n)
    a=rng.uniform(0.05,3); b=rng.uniform(0.05,3)
    W=rng.normal(size=(d,n))*rng.choice([1e-3,0.3,1,3])
    i=int(rng.integers(n)); p=P[:,i]; mu=mus[i]
    if trial%5==0: a=b*kappa/d/mu if mu>1e-9 else a
    c=W@Sig@p; L0=Lfun(W,Sig,Delta,a,b)
    for t in [1e-3,0.1,0.5,1.0]:
        Wt=W-t*np.outer(c,p); lhs=L0-Lfun(Wt,Sig,Delta,a,b); rhs=(2*t-t*t)*(a*mu-b*kappa/d)*(c@c)
        rec.append((lhs-rhs,lhs,rhs,d,t,trial,abs(L0)))
rec.sort(); print("5 most negative absolute gaps (gap,lhs,rhs,d,t,trial,|L|):")
for r in rec[:5]: print(r)
print("count gap<0:",sum(r[0]<0 for r in rec),"of",len(rec),"; most negative gap relative to |L|:",min(r[0]/r[6] for r in rec))
