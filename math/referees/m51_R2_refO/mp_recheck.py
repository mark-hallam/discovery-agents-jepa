# Recheck the float-negative near-tight d=1 cases at 50 digits: SIGReg part of gap = b*[S(v)-S(w)+kappa*(v-w)] with v=W Sig W^T, w=v-r c^2
import numpy as np, mpmath as mp; mp.mp.dps=50
src=open('attack.py').read().split("tests=0")[0]; exec(src)
K=mp.sqrt(2*mp.pi)*(1-1/(2*mp.sqrt(2)))
def Smp(v): return mp.sqrt(2*mp.pi)*((1+2*v)**-0.5-2*(2+v)**-0.5+mp.mpf(3)**-0.5)
worst=mp.inf
for trial in range(400):
    n=int(rng.integers(1,4)); d=int(rng.integers(1,4))
    Sig,Delta,mus,P=randinst(n); a=rng.uniform(0.05,3); b=rng.uniform(0.05,3)
    W=rng.normal(size=(d,n))*rng.choice([1e-3,0.3,1,3]); i=int(rng.integers(n)); p=P[:,i]
    if d!=1: continue
    c=mp.mpf((W@Sig@p)[0]); v=mp.matrix((W@Sig@W.T).tolist())[0,0]
    for t in [mp.mpf('0.001'),mp.mpf('0.1'),mp.mpf('0.5'),1]:
        r=2*t-t*t; w=v-r*c*c
        g=Smp(v)-Smp(w)+K*(v-w); worst=min(worst,g/(v-w) if v>w else mp.inf)
print("d=1, 50 digits: min over cases of [S(v)-S(w)]/(v-w)+kappa =",mp.nstr(worst,10)," (>=0 means no violation)")
