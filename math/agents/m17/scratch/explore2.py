import numpy as np, mpmath as mp
from scipy import integrate, optimize, special
mp.mp.dps=30
def Lm(x,k,d):
    a=mp.mpf(k-1)/2; b=mp.mpf(d-k)/2
    if d==k: return mp.e**(-x)
    return mp.e**(-x)*mp.gamma(b)*mp.hyperu(b,1-a,x)/mp.beta(mp.mpf(k)/2,b)
def Lq(x,k,d):
    f=lambda B: B**-0.5*np.exp(-x/B)*special.beta(k/2,(d-k)/2)**-1*B**(k/2-1)*(1-B)**((d-k)/2-1)
    return integrate.quad(f,0,1,limit=200)[0]
print(Lm(0.7,2,5),Lq(0.7,2,5),Lm(0.3,3,4),Lq(0.3,3,4),Lm(0.3,1,3),Lq(0.3,1,3),Lm(1.3,4,6),Lq(1.3,4,6))
def psi(s,k,d):
    s=mp.mpf(s)
    if s==0: return mp.mpf(1)
    return Lm(s*s,k,d)/Lm(s*s/2,k,d)
def Sstar(k,d):
    f=lambda s: Lm(s*s,k,d)**2/Lm(s*s/2,k,d)
    return mp.sqrt(2*mp.pi/3)-2*mp.quad(f,[0,0.01,0.1,1,3,8,20])
SQ=np.sqrt(2*np.pi)
def h(s): return SQ*((2*s+1)**-0.5-2*(s+2)**-0.5+3**-0.5)
def gaussbest(k,d):
    F=lambda lam: integrate.quad(lambda B: h(lam*B)*special.beta(k/2,(d-k)/2)**-1*B**(k/2-1)*(1-B)**((d-k)/2-1),0,1,limit=200)[0]
    r=optimize.minimize_scalar(F,bounds=(0.1,50*d/k),method='bounded',options=dict(xatol=1e-10))
    return r.x,r.fun
for k,d in [(1,2),(1,3),(2,3),(2,4),(3,4),(2,6),(3,6),(5,10),(9,10),(4,8),(1,10),(2,100)]:
    print(k,d,'S*=',mp.nstr(Sstar(k,d),12),'best Gaussian',gaussbest(k,d), 'psi(1)',mp.nstr(psi(1,k,d),8),'limit',2**(-(d-k)/2), mp.nstr(psi(6,k,d)*mp.e**18,8))
# CM check of phi(x)=L(x)/L(x/2)
for k,d in [(1,2),(2,3),(3,5),(4,8),(1,7)]:
    ok=True
    for x in [0.01,0.1,0.5,1,3,10]:
        for n in range(0,9):
            v=mp.diff(lambda t: Lm(t,k,d)/Lm(t/2,k,d),x,n)
            if (-1)**n*v<0: ok=False;print('CM FAIL',k,d,x,n,v)
    print('CM',k,d,ok)
