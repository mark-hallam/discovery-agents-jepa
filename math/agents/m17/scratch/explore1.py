import numpy as np
from scipy import integrate, optimize, special
SQ=np.sqrt(2*np.pi)
def Rm12(a):
    # E_u (u^T A u)^{-1/2}, u uniform on S^{d-1}, A=diag(a)>0
    a=np.asarray(a,float); d=len(a)
    c=np.sqrt(2)*np.exp(special.gammaln(d/2)-special.gammaln((d-1)/2))/np.sqrt(np.pi)
    # substitute s=x^2: int_0^inf 2 prod(1+2x^2 a)^{-1/2} dx
    f=lambda x: 2*np.prod(1+2*x*x*a)**-0.5
    v,_=integrate.quad(f,0,np.inf,epsabs=1e-13,epsrel=1e-13,limit=400)
    return c*v
def S(lam):
    lam=np.asarray(lam,float)
    return SQ*(Rm12(1+2*lam)-2*Rm12(2+lam)+1/np.sqrt(3))
print(S([1,1,1]), S([0,0,0]), SQ*(1-np.sqrt(2)+1/np.sqrt(3)))
# MC check
rng=np.random.default_rng(0)
def h(s): return SQ*((2*s+1)**-0.5-2*(s+2)**-0.5+3**-0.5)
lam=np.array([3.0,0.5,0,0]);u=rng.standard_normal((2000000,4));u/=np.linalg.norm(u,axis=1)[:,None]
print(S(lam), h((u*u)@lam).mean())
for d,k in [(3,2),(4,2),(6,2),(10,2),(30,2),(100,2),(6,3),(20,3),(100,3),(4,3),(10,5),(10,9)]:
    best=None
    for trial in range(6):
        x0=rng.uniform(-1,4,size=k)
        r=optimize.minimize(lambda x: S(np.concatenate([np.exp(x),np.zeros(d-k)])),x0,method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-12,maxiter=4000))
        if best is None or r.fun<best.fun: best=r
    # equal optimum
    r2=optimize.minimize_scalar(lambda x: S(np.concatenate([np.exp(x)*np.ones(k),np.zeros(d-k)])),bounds=(-2,10),method='bounded',options=dict(xatol=1e-10))
    print(d,k,'free:',np.sort(np.exp(best.x)),best.fun,'equal:',np.exp(r2.x),r2.fun, 'd/k',d/k)
