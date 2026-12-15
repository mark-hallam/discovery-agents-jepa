# Independent attack on m51/R2, written from SETTING+STATEMENT only.
import numpy as np, mpmath as mp
from scipy import integrate, optimize, linalg
rng=np.random.default_rng(0)
kappa=float(mp.sqrt(2*mp.pi)*(1-1/(2*mp.sqrt(2))))
def S_direct(v):  # S for <u,z>~N(0,v), by numerical quadrature (independent of closed form)
    f=lambda t:(np.exp(-v*t*t/2)-np.exp(-t*t/2))**2*np.exp(-t*t/2)
    return integrate.quad(f,-np.inf,np.inf,epsabs=1e-14,epsrel=1e-13)[0]
def S_closed(v):  # my own derivation; validated against S_direct below
    v=np.asarray(v,float); return np.sqrt(2*np.pi)*((1+2*v)**-0.5-2*(2+v)**-0.5+3**-0.5)
for v in [0,1e-8,1e-3,0.5,1,2,10,1e4]:
    print("closed-form check v=",v, S_direct(v)-float(S_closed(v)),flush=True)
XS,WS=np.polynomial.legendre.leggauss(60); PH=np.linspace(0,2*np.pi,240,endpoint=False)
def sig_q(C):
    d=C.shape[0]
    if d==1: return float(S_closed(C[0,0]))
    if d==2:
        U=np.stack([np.cos(PH),np.sin(PH)],1); return float(np.mean(S_closed(np.einsum('ij,jk,ik->i',U,C,U))))
    s=np.sqrt(1-XS**2); U=np.stack([np.outer(s,np.cos(PH)),np.outer(s,np.sin(PH)),np.outer(XS,np.ones_like(PH))],-1).reshape(-1,3)
    w=np.repeat(WS,len(PH))/(2*len(PH)); return float(np.sum(w*S_closed(np.einsum('ij,jk,ik->i',U,C,U))))
def sig_slow(C):
    d=C.shape[0]
    if d==1: return S_direct(C[0,0])
    if d==2:
        f=lambda th:S_direct(np.array([np.cos(th),np.sin(th)])@C@np.array([np.cos(th),np.sin(th)]))
        return integrate.quad(f,0,2*np.pi,limit=200,epsabs=1e-12)[0]/(2*np.pi)
    if d==3:  # Gauss-Legendre in cos(theta) x uniform phi
        xs,ws=np.polynomial.legendre.leggauss(40); phis=np.linspace(0,2*np.pi,80,endpoint=False)
        tot=0
        for x,w in zip(xs,ws):
            s=np.sqrt(1-x*x)
            for ph in phis:
                u=np.array([s*np.cos(ph),s*np.sin(ph),x]); tot+=w*S_direct(u@C@u)
        return tot/(2*80)
def Lfun(W,Sig,Delta,a,b):
    return a*np.trace(W@Delta@W.T)+b*sig_q(W@Sig@W.T)
def randinst(n):
    A=rng.normal(size=(n,n)); Sig=A@A.T+0.1*np.eye(n)
    B=rng.normal(size=(n,n)); Delta=B@B.T*rng.uniform(0,2)
    if rng.random()<0.3: Delta=B[:, :1]@B[:, :1].T  # degenerate, mu=0 directions
    mus,P=linalg.eigh(Delta,Sig)  # Delta p = mu Sig p, p^T Sig p=1
    return Sig,Delta,np.clip(mus,0,None),P
tests=0; worst=np.inf; fails=[]
for trial in range(400):
    n=int(rng.integers(1,4)); d=int(rng.integers(1,4))
    Sig,Delta,mus,P=randinst(n)
    a=rng.uniform(0.05,3); b=rng.uniform(0.05,3)
    W=rng.normal(size=(d,n))*rng.choice([1e-3,0.3,1,3])
    i=int(rng.integers(n)); p=P[:,i]; mu=mus[i]
    if trial%5==0: a=b*kappa/d/mu if mu>1e-9 else a  # exact threshold
    c=W@Sig@p; L0=Lfun(W,Sig,Delta,a,b)
    for t in [1e-3,0.1,0.5,1.0]:
        Wt=W-t*np.outer(c,p)
        lhs=L0-Lfun(Wt,Sig,Delta,a,b); rhs=(2*t-t*t)*(a*mu-b*kappa/d)*(c@c)
        tests+=1; gap=lhs-rhs; worst=min(worst,gap/(abs(rhs)+1e-12*(1+abs(L0))))
        if gap<=-1e-9*(1+abs(L0)): fails.append((trial,t,lhs,rhs))
print("(i) tests",tests,"fails",len(fails),"min relative slack",worst, fails[:3])
# adversarial: near-collapse W so u^T C u -> 0, where SIGReg slope is exactly -kappa; check tightness d=1
for eps in [1e-2,1e-4,1e-6]:
    v=eps; d1=S_direct(0.0)-S_direct(v); print("tightness d=1: (S(0)-S(v))/v =",d1/v," kappa=",kappa)
# (ii)/(iii): local minimisation from random starts; check W Sig p_i ~ 0 for supra-threshold
def sig_mc_grad_free(n,d,Sig,Delta,a,b,W0):
    f=lambda w:Lfun(w.reshape(d,n),Sig,Delta,a,b)
    r=optimize.minimize(f,W0.ravel(),method='Nelder-Mead',options={'xatol':1e-10,'fatol':1e-13,'maxiter':20000,'maxfev':20000})
    return r.x.reshape(d,n),r
print('spot check sig_q vs sig_slow d=2:',sig_q(np.diag([0.3,2.0]))-sig_slow(np.diag([0.3,2.0])),flush=True)
for trial in range(10):
    n=2; d=int(rng.integers(1,3))
    Sig,Delta,mus,P=randinst(n)
    b=1.0; a=(b*kappa/d)/np.sqrt(max(mus[0],1e-3)*max(mus[1],1e-3))  # one direction near each side
    W,r=sig_mc_grad_free(n,d,Sig,Delta,a,b,rng.normal(size=(d,n)))
    sup=[i for i in range(n) if a*mus[i]>=b*kappa/d]
    print("min trial",trial,"d",d,"a*mu",np.round(a*mus,4),"thr",round(kappa/d,4),"|W Sig p_i|",[round(float(np.linalg.norm(W@Sig@P[:,i])),6) for i in range(n)],"supra",sup)
