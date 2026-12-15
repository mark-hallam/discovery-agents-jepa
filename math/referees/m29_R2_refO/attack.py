# Independent attack on m29/R2, written from SETTING+STATEMENT only.
import numpy as np, mpmath as mp
from scipy.optimize import minimize
from scipy.integrate import quad
rng=np.random.default_rng(0)
SP=np.sqrt(np.pi); S2P=np.sqrt(2*np.pi)
def cN(N): return SP*((N-1)*np.sqrt(2)-N/2)
def EP_numeric(y):
    # direct numerical integral of N*int |phi_N - e^{-t^2/2}|^2 e^{-t^2/2}
    y=np.asarray(y,float); N=len(y)
    f=lambda t: abs(np.mean(np.exp(1j*t*y))-np.exp(-t*t/2))**2*np.exp(-t*t/2)
    return N*quad(f,-np.inf,np.inf,limit=400,epsabs=1e-13)[0]
def T_closed(vals,probs,N):
    vals=np.asarray(vals,float); p=np.asarray(probs,float)
    V=vals[:,None]-vals[None,:]; PP=p[:,None]*p[None,:]
    EV=(PP*np.exp(-V**2/2)).sum(); EY=(p*np.exp(-vals**2/4)).sum()
    return S2P*(1+(N-1)*EV)-2*N*SP*EY+N*np.sqrt(2*np.pi/3)
def T_exact_enum(vals,probs,N):
    # brute force expectation over all batches by enumeration (small support)
    import itertools
    tot=0
    for idx in itertools.product(range(len(vals)),repeat=N):
        pr=np.prod([probs[i] for i in idx]); tot+=pr*EP_numeric([vals[i] for i in idx])
    return tot
tests=0; worst={}
# (a) closed form vs brute-force numeric integral
maxerr=0
for trial in range(12):
    k=rng.integers(1,4); N=int(rng.integers(1,4))
    vals=rng.normal(0,rng.choice([0.1,1,3]),k); p=rng.dirichlet(np.ones(k))
    a=T_closed(vals,p,N); b=T_exact_enum(vals,p,N); maxerr=max(maxerr,abs(a-b)); tests+=1
print("(a) closed form vs brute integral max err",maxerr)
for N in range(1,6):
    print(" T_N(0)",N,T_closed([0],[1],N),N*S2P*(1-np.sqrt(2)+1/np.sqrt(3)))
# (a) second form N*S + sqrt(2pi)(1-E e^{-V^2/2}), S by direct numeric integral of population cf
vals=np.array([-1.3,0.2,2.1]);p=np.array([.2,.5,.3])
S=quad(lambda t: abs((p*np.exp(1j*t*vals)).sum()-np.exp(-t*t/2))**2*np.exp(-t*t/2),-np.inf,np.inf)[0]
EV=(p[:,None]*p[None,:]*np.exp(-(vals[:,None]-vals[None,:])**2/2)).sum()
for N in [1,2,5]:
    print(" form2 diff",N,T_closed(vals,p,N)-(N*S+S2P*(1-EV))); tests+=1
# (b) N=1: T1(Y)-T1(0) >=0, min over random distributions
mn=np.inf
for _ in range(20000):
    k=rng.integers(1,6); vals=rng.normal(0,10**rng.uniform(-3,2),k); p=rng.dirichlet(np.ones(k))
    mn=min(mn,T_closed(vals,p,1)-T_closed([0],[1],1)); tests+=1
print("(b) min T1(Y)-T1(0) over random",mn)
# (c) inequality T_N(Y) - T_N(0) + c_N Var(Y) >= 0 : random + adversarial optimisation
def gap(vals,p,N):
    m=(p*vals).sum(); var=(p*(vals-m)**2).sum()
    return T_closed(vals,p,N)-T_closed([0],[1],N)+cN(N)*var, var
for N in [2,3,4,10,100,1000]:
    best=(np.inf,None)
    for _ in range(4000):
        k=rng.integers(1,7); vals=rng.normal(rng.normal(0,2),10**rng.uniform(-3,2),k); p=rng.dirichlet(np.ones(k)*rng.uniform(.1,3))
        g,v=gap(vals,p,N); tests+=1
        r=g/max(v,1e-300) if v>0 else g
        if r<best[0]: best=(r,(vals,p,g,v))
    # local optimisation of normalised gap g/var over k-point distributions
    for _ in range(60):
        k=int(rng.integers(2,6))
        def obj(x):
            vals=x[:k]; w=np.exp(x[k:]); p=w/w.sum()
            g,v=gap(vals,p,N); return g/(v+1e-12)
        x0=np.r_[rng.normal(0,rng.choice([.3,1,3,10]),k),rng.normal(0,1,k)]
        res=minimize(obj,x0,method='Nelder-Mead',options={'maxiter':4000,'xatol':1e-10,'fatol':1e-14})
        tests+=1
        if res.fun<best[0]: best=(res.fun,res.x)
    print(f"(c) N={N} c_N={cN(N):.6f} min gap/Var = {best[0]:.3e}")
# also gap itself (not normalised) minimum: should be >=0
# (c) sharpness: (T_N(eps Y)-T_N(0))/eps^2 -> -c_N Var for mean-zero Y, high precision
mp.mp.dps=50
def Tmp(vals,p,N):
    EV=mp.fsum(pi*pj*mp.e**(-(vi-vj)**2/2) for vi,pi in zip(vals,p) for vj,pj in zip(vals,p))
    EY=mp.fsum(pi*mp.e**(-vi**2/4) for vi,pi in zip(vals,p))
    return mp.sqrt(2*mp.pi)*(1+(N-1)*EV)-2*N*mp.sqrt(mp.pi)*EY+N*mp.sqrt(2*mp.pi/3)
vals=[mp.mpf(-2),mp.mpf(1)];p=[mp.mpf(1)/3,mp.mpf(2)/3]  # mean 0 var 2
for N in [1,2,7]:
    eps=mp.mpf('1e-12'); lim=(Tmp([eps*v for v in vals],p,N)-Tmp([0],[1],N))/eps**2
    c=mp.sqrt(mp.pi)*((N-1)*mp.sqrt(2)-mp.mpf(N)/2)
    print(" sharp N",N,mp.nstr(lim,15),mp.nstr(-c*2,15)); tests+=1
# equality case: c_N>0 for N>=2 and c_N = N c_P - sqrt(2pi)
for N in range(1,6): print(" c_N",N,cN(N),N*S2P*(1-2**-1.5)-S2P)
# (d) affine LeJEPA: L_N(W,b)-L_N(0,0) >= tr(W M W^T), and threshold, Monte-Carlo over u with discrete x
def L(W,b,X,Xp,px,lam,N,us):
    # x discrete with support rows X (paired with Xp), probs px
    Z=X@W.T+b; Zp=Xp@W.T+b
    pred=(px*((Z-Zp)**2).sum(1)).sum()
    reg=np.mean([T_closed(Z@u,px,N) for u in us])
    return (1-lam)*pred+lam*reg
viol=0
for trial in range(300):
    n=int(rng.integers(1,4)); d=int(rng.integers(1,4)); N=int(rng.integers(2,6)); lam=rng.uniform()
    k=6; X=rng.normal(0,1,(k,n)); Xp=X+rng.normal(0,rng.uniform(0.01,1),(k,n)); px=rng.dirichlet(np.ones(k))
    m=px@X; Sig=((X-m).T*px)@(X-m); D=((X-Xp).T*px)@(X-Xp)
    M=(1-lam)*D-lam*cN(N)/d*Sig
    W=rng.normal(0,10**rng.uniform(-2,1),(d,n)); b=rng.normal(0,1,d)
    if d==1: us=[np.array([1.]),np.array([-1.])]
    else:
        us=rng.normal(size=(400,d)); us/=np.linalg.norm(us,axis=1)[:,None]
    # exact E_u Var term uses tr(W Sig W^T)/d; with MC u the bound should hold with sample-average of u u^T; use that
    Uavg=np.mean([np.outer(u,u) for u in us],0)
    lhs=L(W,b,X,Xp,px,lam,N,us)-L(np.zeros((d,n)),np.zeros(d),X,Xp,px,lam,N,us)
    rhs=(1-lam)*np.trace(W@D@W.T)-lam*cN(N)*np.trace(Uavg@W@Sig@W.T)
    tests+=1
    if lhs<rhs-1e-10: viol+=1
print("(d) bound violations",viol)
# (d) threshold: at lam slightly above lam*, local descent exists; slightly below, none along random small W
nviol=0
for trial in range(50):
    n=2; d=int(rng.integers(1,3)); N=int(rng.integers(2,5))
    k=8; X=rng.normal(0,1,(k,n)); Xp=X+rng.normal(0,0.3,(k,n)); px=np.ones(k)/k
    m=px@X; Sig=((X-m).T*px)@(X-m); D=((X-Xp).T*px)@(X-Xp)
    Si=np.linalg.inv(np.linalg.cholesky(Sig)); mu1=np.linalg.eigvalsh(Si@D@Si.T).min()
    lstar=d*mu1/(cN(N)+d*mu1)
    us=[np.array([1.]),np.array([-1.])] if d==1 else [np.array([np.cos(a),np.sin(a)]) for a in np.linspace(0,2*np.pi,721)[:-1]]
    for lam,sign in [(lstar*1.02,-1),(lstar*0.98,1)]:
        M=(1-lam)*D-lam*cN(N)/d*Sig; w,Vv=np.linalg.eigh(M); v=Vv[:,0]
        eps=1e-3; W=eps*np.outer(np.ones(d)/np.sqrt(d),v); b=-W@m
        dl=L(W,b,X,Xp,px,lam,N,us)-L(np.zeros((d,n)),np.zeros(d),X,Xp,px,lam,N,us)
        tests+=1
        if np.sign(dl)!=sign: nviol+=1
print("(d) threshold sign mismatches",nviol)
print("tests_run",tests)
