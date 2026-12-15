# Independent attack on m63/R1, written from SETTING+STATEMENT only.
import numpy as np, mpmath as mp
from scipy import integrate
rng=np.random.default_rng(12345)
SP=np.sqrt(np.pi); S2P=np.sqrt(2*np.pi)
c0=S2P-SP/2; S0=S2P-2*SP+np.sqrt(2*np.pi/3)
phi=lambda q: np.expm1(-q)+q
fails=[]; ntests=0
def S_quad(vals,probs):
    # direct numerical integral of |psi-e^{-t^2/2}|^2 e^{-t^2/2}
    f=lambda t: abs(np.sum(probs*np.exp(1j*t*vals))-np.exp(-t*t/2))**2*np.exp(-t*t/2)
    return 2*integrate.quad(f,0,np.inf,limit=400,epsabs=1e-13,epsrel=1e-12)[0] if np.allclose(probs,probs) else None
def S_closed(vals,probs):
    # S = sqrt(2pi) E e^{-(y-y')^2/2} - 2 sqrt(pi) E e^{-y^2/4} + sqrt(2pi/3)  (derived by referee)
    dy=vals[:,None]-vals[None,:]
    return S2P*probs@np.exp(-dy**2/2)@probs-2*SP*probs@np.exp(-vals**2/4)+np.sqrt(2*np.pi/3)
# (a) constants
a=mp.mpf; print("c0",mp.sqrt(2*mp.pi)-mp.sqrt(mp.pi)/2,"S0",mp.sqrt(2*mp.pi)-2*mp.sqrt(mp.pi)+mp.sqrt(2*mp.pi/3))
print("S(delta0) quad",S_quad(np.array([0.]),np.array([1.])),"S0",S0); ntests+=1
# closed form vs quad sanity
for _ in range(20):
    k=rng.integers(1,6); v=rng.normal(size=k)*rng.uniform(0.1,3); p=rng.dirichlet(np.ones(k))
    assert abs(S_quad(v,p)-S_closed(v,p))<1e-8
# (b) scalar inequality on many mean-zero laws, incl tiny/huge scale, 2-point skewed
def bcheck(v,p):
    global ntests; ntests+=1
    v=v-p@v; var=p@v**2
    lhs=S_closed(v,p); rhs=S0-c0*var+2*SP*(np.sqrt(2)-1)*(p@phi(v**2/4))
    if lhs<rhs-1e-12: fails.append(("b",v,p,lhs-rhs))
    return lhs-rhs
mins=[]
for sc in [1e-4,1e-2,0.1,0.5,1,2,5,20,100]:
    for _ in range(300):
        k=rng.integers(2,8); v=rng.standard_cauchy(size=k)*sc; p=rng.dirichlet(np.ones(k)*rng.uniform(0.05,3))
        mins.append(bcheck(v,p)/max(sc**4,1e-300) if sc<1 else bcheck(v,p))
    for q in [1e-6,1e-3,0.01,0.1,0.5]:
        bcheck(np.array([sc*(1-q),-sc*q]),np.array([q,1-q]))
# mpmath high precision small-scale check (Taylor region)
mp.mp.dps=50
def Smp(v,p):
    return mp.sqrt(2*mp.pi)*sum(p[i]*p[j]*mp.e**(-(v[i]-v[j])**2/2) for i in range(len(v)) for j in range(len(v)))-2*mp.sqrt(mp.pi)*sum(p[i]*mp.e**(-v[i]**2/4) for i in range(len(v)))+mp.sqrt(2*mp.pi/3)
for e in [mp.mpf('1e-3'),mp.mpf('1e-8')]:
    v=[e,-e]; p=[mp.mpf(1)/2]*2; var=e**2
    lhs=Smp(v,p); rhs=mp.sqrt(2*mp.pi)-2*mp.sqrt(mp.pi)+mp.sqrt(2*mp.pi/3)-(mp.sqrt(2*mp.pi)-mp.sqrt(mp.pi)/2)*var+2*mp.sqrt(mp.pi)*(mp.sqrt(2)-1)*(mp.e**(-e**2/4)-1+e**2/4)
    print("mp small eps",e,"lhs-rhs",mp.nstr(lhs-rhs,8)); ntests+=1
    if lhs<rhs: fails.append(("b-mp",e))
# Reg over sphere
def sphere(d,M):
    if d==1: return np.array([[1.],[-1.]])
    if d==2:
        th=(np.arange(M)+0.5)*2*np.pi/M; return np.c_[np.cos(th),np.sin(th)]
    # union of random orthonormal bases (+/-): sample second moment is exactly I/d,
    # so the quadrature is exact for the quadratic terms (MC alone gave spurious fails)
    Us=[]
    for _ in range(M//(2*d)):
        Q,_=np.linalg.qr(rng.normal(size=(d,d))); Us+= [Q, -Q]
    return np.vstack(Us)
def Sbatch(Y,p):  # Y: (M,k) projections
    dy=Y[:,:,None]-Y[:,None,:]
    return S2P*np.einsum('i,mij,j->m',p,np.exp(-dy**2/2),p)-2*SP*np.exp(-Y**2/4)@p+np.sqrt(2*np.pi/3)
def make_data(n,k,exch=False):
    X=rng.normal(size=(k,n))*rng.uniform(0.3,2,size=n); Xp=X@rng.normal(size=(n,n))*0.5+rng.normal(size=(k,n))*rng.uniform(0,1)
    p=rng.dirichlet(np.ones(k))
    if exch:  # symmetrize: include swapped pairs
        X,Xp=np.r_[X,Xp],np.r_[Xp,X]; p=np.r_[p,p]/2
        X=np.r_[X,-X]; Xp=np.r_[Xp,-Xp]; p=np.r_[p,p]/2
    else:
        X=np.r_[X,-X]; Xp=np.r_[Xp,-Xp]; p=np.r_[p,p]/2  # mean zero
    return X,Xp,p
def moments(X,Xp,p):
    Sx=(X*p[:,None]).T@X; Sxp=(Xp*p[:,None]).T@Xp; K=(Xp*p[:,None]).T@X
    return Sx,Sxp,K
def Reg(W,X,Xp,p,U):
    return 0.5*(Sbatch(((X@W.T)@U.T).T,p).mean()+Sbatch(((Xp@W.T)@U.T).T,p).mean())
def gen_min(A,B):
    L=np.linalg.cholesky(B); Li=np.linalg.inv(L); ev,evec=np.linalg.eigh(Li@A@Li.T)
    return ev[0], Li.T@evec[:,0]
# (b) matrix version + (c) at and below threshold, (d) above threshold
for trial in range(60):
    n=int(rng.integers(1,4)); d=int(rng.choice([1,2,3,5])); k=int(rng.integers(3,7))
    X,Xp,p=make_data(n,k); Sx,Sxp,K=moments(X,Xp,p); Sb=(Sx+Sxp)/2; D=Sx+Sxp-K-K.T
    mu,vstar=gen_min(D,Sb); lam_star=d*mu/(d*mu+c0)
    U=sphere(d,400 if d==2 else 3000)
    for lam in [lam_star*0.5,lam_star,lam_star*(1-1e-9)]:
        for _ in range(15):
            W=rng.normal(size=(d,n))*10**rng.uniform(-3,1)
            if rng.random()<0.3: W=np.outer(rng.normal(size=d),vstar)*10**rng.uniform(-3,0)
            R=Reg(W,X,Xp,p,U); ntests+=1
            if R<S0-c0/d*np.trace(W@Sb@W.T)-1e-10: fails.append(("b-mat",trial,R))
            L=(1-lam)*np.trace(W@D@W.T)+lam*R
            if L<=lam*S0: fails.append(("c",trial,lam,L-lam*S0))
    # (d): lam above threshold -> descent along e v*
    lam=min(lam_star+0.5*(1-lam_star),0.999); e=np.zeros(d); e[0]=1
    for eps in [1e-2,1e-3]:
        W=eps*np.outer(e,vstar); ntests+=1
        Lx=(1-lam)*np.trace(W@D@W.T)+lam*Reg(W,X,Xp,p,U)
        pred=lam*S0+eps**2*((1-lam)*vstar@D@vstar-lam*c0/d*vstar@Sb@vstar)
        if not Lx<lam*S0: fails.append(("d",trial,eps,Lx-lam*S0))
        if abs((Lx-pred)/eps**2)>0.02*abs((pred-lam*S0)/eps**2)+1e-3: fails.append(("d-expansion",trial,eps,Lx,pred))
# (e) linear predictor: random W, best P (least squares), lam at threshold
for trial in range(40):
    n=int(rng.integers(1,4)); d=int(rng.choice([1,2,3])); k=int(rng.integers(3,7))
    X,Xp,p=make_data(n,k); Sx,Sxp,K=moments(X,Xp,p); Sb=(Sx+Sxp)/2
    N=Sxp-K@np.linalg.inv(Sx)@K.T; mu,_=gen_min(N,Sb); lam=d*mu/(d*mu+c0)
    U=sphere(d,400 if d==2 else 3000)
    for _ in range(15):
        W=rng.normal(size=(d,n))*10**rng.uniform(-3,1)
        Z=X@W.T; Zp=Xp@W.T; A=(Z*p[:,None]).T@Z; B=(Zp*p[:,None]).T@Z
        P=B@np.linalg.pinv(A)
        pred=np.sum(p*np.sum((Z@P.T-Zp)**2,1)); ntests+=1
        L=(1-lam)*pred+lam*Reg(W,X,Xp,p,U)
        if L<=lam*S0: fails.append(("e",trial,L-lam*S0))
# (f) exchangeable: explicit descent including negative rho
for trial in range(30):
    n=int(rng.integers(1,4)); d=int(rng.choice([1,2,3])); k=int(rng.integers(3,6))
    X,Xp,p=make_data(n,k,exch=True); Sx,Sxp,K=moments(X,Xp,p)
    assert np.allclose(Sx,Sxp) and np.allclose(K,K.T)
    ev,Q=np.linalg.eigh(Sx); Sih=Q@np.diag(ev**-0.5)@Q.T; r,Wv=np.linalg.eigh(Sih@K@Sih)
    i=np.argmax(abs(r)); rho=r[i]; v=Sih@Wv[:,i]
    thr=d*(1-rho**2)/(d*(1-rho**2)+c0); lam=min(thr+0.5*(1-thr),0.999)
    U=sphere(d,400 if d==2 else 3000); e=np.zeros(d); e[0]=1
    for eps in [1e-2,1e-3]:
        W=eps*np.outer(e,v); P=rho*np.outer(e,e); Z=X@W.T; Zp=Xp@W.T
        L=(1-lam)*np.sum(p*np.sum((Z@P.T-Zp)**2,1))+lam*Reg(W,X,Xp,p,U); ntests+=1
        pred=lam*S0+eps**2*((1-lam)*(1-rho**2)-lam*c0/d)
        if not L<lam*S0: fails.append(("f",trial,L-lam*S0))
        if abs((L-pred)/eps**2)>0.02*abs((pred-lam*S0)/eps**2)+1e-3: fails.append(("f-exp",trial,eps,(L-pred)/eps**2))
print("tests",ntests,"fails",len(fails)); print(fails[:10])
