# Independent attack on m51/R1, written from SETTING+STATEMENT only.
# Closed forms (Fubini; Gaussian integrals), derived by referee:
#   S_W(u) = sqrt(2pi) E exp(-(y-y')^2/2) - 2 sqrt(pi) E exp(-y^2/4) + sqrt(2pi/3),  y=<u,Wx>, y' iid copy
# Checked against direct quadrature below.
import numpy as np, mpmath as mp
from scipy.optimize import minimize
rng=np.random.default_rng(0)
SP=np.sqrt(np.pi); S2P=np.sqrt(2*np.pi)
kappa=S2P*(1-2**-1.5); s0=S2P*(1-np.sqrt(2)+1/np.sqrt(3))
tests=0; fails=[]
def S_discrete(vals,p):
    D=vals[:,None]-vals[None,:]
    return S2P*p@np.exp(-D**2/2)@p - 2*SP*p@np.exp(-vals**2/4) + np.sqrt(2*np.pi/3)
# 1. verify closed form vs direct quadrature (mpmath) on a random discrete law
v=np.array([-1.3,0.2,0.9]); p=np.array([0.3,0.5,0.2])
def integrand(t):
    psi=sum(pi*mp.e**(1j*t*vi) for vi,pi in zip(v,p))
    return abs(psi-mp.e**(-t**2/2))**2*mp.e**(-t**2/2)
direct=mp.quad(integrand,[-mp.inf,0,mp.inf]); tests+=1
print("closed form check",float(direct),S_discrete(v,p)); assert abs(float(direct)-S_discrete(v,p))<1e-10
print("s0",s0,"kappa",kappa)
# 2. key 1-d inequality: G(y)=S-s0+kappa*E y^2 >0 for centered nonzero y. Minimise G/Ey^2 over discrete laws.
def ratio(params,k):
    vals=params[:k]; w=np.exp(params[k:]); p=w/w.sum()
    vals=vals-p@vals  # centre
    m2=p@vals**2
    if m2<1e-14: return 1e9
    return (S_discrete(vals,p)-s0+kappa*m2)/m2
best=np.inf
for k in [2,3,4,6,10]:
    for trial in range(60):
        scale=10**rng.uniform(-3,2)
        x0=np.r_[rng.normal(size=k)*scale, rng.normal(size=k)]
        r=minimize(ratio,x0,args=(k,),method='Nelder-Mead',options={'maxiter':4000,'xatol':1e-12,'fatol':1e-14})
        tests+=1; best=min(best,r.fun)
        if r.fun< -1e-12: fails.append(('ratio',k,r.fun,r.x))
print("min over discrete laws of (S-s0+kappa*Ey^2)/Ey^2 :",best,"(should be >=0, infimum 0 as scale->0)")
# heavy-tailed / near-degenerate: mass 1-eps at small value, eps at large
for eps in [1e-1,1e-3,1e-6]:
    for big in [0.5,1,3,30,1e3]:
        vals=np.array([-eps*big/(1-eps),big]); p=np.array([1-eps,eps])
        m2=p@vals**2; g=S_discrete(vals,p)-s0+kappa*m2; tests+=1
        if g<=0: fails.append(('tail',eps,big,g))
# 3. full matrix test of (a): L(W)-L(0) >= (a mu - b kappa/d) tr(W Sigma W^T), discrete x,x' joint law, MC over u replaced by exact sphere average via many u (d small) -- use d=1 exactly and d=2 with quadrature on circle
def SIG(W,X,P,d):
    if d==1:
        return np.mean([S_discrete((s*X@W.T)[:,0],P) for s in (1,-1)])
    th=np.linspace(0,2*np.pi,721)[:-1]
    return np.mean([S_discrete(X@W.T@np.array([np.cos(a),np.sin(a)]),P) for a in th])
for trial in range(200):
    n=rng.integers(1,4); d=rng.integers(1,3); m=rng.integers(2,7)
    X=rng.normal(size=(m,n))*rng.uniform(0.1,3); P=rng.dirichlet(np.ones(m))
    X=X-P@X  # centred x
    Xp=X+rng.normal(size=(m,n))*rng.uniform(0,2)  # x' arbitrary (possibly uncentred)
    Sig=(X*P[:,None]).T@X
    if np.linalg.eigvalsh(Sig).min()<1e-6: continue
    Dl=((X-Xp)*P[:,None]).T@(X-Xp)
    Li=np.linalg.inv(np.linalg.cholesky(Sig))
    mu=np.linalg.eigvalsh(Li@Dl@Li.T).min()
    a=rng.uniform(0.1,2); b=rng.uniform(0.1,2)
    if trial%3==0: a=b*kappa/d/mu if mu>1e-9 else a  # exact threshold
    W=rng.normal(size=(d,n))*10**rng.uniform(-2,1)
    L=a*np.trace(W@Dl@W.T)+b*SIG(W,X,P,d); L0=b*s0
    lhs=L-L0; rhs=(a*mu-b*kappa/d)*np.trace(W@Sig@W.T); tests+=1
    if lhs<=rhs-1e-9: fails.append(('matrix',trial,lhs,rhs))
    # (b) second-order limit along W1=e1 q^T
    ev,V=np.linalg.eigh(Li@Dl@Li.T); q=Li.T@V[:,0]
    W1=np.zeros((d,n)); W1[0]=q
    for t in [1e-3]:
        Lt=a*np.trace(t*W1@Dl@(t*W1).T)+b*SIG(t*W1,X,P,d)
        num=(Lt-L0)/t**2; pred=(a*mu-b*kappa/d)*q@Sig@q; tests+=1
        if abs(num-pred)>1e-3*max(1,abs(pred)): fails.append(('limit',trial,num,pred))
# Re-verify every candidate failure in 60-digit arithmetic (double precision cancels at tiny scale)
mp.mp.dps=60
def G_mp(vals,p):
    vals=[mp.mpf(float(v)) for v in vals]; p=[mp.mpf(float(q)) for q in p]; tot=sum(p); p=[q/tot for q in p]
    m=sum(q*v for q,v in zip(p,vals)); vals=[v-m for v in vals]
    v2=sum(q*v**2 for q,v in zip(p,vals))
    EK=sum(p[i]*p[j]*mp.e**(-(vals[i]-vals[j])**2/2) for i in range(len(p)) for j in range(len(p)))
    EG=sum(q*mp.e**(-v**2/4) for q,v in zip(p,vals))
    S=mp.sqrt(2*mp.pi)*EK-2*mp.sqrt(mp.pi)*EG+mp.sqrt(2*mp.pi/3)
    s0m=mp.sqrt(2*mp.pi)*(1-mp.sqrt(2)+1/mp.sqrt(3)); km=mp.sqrt(2*mp.pi)*(1-1/(2*mp.sqrt(2)))
    return (S-s0m+km*v2)/v2, v2
real=[]
for f in fails:
    if f[0]=='ratio':
        k=f[1]; x=f[3]; w=np.exp(x[k:]-x[k:].max())
        r,v2=G_mp(x[:k],w/w.sum())
        if r<=0: real.append((f,r))
    else: real.append(f)
print("candidate failures (double precision):",len(fails),"types",{t:sum(1 for f in fails if f[0]==t) for t in set(f[0] for f in fails)})
print("failures surviving 60-digit re-evaluation:",len(real))
fails=real
print("tests",tests,"failures",len(fails)); 
for f in fails[:10]: print(f)
# 4. threshold behaviour: at a*mu < b kappa/d, check L(tW1)<L(0) for small t; a continuous Gaussian check
# Gaussian y~N(0,s): S = sqrt(2pi)/sqrt(1+2s) - 2sqrt(pi)/sqrt(1+s/2) + sqrt(2pi/3)
s=np.logspace(-6,4,2000); G=S2P/np.sqrt(1+2*s)-2*SP/np.sqrt(1+s/2)+np.sqrt(2*np.pi/3)-s0+kappa*s
print("Gaussian family min of (S-s0+kappa s)/s:",(G/s).min())
