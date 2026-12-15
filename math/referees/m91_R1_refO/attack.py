# Independent attack on m91/R1, written from SETTING+STATEMENT only.
import numpy as np, mpmath as mp
from scipy.optimize import minimize, brentq
from scipy.integrate import quad
rng=np.random.default_rng(1)
SP=np.sqrt(np.pi); S2P=np.sqrt(2*np.pi); C=np.sqrt(2*np.pi/3)
x0=6/7*np.log(2); thr=np.sqrt(2)-0.5
def S_closed(p,q):
    return S2P/2*(1+np.exp(-(p-q)**2/2))-SP*(np.exp(-p**2/4)+np.exp(-q**2/4))+C
def S_quad(p,q):
    f=lambda t: (abs((np.exp(1j*t*p)+np.exp(1j*t*q))/2-np.exp(-t*t/2))**2)*np.exp(-t*t/2)
    return quad(f,-np.inf,np.inf,limit=400)[0]
def Lpred_mc(p,q,eps,n=400000):
    s=rng.choice([-1,1],n); fl=rng.random(n)<eps; s2=np.where(fl,-s,s)
    z=np.where(s>0,p,q); z2=np.where(s2>0,p,q); return np.mean((z-z2)**2)
def L(v,lam,eps): p,q=v; return (1-lam)*eps*(p-q)**2+lam*S_closed(p,q)
tests=0; fails=[]
# (0) closed form vs numeric integral / MC
for _ in range(40):
    p,q=rng.normal(0,2,2); tests+=1
    if abs(S_closed(p,q)-S_quad(p,q))>1e-8: fails.append(('S',p,q))
for _ in range(5):
    p,q,eps=rng.normal(),rng.normal(),rng.random(); tests+=1
    if abs(Lpred_mc(p,q,eps)-eps*(p-q)**2)>0.02*(1+(p-q)**2): fails.append(('Lpred',p,q,eps))
# global minimisation over R^2: dense grid + multistart
def glob(lam,eps):
    g=np.linspace(-4,4,401); P,Q=np.meshgrid(g,g)
    V=(1-lam)*eps*(P-Q)**2+lam*S_closed(P,Q)
    best=[]
    i=np.argsort(V.ravel())[:30]
    starts=list(zip(P.ravel()[i],Q.ravel()[i]))+[tuple(rng.normal(0,3,2)) for _ in range(30)]
    for s0 in starts:
        r=minimize(L,s0,args=(lam,eps),method='BFGS',options={'gtol':1e-12})
        best.append((r.fun,*r.x))
    best.sort(); return best
def predicted(lam,eps):
    tau=4*(1-lam)*eps/(lam*SP)
    if tau>=thr: return tau,0.0
    h=lambda x: tau*np.exp(2*x)+0.5*np.exp(7*x/4)-np.sqrt(2)
    xs=brentq(h,0,x0+1e-12) if h(0)<0 else 0.0
    return tau,xs
params=[(1,0),(0.5,0),(1,0.3),(0.9,0.05),(0.5,0.1),(0.3,0.01)]
# boundary near threshold
for eps in [0.01,0.1,0.5,1.0]:
    lamc=4*eps/(4*eps+SP*thr)
    params+= [(lamc,eps),(min(1,lamc*1.001),eps),(lamc*0.999,eps)]
params+=[(rng.uniform(0.01,1),rng.uniform(0,1)) for _ in range(30)]
for lam,eps in params:
    tests+=1
    tau,xs=predicted(lam,eps); b=glob(lam,eps); f,p,q=b[0]
    a=np.sqrt(xs); Lp=L((a,-a),lam,eps)
    if f< Lp-1e-10: fails.append(('lower_than_predicted',lam,eps,f,p,q,Lp))
    if xs>0:
        if not (min(abs(p-a)+abs(q+a),abs(p+a)+abs(q-a))<1e-4) and f<Lp+1e-10: fails.append(('other_minimiser',lam,eps,p,q,a))
    if xs>x0+1e-12: fails.append(('x*>x0',lam,eps,xs))
    if tau<thr and not xs>0: fails.append(('nopos',lam,eps))
    # uniqueness of root: h increasing
# uniqueness: h strictly increasing for tau>=0 trivially; check sign changes on grid
for tau in [0,1e-6,0.3,thr-1e-9]:
    tests+=1
    xg=np.linspace(-5,5,200001); h=tau*np.exp(2*xg)+0.5*np.exp(7*xg/4)-np.sqrt(2)
    if np.sum(np.diff(np.sign(h))!=0)!=1: fails.append(('roots',tau))
# (c) high precision
mp.mp.dps=40
xs=mp.mpf(6)/7*mp.log(2); a=mp.sqrt(xs)
Smin=mp.sqrt(2*mp.pi)/2*(1+mp.e**(-2*xs))-2*mp.sqrt(mp.pi)*mp.e**(-xs/4)+mp.sqrt(2*mp.pi/3)
Sform=mp.sqrt(2*mp.pi)*(mp.mpf(1)/2+mp.mpf(2)**(-mp.mpf(19)/7))-mp.sqrt(mp.pi)*mp.mpf(2)**(mp.mpf(11)/14)+mp.sqrt(2*mp.pi/3)
Sint=mp.quad(lambda t: abs(mp.cos(t*a)-mp.e**(-t*t/2))**2*mp.e**(-t*t/2),[-mp.inf,0,mp.inf])
print('Smin',Smin,Sform,Sint); tests+=1
if abs(Smin-Sform)>1e-30 or abs(Smin-Sint)>1e-25: fails.append(('Smin',Smin,Sform,Sint))
b=glob(1,0); print('pure SIGReg numeric min',b[0], 'pred x0',x0)
# threshold equivalence
for eps in [0.1,0.7]:
    lamc=4*eps/(4*eps+SP*thr); print('eps',eps,'tau at lamc',4*(1-lamc)*eps/(lamc*SP),'thr',thr,'ratio',lamc/(1-lamc)/eps, 4/(SP*thr))
# exact threshold: is (0,0) unique (strict) at tau=thr? check Hessian along antisym direction degenerate -> use 4th order
eps=0.5; lamc=4*eps/(4*eps+SP*thr)
for a_ in [1e-3,1e-2,0.1,0.5]:
    print('tau=thr L(a,-a)-L(0,0)=',L((a_,-a_),lamc,eps)-L((0,0),lamc,eps))
print('tests',tests,'fails',fails)
