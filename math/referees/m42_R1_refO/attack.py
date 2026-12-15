# Independent attack on m42/R1, written from SETTING+STATEMENT only.
import numpy as np, mpmath as mp
from scipy import integrate, special, stats
rng=np.random.default_rng(1)
log=[]
def rec(name,ok,info): log.append((name,ok,info)); print(("OK  " if ok else "FAIL"),name,info)

def M_beta(x,k,d):   # E[R^-1/2 exp(-x/R)], R~Beta(k/2,(d-k)/2), direct
    a,b=k/2,(d-k)/2
    f=lambda r: r**-0.5*np.exp(-x/r)*stats.beta.pdf(r,a,b)
    return integrate.quad(f,0,1,limit=200,points=[1e-6,1e-3])[0]
def M_U(x,k,d):
    b=(d-k)/2
    return float(mp.gamma(d/2)/mp.gamma(k/2)*mp.e**(-x)*mp.hyperu(b,(3-k)/2,x))
# 1. formula for M
for k,d in [(1,2),(1,3),(2,3),(2,5),(3,4),(4,7),(5,6)]:
    for x in [0.05,0.7,3.0]:
        m1,m2=M_beta(x,k,d),M_U(x,k,d)
        rec(f"M formula k={k} d={d} x={x}",abs(m1-m2)<1e-6*max(1,m2),(m1,m2))

def M_fast(x,k,d):
    b=(d-k)/2
    return special.gamma(d/2)/special.gamma(k/2)*np.exp(-x)*special.hyperu(b,(3-k)/2,x)
for k,d in [(1,2),(2,3),(4,7)]:
    for x in [0.01,1.0,20.0]:
        rec(f"scipy hyperu vs mpmath k={k} d={d} x={x}",abs(M_fast(x,k,d)-M_U(x,k,d))<1e-9*max(1e-300,M_U(x,k,d))+1e-14,(M_fast(x,k,d),M_U(x,k,d)))
def Lstar(k,d):
    g=lambda s: M_U(s*s,k,d)**2/M_U(s*s/2,k,d)
    return np.sqrt(2*np.pi/3)-2*integrate.quad(g,0,20,limit=200)[0]
def phistar(s,k,d):
    if s==0: return 1.0
    b=(d-k)/2; be=(3-k)/2
    return np.exp(-s*s/2)*special.hyperu(b,be,s*s)/special.hyperu(b,be,s*s/2)

# 2. Direct S(mu) for laws on V=span(e1..ek), d<=3, sphere quadrature (independent of R-reduction)
def S_direct(psi,k,d,n=60):
    # psi: function of vector xi in R^k (V coordinates)
    def inner(uV):
        f=lambda t: abs(psi(t*uV)-np.exp(-t*t/2))**2*np.exp(-t*t/2)
        return integrate.quad(f,-12,12,limit=200)[0]
    if d==2:
        th=np.linspace(0,2*np.pi,4*n,endpoint=False)
        return np.mean([inner(np.array([np.cos(t),np.sin(t)])[:k]) for t in th])
    if d==3:  # Gauss-Legendre in cos(theta), uniform phi
        x,w=np.polynomial.legendre.leggauss(n); ph=np.linspace(0,2*np.pi,2*n,endpoint=False)
        tot=0
        for xi,wi in zip(x,w):
            st=np.sqrt(1-xi*xi)
            for p in ph:
                u=np.array([st*np.cos(p),st*np.sin(p),xi])
                tot+=wi*inner(u[:k])
        return tot/2/len(ph)
def remainder(psi,k,d,n=16):
    # E_utilde int M(s^2/2)|psi(s ut)-phi*(s)|^2 ds
    if k==1: dirs=[np.array([1.0]),np.array([-1.0])]
    else:
        th=np.linspace(0,2*np.pi,n,endpoint=False); dirs=[np.array([np.cos(t),np.sin(t)]) for t in th]
    tot=0
    for u in dirs:
        f=lambda s: M_fast(s*s/2,k,d)*abs(psi(s*u)-phistar(s,k,d))**2
        tot+=2*integrate.quad(lambda s: 0.5*(f(s)+f(-s)),1e-14,12,limit=400,points=[1e-6,1e-3,0.1])[0]
    return tot/len(dirs)

laws={
 "dirac0": lambda xi: 1.0+0j,
 "dirac_offset": lambda xi: np.exp(1j*1.3*xi[0]),
 "gauss_std": lambda xi: np.exp(-xi@xi/2),
 "gauss_var2_mean": lambda xi: np.exp(1j*0.5*xi[0]-xi@xi),
 "rademacher": lambda xi: np.cos(xi[0]),
 "cauchy": lambda xi: np.exp(-np.sqrt(xi@xi)),
 "two_point_mix": lambda xi: 0.3*np.exp(2j*xi[0])+0.7*np.exp(-0.4j*xi[-1]),
}
for k,d in [(1,2),(1,3),(2,3)]:
    L=Lstar(k,d); rec(f"L*>0 k={k} d={d}",L>0,L)
    for name,psi in laws.items():
        S=S_direct(psi,k,d,n=12); Rm=remainder(psi,k,d)
        rec(f"decomp k={k} d={d} {name}",abs(S-(L+Rm))<2e-3 and S>=L-1e-6,(S,L+Rm,L))
    # radial phi* itself: remainder 0 -> S should equal L*
    S=S_direct(lambda xi: phistar(np.sqrt(xi@xi),k,d),k,d,n=40)
    rec(f"S(phi*)=L* k={k} d={d}",abs(S-L)<2e-3,(S,L))
    # best isotropic Gaussian scan: must stay > L*
    best=min(S_direct(lambda xi,c=c: np.exp(-c*(xi@xi)/2),k,d,n=8) for c in np.linspace(0.3,3,10))
    rec(f"best iso gauss > L* k={k} d={d}",best>L,(best,L))

# 3. Part (c): construct tau via Monte Carlo? Check phi* is a cf via Gaussian scale mixture:
# phi*(s) = E exp(-tau s^2/2). Check complete monotonicity numerically: h(y)=phi*(sqrt(2y)), (-1)^n h^(n) >=0
for k,d in [(2,3),(2,6),(3,4),(4,5),(5,9),(1,2),(1,3)]:
    b=(d-k)/2; beta=(3-k)/2
    h=lambda y: mp.e**(-y)*mp.hyperu(b,beta,2*y)/mp.hyperu(b,beta,y)
    mp.mp.dps=30
    bad=[]
    for y in [0.01,0.1,0.5,1,2,5,10]:
        for n in range(1,7):
            try:
                v=(-1)**n*mp.diff(h,y,n)
            except ValueError: continue
            if v< -1e-15: bad.append((y,n,float(v)))
    lim=float(h(mp.mpf(2000))*mp.e**2000)  # P(tau=1)=lim e^{y} h(y)
    rec(f"CM check k={k} d={d}",not bad,bad[:3])
    rec(f"P(tau=1)=2^-b k={k} d={d}",abs(lim-2**-b)<5e-3,(lim,2**-b))
    if k>=4:
        Et=float(-mp.diff(h,mp.mpf('1e-8')))  # derivative at 0+ (approx)
        Et=float(-mp.diff(h,mp.mpf(0),1,direction=1)) if False else Et
        rec(f"E tau k={k} d={d}",abs(Et-(d-3)/(k-3))<1e-2*(d-3)/(k-3),(Et,(d-3)/(k-3)))
    else:
        sl=[float((1-h(mp.mpf(y)))/y) for y in [1e-2,1e-4,1e-6]]
        rec(f"E tau infinite k={k} d={d}",sl[2]>sl[1]>sl[0],sl)
mp.mp.dps=15
print("tests:",len(log),"fails:",sum(not o for _,o,_ in log))
