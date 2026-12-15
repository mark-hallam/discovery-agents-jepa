# Independent attack on m74/R2 from the STATEMENT only.
import mpmath as mp, numpy as np
mp.mp.dps = 40
tests=0; fails=[]
def S_direct(beta):
    # <u,z> = eps*beta + sqrt(1-beta^2) g  (u^T(I-nu nu^T)u = 1-beta^2)
    b=mp.mpf(beta)
    f=lambda t:(mp.cos(t*b)*mp.e**(-(1-b*b)*t*t/2)-mp.e**(-t*t/2))**2*mp.e**(-t*t/2)
    return mp.quad(f,[-mp.inf,-5,0,5,mp.inf])
def F(x):
    x=mp.mpf(x)
    return (1+mp.e**(-2*x/(3-2*x)))/(2*mp.sqrt(3-2*x))-2*mp.e**(-x/(2*(3-x)))/mp.sqrt(3-x)+1/mp.sqrt(3)
c=mp.sqrt(2*mp.pi/3)*35/mp.mpf(3888)
# (i) S(u)=sqrt(2pi)F(beta^2): also Monte Carlo of psi to check the reduction itself
rng=np.random.default_rng(0)
for beta in [0,1e-3,0.1,0.3,0.5,0.7,0.9,0.99,0.999999,1]:
    lhs=S_direct(beta); rhs=mp.sqrt(2*mp.pi)*F(mp.mpf(beta)**2); tests+=1
    if abs(lhs-rhs)>mp.mpf(10)**-25*(1+abs(lhs)): fails.append(('i',beta,lhs,rhs))
# reduction check by simulation: d=5 random nu, u; empirical cf vs closed form
for trial in range(5):
    d=5; a=rng.uniform(0,1); nu=rng.normal(size=d); nu*=a/np.linalg.norm(nu)
    u=rng.normal(size=d); u/=np.linalg.norm(u); beta=u@nu
    N=400000; eps=rng.choice([-1,1],N); g=rng.normal(size=(N,d))
    w,V=np.linalg.eigh(np.eye(d)-np.outer(nu,nu)); R=V@np.diag(np.sqrt(np.clip(w,0,None)))@V.T
    y=(eps[:,None]*nu+g@R)@u
    for t in [0.5,1.3,2.7]:
        emp=np.mean(np.exp(1j*t*y)); th=np.cos(t*beta)*np.exp(-(1-beta**2)*t*t/2); tests+=1
        if abs(emp-th)>0.01: fails.append(('cf',beta,t,emp,th))
# M
Th=lambda t: mp.cosh(t)*mp.e**(t*t/2)-1-t*t-5*t**4/12
M=mp.quad(lambda t:(t**4*Th(t)/6+Th(t)**2)*mp.e**(-3*t*t/2),[-mp.inf,0,mp.inf])
print('M=',M,' c=',c)
# (iii) |sqrt(2pi)F(x)-c x^4|<=M x^5 on dense grid incl. tiny x
worst=0
for x in list(mp.linspace(0,1,2001))+[mp.mpf(10)**-k for k in range(1,12)]:
    if x==0: continue
    r=abs(mp.sqrt(2*mp.pi)*F(x)-c*x**4)/x**5; worst=max(worst,r); tests+=1
    if r>M: fails.append(('iii',x,r))
print('max |sqrt(2pi)F-cx^4|/x^5 =',worst)
# sign of F (W_d(a)>0)
for x in mp.linspace(0,1,501)[1:]:
    tests+=1
    if F(x)<=0: fails.append(('Fpos',x))
# (ii)-(iv): W_d(a) via Beta integral
def W(d,a):
    a=mp.mpf(a)
    if d==1: return mp.sqrt(2*mp.pi)*F(a*a)
    al,be=mp.mpf(1)/2,mp.mpf(d-1)/2
    dens=lambda s: s**(al-1)*(1-s)**(be-1)/mp.beta(al,be)
    # substitute s=v^2 to remove endpoint singularity
    return mp.sqrt(2*mp.pi)*mp.quad(lambda v: F(a*a*v*v)*2*v*dens(v*v),[0,0.5,1])
# MC check of SIGReg_pop definition directly for d=3 (u uniform, S_direct)
d=3;a=0.8; us=rng.normal(size=(300,d)); us/=np.linalg.norm(us,axis=1)[:,None]
mc=np.mean([float(mp.sqrt(2*mp.pi)*F((a*u[0])**2)) for u in us])
print('d=3 a=.8 W=',W(3,a),' MC over u =',mc)
for d in [1,2,3,4,7,16,64,256,1000]:
    for a in [1e-3,0.1,0.5,0.9,0.99,1]:
        w=W(d,a); m4=mp.mpf(105)/(d*(d+2)*(d+4)*(d+6)); m5=mp.mpf(945)/(d*(d+2)*(d+4)*(d+6)*(d+8))
        a_=mp.mpf(a); tests+=3
        if not w>0: fails.append(('ii',d,a,w))
        if abs(w-c*a_**8*m4)>M*a_**10*m5: fails.append(('iii-W',d,a,w))
        L=mp.sqrt(2*mp.pi/3)*(mp.mpf(35)/36)**2*a_**8
        if abs(d**4*w-L)>(1260*c*a_**8+945*M*a_**10)/d: fails.append(('iv',d,a))
    print('d',d,'d^4 W(1)=',mp.nstr(d**4*W(d,1),10))
print('limit const',mp.sqrt(2*mp.pi/3)*(mp.mpf(35)/36)**2)
# monotonicity probe (not claimed)
mono=all(W(4,x)<W(4,x+0.05) for x in np.arange(0,0.95,0.05))
print('W_4 monotone on grid:',mono)
print('tests',tests,'fails',fails)
