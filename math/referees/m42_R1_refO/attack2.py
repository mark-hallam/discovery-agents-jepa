# Recheck the two k=1,d=3 failures with adaptive quadrature in x=<u,e1> (uniform on [-1,1] for d=3)
import sys; sys.path.insert(0,'.')
import numpy as np
from scipy import integrate, special
def phistar(s,k=1,d=3):
    if s==0: return 1.0
    b=(d-k)/2; be=(3-k)/2
    return np.exp(-s*s/2)*special.hyperu(b,be,s*s)/special.hyperu(b,be,s*s/2)
def M(x,k=1,d=3):
    b=(d-k)/2; return special.gamma(d/2)/special.gamma(k/2)*np.exp(-x)*special.hyperu(b,(3-k)/2,x)
def S(psi):
    inner=lambda x: 2*integrate.quad(lambda t: (psi(t*x)-np.exp(-t*t/2))**2*np.exp(-t*t/2),0,14,limit=400)[0]
    return integrate.quad(inner,0,1,limit=200,points=[1e-4,1e-2,0.1],epsabs=1e-11)[0]
Ls=np.sqrt(2*np.pi/3)-2*integrate.quad(lambda s: M(s*s)**2/M(s*s/2),0,20,limit=400,points=[1e-6,1e-3])[0]
cau=lambda y: np.exp(-abs(y))
rem=2*integrate.quad(lambda s: M(s*s/2)*(cau(s)-phistar(s))**2,1e-14,14,limit=400,points=[1e-6,1e-3,0.1])[0]
Sc=S(cau); Sp=S(lambda y: phistar(abs(y)))
print("cauchy S",Sc,"L*+rem",Ls+rem,"diff",Sc-Ls-rem)
print("phi* S",Sp,"L*",Ls,"diff",Sp-Ls)
