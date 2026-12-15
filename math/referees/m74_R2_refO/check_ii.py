# (ii) from the definition: direct S(u) integral averaged over sphere, vs Beta-law formula sqrt(2pi)E F(a^2 u1^2)
import numpy as np
from scipy.integrate import quad
from scipy.special import beta as B
def S(b):
    f=lambda t:(np.cos(t*b)*np.exp(-(1-b*b)*t*t/2)-np.exp(-t*t/2))**2*np.exp(-t*t/2)
    return 2*quad(f,0,np.inf,epsabs=1e-16,epsrel=1e-12)[0]
F=lambda x:(1+np.exp(-2*x/(3-2*x)))/(2*np.sqrt(3-2*x))-2*np.exp(-x/(2*(3-x)))/np.sqrt(3-x)+1/np.sqrt(3)
def Wbeta(d,a):
    return np.sqrt(2*np.pi)*quad(lambda v:F(a*a*v*v)*2*(1-v*v)**((d-3)/2)/B(.5,(d-1)/2),0,1,epsabs=1e-16,epsrel=1e-12)[0]
for a in [0.6,1.0]:
    w2=quad(lambda th:S(a*np.cos(th)),0,np.pi,epsabs=1e-16,epsrel=1e-10)[0]/np.pi
    w3=quad(lambda v:S(a*v),0,1,epsabs=1e-16,epsrel=1e-10)[0]
    print(a,'d=2 direct',w2,'formula',Wbeta(2,a),'| d=3 direct',w3,'formula',Wbeta(3,a))
