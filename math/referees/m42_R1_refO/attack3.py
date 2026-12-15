# L* values quoted in R1 'why it matters', and a Monte Carlo of the minimiser z*=sqrt(tau) g via T-series (k=4,d=7)
import numpy as np, mpmath as mp
from scipy import integrate
def M(x,k,d): b=(d-k)/2; return mp.gamma(d/2)/mp.gamma(k/2)*mp.e**(-x)*mp.hyperu(b,(3-k)/2,x)
def L(k,d): return float(mp.sqrt(2*mp.pi/3)-2*mp.quad(lambda s: M(s*s,k,d)**2/M(s*s/2,k,d),[0,1,5,25]))
print("L*(2,5)",L(2,5),"L*(8,16)",L(8,16))
# best isotropic Gaussian on V (variance c): S = E_R int (e^{-c R t^2/2}-e^{-t^2/2})^2 e^{-t^2/2} dt closed form via R expectation
def Sg(c,k,d):
    a,b=k/2,(d-k)/2
    f=lambda r: (np.sqrt(2*np.pi)*(1/np.sqrt(1+2*c*r)*... if False else 0))
    g=lambda r: np.sqrt(2*np.pi)*((1+2*c*r)**-.5-2*(2+c*r)**-.5+3**-.5)*r**(a-1)*(1-r)**(b-1)/float(mp.beta(a,b))
    return integrate.quad(g,0,1)[0]
for k,d in [(2,5),(8,16)]:
    cs=np.linspace(0.5,5,2000); v=[Sg(c,k,d) for c in cs]; i=int(np.argmin(v)); print(k,d,"best iso gauss",v[i],"at c",cs[i],"> L*",v[i]>L(k,d))
