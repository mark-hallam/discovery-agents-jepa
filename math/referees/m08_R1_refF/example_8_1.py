#!/usr/bin/env python3
# Check the numeric example quoted in R1.md "why it matters": d=8,k=1 floor 0.1072, best Gaussian 0.1552.
import math, numpy as np, mpmath as mp
from scipy import special, optimize
mp.mp.dps = 15
d,k = 8,1; a,b = mp.mpf(k)/2, mp.mpf(d-k)/2
N = lambda s: mp.gamma(a+b)/mp.gamma(a)*mp.exp(-s*s)*mp.hyperu(b, mp.mpf(3)/2-a, s*s)
m = mp.sqrt(2*mp.pi/3) - 2*mp.quad(lambda s: N(s)**2/N(s/mp.sqrt(2)), [0,1e-6,1e-3,0.05,0.3,1,2,4,8,14])
x,w = special.roots_jacobi(300, float(b)-1, float(a)-1); B=(1+x)/2; w=w/w.sum()
def S(mean, v):  # Gaussian N(mean, v) on the line V, exact in t, Beta quadrature in B
    # |psi - phi|^2 phi integrated: psi_u(t)=exp(i t r mean - v B t^2/2), r = sqrt(B)
    r = np.sqrt(B)
    t1 = np.sqrt(2*np.pi/(1+2*B*v))
    t2 = 2*np.sqrt(2*np.pi/(2+B*v))*np.exp(-B*mean**2/(2*(2+B*v)))
    return float(w@(t1-t2)) + math.sqrt(2*math.pi/3)
r = optimize.minimize(lambda p: S(p[0], p[1]**2), [0.3,1.5], method='Nelder-Mead', options={'xatol':1e-10,'fatol':1e-14})
print("m(8,1) =", mp.nstr(m,8), " best Gaussian =", round(r.fun,8), "at mean,v =", r.x[0], r.x[1]**2)
