#!/usr/bin/env python3
# Follow-up to attack.py T9 "FAIL" at (d,k)=(3,2): is the 2.4e-6 gap a real violation of SIGReg_pop(mu*)=m, or my Beta quadrature
# (Psi*(t sqrt B) has a sqrt(B) singularity at B=0 when k=2)?  Redo with r = sqrt(B) as variable (integrand smooth in r) and refine.
import sys, math
import numpy as np, mpmath as mp
from scipy import special
mp.mp.dps = 15
def N_mp(s, a, b):
    s = mp.mpf(s); return mp.gamma(a+b)/mp.gamma(a)*mp.exp(-s*s)*mp.hyperu(b, mp.mpf(3)/2-a, s*s)
def Psi(s, a, b):
    return mp.mpf(1) if s == 0 else N_mp(s,a,b)/N_mp(s/mp.sqrt(2),a,b)
def m_dk(d,k):
    a,b = mp.mpf(k)/2, mp.mpf(d-k)/2
    return mp.sqrt(2*mp.pi/3) - 2*mp.quad(lambda s: N_mp(s,a,b)**2/N_mp(s/mp.sqrt(2),a,b), [0,1e-6,1e-3,0.05,0.3,1,2,4,8,14])
def direct(d,k,n):
    a,b = k/2,(d-k)/2
    # r in (0,1), density 2 r^{2a-1}(1-r^2)^{b-1}/B(a,b) = 2 r^{2a-1}(1-r)^{b-1}(1+r)^{b-1}/B(a,b); Gauss-Jacobi in r
    x,w = special.roots_jacobi(n, b-1, 2*a-1); r = (1+x)/2
    w = w*(0.5)**(b-1+2*a-1+1)*2*(1+r)**(b-1)/special.beta(a,b)
    tot = 0
    for ri,wi in zip(r,w):
        f = lambda t: (Psi(t*ri,mp.mpf(a),mp.mpf(b)) - mp.exp(-t*t/2))**2*mp.exp(-t*t/2)
        tot += wi*2*mp.quad(f,[0,0.5,1.5,3,6,10])
    return tot, w.sum()
for (d,k) in [tuple(map(int,a.split(","))) for a in sys.argv[1:]] or [(3,2)]:
    m = m_dk(d,k)
    for n in ((16,) if len(sys.argv)>1 else (8,16,32)):
        v,ws = direct(d,k,n)
        print(f"d={d} k={k} n={n} weights_sum={ws:.12f} SIGReg(mu*)={mp.nstr(v,12)} m={mp.nstr(m,12)} diff={mp.nstr(v-m,3)}", flush=True)
