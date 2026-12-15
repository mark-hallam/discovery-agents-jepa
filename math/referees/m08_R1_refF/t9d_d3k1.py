#!/usr/bin/env python3
# Follow-up to the (d,k)=(3,1) gaps (attack T3 QP -1.9e-5, T9 -4.4e-4, t9b n=16 -1.8e-5).  For (3,1): r=|<u,e>| is UNIFORM on (0,1),
# Psi*(s)=E1(s^2)/E1(s^2/2) and N(s)=E1(s^2)/2, so everything is 1-D with closed forms.  Adaptive quadrature in both variables.
import mpmath as mp
mp.mp.dps = 20
Psi = lambda s: mp.mpf(1) if s == 0 else mp.e1(s*s)/mp.e1(s*s/2)
m = mp.sqrt(2*mp.pi/3) - mp.quad(lambda s: mp.e1(s*s)**2/mp.e1(s*s/2), [0, mp.mpf('1e-8'), mp.mpf('1e-4'), 0.01, 0.1, 0.5, 1, 2, 4, 8])
g = lambda r: 2*mp.quad(lambda t: (Psi(t*r) - mp.exp(-t*t/2))**2*mp.exp(-t*t/2), [0, 0.5, 1.5, 3, 6, 12])
val = mp.quad(g, [0, mp.mpf('1e-6'), mp.mpf('1e-4'), mp.mpf('1e-2'), 0.1, 0.3, 0.6, 1])
print("m(3,1) =", mp.nstr(m, 15))
print("SIGReg_pop(mu*) by adaptive quadrature over uniform r and t =", mp.nstr(val, 15), " diff =", mp.nstr(val - m, 3))
