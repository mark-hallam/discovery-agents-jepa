#!/usr/bin/env python3
# Follow-up: resolve the double-precision "COUNTEREXAMPLE?" flags of attack.py in high precision.
import mpmath as mp
mp.mp.dps = 40
SQ2PI = mp.sqrt(2*mp.pi)
SG  = lambda s: SQ2PI*((1+2*s)**mp.mpf(-0.5) - 2*(2+s)**mp.mpf(-0.5) + mp.mpf(3)**mp.mpf(-0.5))
SGp = lambda s: SQ2PI*((2+s)**mp.mpf(-1.5) - (1+2*s)**mp.mpf(-1.5))
c0 = SQ2PI*(1-mp.mpf(2)**mp.mpf(-1.5)); S0 = SG(0)
Phi = lambda p, q: mp.quad(lambda t: SG(p*mp.cos(t)**2 + q*mp.sin(t)**2), mp.linspace(0, mp.pi/2, 5))*2/mp.pi
g1 = lambda c: Phi(c, 0)
cstar = mp.findroot(lambda c: mp.diff(g1, c), 1.79); Gstar = g1(cstar)
print("c1* =", mp.nstr(cstar, 20), "G* =", mp.nstr(Gstar, 20))
bad = 0
# 1. W = diag(sqrt(c1), delta): J = a delta^2 + Phi(c1, delta^2). Flagged at c1 = 1.33856...^2, delta ~ 1e-8.
for a in ['0.77', '0.8', '0.81']:
    a = mp.mpf(a)
    for c1 in [mp.mpf('1.3385630660076455')**2, cstar, cstar*(1+mp.mpf('1e-6'))]:
        for de in ['1e-4', '1e-8', '1.3e-8', '1e-12']:
            q = mp.mpf(de)**2
            J = a*q + Phi(c1, q)
            gap_vs_W1 = J - Phi(c1, 0)          # proof's W' = sqrt(c1) e1 e1^T
            gap_vs_opt = J - Gstar
            ok = gap_vs_W1 > 0 and gap_vs_opt > 0
            bad += (not ok)
            print(f"a={a} c1={mp.nstr(c1,12)} delta={de}: J-Phi(c1,0)={mp.nstr(gap_vs_W1,6)} (/q={mp.nstr(gap_vs_W1/q,6)}), J-G*={mp.nstr(gap_vs_opt,6)}  {'OK' if ok else 'FAIL'}")
# 2. C(i) for j=2 needs eps small: largest eps that works at a=0.81 (closest to threshold)
a = mp.mpf('0.81')
for eps in ['0.1', '0.05', '0.03', '0.02', '0.01', '0.001']:
    e2 = mp.mpf(eps)**2
    print(f"C(i) a=0.81 eps={eps}: L/lam - S0 = {mp.nstr(a*e2 + Phi(e2, 0) - S0, 6)}")
# 3. tight constants in Steps 8, 9
q = mp.mpf(6)/25
kap = SQ2PI*(3*(1+2*q)**mp.mpf(-2.5) - mp.mpf(1.5)*2**mp.mpf(-2.5))
print("Step 8 margin S0/2 - (c0-0.77)q =", mp.nstr(S0/2 - (c0-mp.mpf('0.77'))*q, 8))
print("Step 9 margin 0.77 - c0/2 + kap q/8 =", mp.nstr(mp.mpf('0.77') - c0/2 + kap*q/8, 8), " kappa =", mp.nstr(kap, 8))
print("Phi(1,0) =", mp.nstr(Phi(1, 0), 10), "<= S0/2 =", mp.nstr(S0/2, 10))
# 4. 5b bound -S_G'(x) <= c0 - kappa*min(x,q) on a dense grid incl. [0,q] endpoints
mx = max(-SGp(x) - (c0 - kap*min(x, q)) for x in [mp.mpf(i)/4000 for i in range(0, 8001)] + [mp.mpf(10)**k for k in range(1, 9)])
print("max over grid of [-S_G'(x) - (c0 - kappa min(x,q))] =", mp.nstr(mx, 6), "(must be <= 0)")
bad += (mx > 0)
print("followup failures:", bad)
