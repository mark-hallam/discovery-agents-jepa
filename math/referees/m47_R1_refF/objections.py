"""Referee refF: computable tests for each objection. Run: python3 -I objections.py"""
import mpmath as mp
mp.mp.dps = 30
a = mp.sqrt(2*mp.pi)/2; sp = mp.sqrt(mp.pi); C0 = mp.sqrt(2*mp.pi/3)
J = lambda c,nu,k,al,be: c*(al-be)**2 + nu*(a*(2-k) + a*k*mp.e**(-(al-be)**2/2) - sp*(mp.e**(-al**2/4)+mp.e**(-be**2/4)) + C0)
Jsym = lambda c,nu,k,v: 4*c*v + nu*(a*(2-k) + a*k*mp.e**(-2*v) - 2*sp*mp.e**(-v/4) + C0)

# O1: Coq global_min_all_encoders places no sign condition on v0. In the collapse regime its hypothesis is
#     satisfiable only by v0 < 0, where Jsym(v0) is a lower bound NOT attained by any encoder.
c, nu, k = mp.mpf(1), mp.mpf(1), mp.mpf(1)
x0 = mp.findroot(lambda x: 2*mp.sqrt(2)*k*x**8 - x - 8*c/(sp*nu), 1.1)
v0 = -4*mp.log(x0)
print("O1: c=nu=k=1: stationary v0 =", mp.nstr(v0, 12), " residual", mp.nstr(nu*(8*a*k*mp.e**(-2*v0)-2*sp*mp.e**(-v0/4))-16*c, 5))
print("    Jsym(v0) =", mp.nstr(Jsym(c,nu,k,v0), 12), " < J(0,0) = true min =", mp.nstr(J(c,nu,k,0,0), 12),
      "-> bound strict, not attained:", Jsym(c,nu,k,v0) < J(c,nu,k,0,0) and v0 < 0)

# O2: far-case margin in Step 8 is thin (3/4 - 1/sqrt2 = 0.0429 at kappa=1). Is sup of G on dl^2>=2 really <= 5/4,
#     and is J - J(0,0) > 0 on the far region for c=0, kappa=1 (worst case)?
import numpy as np
dl = (np.sqrt(2.0) + np.linspace(0, 10, 2001))[None, :]; m = np.linspace(-14, 14, 5601)[:, None]
al, be = m + dl, m - dl
Gg = np.exp(-al**2/4) + np.exp(-be**2/4)
supG = Gg.max()
af, spf = float(a), float(sp)
best = (af*(np.exp(-(al-be)**2/2) - 1) + spf*(2 - Gg)).min()   # J - J(0,0) with c=0, nu=1, kappa=1
print("O2: sup G on far region (grid) =", mp.nstr(supG, 10), " 2exp(-1/2) =", mp.nstr(2*mp.e**(-0.5), 10),
      " min[J-J(0,0)] far region, c=0,k=1:", mp.nstr(best, 8), " proof's bound sqrt(pi)(3/4-1/sqrt2) =", mp.nstr(sp*(mp.mpf(3)/4-1/mp.sqrt(2)), 8))

# O3: kappa range. Coq allows 0<=k<=1; statement needs kappa>=1/2 for T>0. At k<1/(2sqrt2) (not a real batch size)
#     collapse_all_encoders hypothesis holds for every c>=0: consistent, no contradiction with statement.
k = mp.mpf(3)/10
print("O3: k=0.3, c=0: T/nu =", mp.nstr(sp*(2*mp.sqrt(2)*k-1), 6), "<= 0, so collapse; check J(0,0) <= J(0.5,-0.5):", J(0,1,k,0,0) <= J(0,1,k,mp.mpf(1)/2,-mp.mpf(1)/2))
