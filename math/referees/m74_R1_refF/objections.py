# Referee refF: tests behind the objections in verdict.json
import mpmath as mp
mp.mp.dps = 40
s = mp.sqrt(2*mp.pi); K0 = s*(1-mp.sqrt(2)+1/mp.sqrt(3)); KINF = s/mp.sqrt(3)
G = lambda v: s*(1/mp.sqrt(1+2*v) - 2/mp.sqrt(2+v) + 1/mp.sqrt(3))
# O1: a constant encoder z = a (a != 0) is also "fully collapsed" but has SIGReg_pop > kappa_0 (in any d, a along u averages in, but in d=1 exact):
for a in [0.5, 1, 2, 5]:
    La = s*(1 - mp.sqrt(2)*mp.e**(-mp.mpf(a)**2/4) + 1/mp.sqrt(3))
    print("O1 constant z=%s, d=1: SIGReg_pop=%s  (kappa_0=%s, kappa_inf=%s)" % (a, mp.nstr(La, 8), mp.nstr(K0, 8), mp.nstr(KINF, 8)))
# for |a| >= a1 the constant encoder is worse than kappa_inf, so N(0, c^2) never ranks below it
a1 = mp.findroot(lambda a: s*(1 - mp.sqrt(2)*mp.e**(-a**2/4) + 1/mp.sqrt(3)) - KINF, 1.5)
print("O1 constant encoder with |a| >= %s (d=1) has SIGReg_pop >= kappa_inf > G(c^2) for all c" % mp.nstr(a1, 10))
# O2: Cantor-type / mixture laws overshoot kappa_inf, so 'G < kappa_inf' in (f) is Gaussian-specific (statement says so; no error)
print("O2 Gaussian sup check G(1e12) =", mp.nstr(G(mp.mpf(10)**12), 12), "< kappa_inf =", mp.nstr(KINF, 12))
