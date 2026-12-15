"""Referee refF: re-test every flag raised by attack.py stage BCD at higher precision / finer resolution.
Flags were: (a) grid root count 0 near threshold; (b) at threshold J(d,-d) not > J(0,0) for d<=1e-8;
(c) eps=1e-15 below threshold, claimed min not better than collapse; (d) (D) mismatch p=0.001 at lam ~ lam_c.
Run: python3 -I triage.py"""
import mpmath as mp
mp.mp.dps = 80
a = mp.sqrt(2*mp.pi)/2; sp = mp.sqrt(mp.pi)
J = lambda c,nu,k,al,be: c*(al-be)**2 + nu*(a*k*mp.e**(-(al-be)**2/2) - sp*(mp.e**(-al**2/4)+mp.e**(-be**2/4)))
ok = True
def roots_in_01(k, rho):
    r = lambda x: 2*mp.sqrt(2)*k*x**8 - x - rho
    # r convex on [0,1] (r''=112 sqrt2 k x^6 >= 0), r(0) = -rho <= 0, so #roots in (0,1) is 1 iff r(1) > 0 (rho>0);
    # also count sign changes on a grid geometrically refined toward x = 1
    xs = sorted(set([mp.mpf(i)/2000 for i in range(1, 2000)] + [1 - mp.mpf(10)**(-j) for j in range(1, 60)]))
    s = [mp.sign(r(x)) for x in xs] + [mp.sign(r(mp.mpf(1)))]
    return sum(1 for i in range(len(s)-1) if s[i] != s[i+1] and s[i] != 0)
for k in [mp.mpf(1)/2, mp.mpf(2)/3, mp.mpf(3)/4, mp.mpf(4)/5, mp.mpf(9)/10, mp.mpf(99)/100, 1-mp.mpf(10)**-6, mp.mpf(1)]:
    Tn = sp*(2*mp.sqrt(2)*k-1)
    for f in [mp.mpf('0.99'), mp.mpf('0.999'), 1-mp.mpf(10)**-6, 1-mp.mpf(10)**-8, 1-mp.mpf(10)**-15]:
        n = roots_in_01(k, Tn/8*f)
        if n != 1: ok = False; print("(a) still fails", k, f, n)
print("(a) root count near threshold (geometric refinement to 1-1e-59, 80 digits): all equal 1 ->", ok)
okb = True
for k in [mp.mpf(1)/2, mp.mpf(2)/3, mp.mpf(9)/10, mp.mpf(1)]:
    nu, p = mp.mpf(1), mp.mpf(1)/2
    T = sp*nu*(2*mp.sqrt(2)*k-1); mu = T/(8*p); c = mu*p
    J0 = J(c,nu,k,0,0)
    for d in [mp.mpf(10)**-8, mp.mpf(10)**-12]:
        diff = J(c,nu,k,d,-d) - J0
        diff2 = J(c,nu,k,d,d/3) - J0
        if not (diff > 0 and diff2 > 0): okb = False
        print(f"(b) k={mp.nstr(k,4)} d={mp.nstr(d,2)}: J(d,-d)-J(0,0)={mp.nstr(diff,6)}  J(d,d/3)-J(0,0)={mp.nstr(diff2,6)}")
    eps = mp.mpf(10)**-15
    cc = c*(1-eps)
    x = mp.findroot(lambda x: 2*mp.sqrt(2)*k*x**8 - x - 8*cc/(sp*nu), 1-mp.mpf(10)**-20)
    v = -4*mp.log(x); s = mp.sqrt(v)
    dd = J(cc,nu,k,s,-s) - J(cc,nu,k,0,0)
    if not (dd < 0 and 0 < x < 1): okb = False
    print(f"(c) k={mp.nstr(k,4)} eps=1e-15: x*={mp.nstr(x,25)}, v*={mp.nstr(v,6)}, J(claim)-J(0,0)={mp.nstr(dd,6)}")
print("(b),(c) at 80 digits all consistent with the statement ->", okb)
p = mp.mpf(1)/1000
lc = 8*p/(8*p + sp*(2*mp.sqrt(2)-1))
for f in [1-mp.mpf(10)**-12, mp.mpf(1), 1+mp.mpf(10)**-12]:
    lam = lc*f
    lhs, rhs = 8*(1-lam)*p, sp*lam*(2*mp.sqrt(2)-1)
    print(f"(d) lam/lam_c=1{'+' if f>1 else ('-' if f<1 else '')}{'1e-12' if f!=1 else ''}: 8 mu p - T = {mp.nstr(lhs-rhs,6)} -> collapse={lhs>=rhs}, lam<=lam_c={lam<=lc}")
print("(d) at lam = lam_c exactly the two sides agree to", mp.nstr(abs(8*(1-lc)*p - sp*lc*(2*mp.sqrt(2)-1)), 3), "(equality, rounding only)")
# (e) the one random-instance flag from the full run: mu=28.348167705627024, nu=311.8160257850653, p=1, kappa=0.5
mu, nu, k = mp.mpf('28.348167705627024'), mp.mpf('311.8160257850653'), mp.mpf(1)/2
rho = 8*mu/(sp*nu); Tn8 = sp*(2*mp.sqrt(2)*k-1)
print("(e) 8 mu p /(sqrt(pi) nu) =", mp.nstr(rho, 10), " vs threshold (2sqrt2 k - 1) =", mp.nstr(2*mp.sqrt(2)*k-1, 10), " ratio", mp.nstr(8*mu/(sp*nu*(2*mp.sqrt(2)*k-1)), 6),
      " refined root count:", roots_in_01(k, rho))
