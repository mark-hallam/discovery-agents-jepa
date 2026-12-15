"""Objection tests for m36/R1. Run: python3 -I objections.py"""
import mpmath as mp
mp.mp.dps = 40
def F(s):
    s = mp.mpf(s)
    return mp.sqrt(2*mp.pi)*((1+mp.e**(-2*s**2/(3-2*s**2)))/(2*mp.sqrt(3-2*s**2))
            - 2*mp.e**(-s**2/(2*(3-s**2)))/mp.sqrt(3-s**2) + 1/mp.sqrt(3))
def G(a, d):
    if d == 1: return F(a)
    k = mp.mpf(d-3)/2
    return 2*mp.quad(lambda x: F(a*x)*(1-x*x)**k, [0, 1])/mp.beta(mp.mpf(1)/2, mp.mpf(d-1)/2)
acc = lambda a: mp.ncdf(a/mp.sqrt(1-a*a))

# O1 (see also O1b appended in objections_output.txt, run inline from this file): the equivalence W<W' iff acc<acc' fails across different dimensions (statement restricts to same d).
a1, d1, a2, d2 = mp.mpf("0.5"), 1, mp.mpf("0.6"), 2
print("O1: d=1,a=0.5: acc", mp.nstr(acc(a1), 8), "W", mp.nstr(G(a1, d1), 8))
print("    d=2,a=0.6: acc", mp.nstr(acc(a2), 8), "W", mp.nstr(G(a2, d2), 8))
print("    cross-dimension order reversed? ", (G(a1, d1) < G(a2, d2)) == (acc(a1) < acc(a2)))

# O2: Step 10 numbers and the Coq Fcl (in v = s^2) equals stated F
h = lambda x: mp.cos(x)*mp.e**(x*x/2)-1
P = lambda x: h(x)**2
d0 = P(1)-P(1/mp.sqrt(3))
tail = P(1/mp.sqrt(3))*mp.e**6*(mp.pi/3+2/(9*mp.pi))*mp.e**(-3*mp.pi**2/2)
print("O2: Phi(1)=", mp.nstr(P(1), 8), " Phi(1/sqrt3)=", mp.nstr(P(1/mp.sqrt(3)), 8),
      " (2/3)delta0=", mp.nstr(2*d0/3, 8), " tail=", mp.nstr(tail, 8))
# direct tail integral vs bound
direct = mp.quad(lambda t: t*t*mp.e**(-1.5*t*t), [mp.pi, mp.inf])
print("    int_pi^inf t^2 e^{-3t^2/2} =", mp.nstr(direct, 8), "<= bound", mp.nstr((mp.pi/3+2/(9*mp.pi))*mp.e**(-1.5*mp.pi**2), 8))
Fcl = lambda v: mp.sqrt(2*mp.pi)*(mp.mpf(1)/2/mp.sqrt(3-2*v)*(1+mp.e**(-2*v/(3-2*v)))
                                  - 2/mp.sqrt(3-v)*mp.e**(-v/(2*(3-v))) + 1/mp.sqrt(3))
print("    max |Fcl(s^2)-F(s)| on grid:", mp.nstr(max(abs(Fcl(mp.mpf(i)/100)-F(mp.sqrt(mp.mpf(i)/100))) for i in range(101)), 3))
print("    s-range of Fcl_incr: [", mp.nstr(mp.sqrt(mp.mpf(1)/50), 6), ", 1]")
# O3: monotonicity on the Coq-uncovered range s in (0, 0.1415): F'(s) > 0 at high precision
mp.mp.dps = 80
vals = [mp.diff(F, mp.mpf(i)/10000) / (mp.mpf(i)/10000)**7 for i in range(1, 1416, 7)]
print("O3: min F'(s)/s^7 on (0,0.1415]:", mp.nstr(min(vals), 10), " (8*C =", mp.nstr(8*mp.mpf(35)/3888*mp.sqrt(2*mp.pi/3), 10), ")")

# O1b: across dimensions the ordering can break (d=1, a=0.5 versus d=20, a=0.95)
mp.mp.dps = 30
a1, d1, a2, d2 = mp.mpf("0.5"), 1, mp.mpf("0.95"), 20
print("O1b: d=1,a=0.5: acc", mp.nstr(acc(a1), 8), "W", mp.nstr(G(a1, d1), 8))
print("     d=20,a=0.95: acc", mp.nstr(acc(a2), 8), "W", mp.nstr(G(a2, d2), 8))
print("     same order (W<W' iff acc<acc')?", (G(a1, d1) < G(a2, d2)) == (acc(a1) < acc(a2)))
