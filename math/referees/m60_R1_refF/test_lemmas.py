# Referee refF: tests of the proof steps that Coq does NOT cover (Lemma A, Lemma B, Step 9 constants, gamma_c edge)
import math, random
import numpy as np, mpmath as mp
mp.mp.dps = 40
random.seed(7); np.random.seed(7)
n = 0; bad = []
def note(ok, msg):
    global n; n += 1
    if not ok: bad.append(msg); print("FAIL", msg)
T = lambda m, h: np.exp(-(m+h)**2/4) + np.exp(-(m-h)**2/4)

# Objection 1 premise: for fixed h > sqrt2 the best bias is NOT m = 0 (so "m=0 wlog" cannot be slice-wise)
for h in [1.5, 2.0, 3.0]:
    ms = np.linspace(-8, 8, 160001); j = np.argmax(T(ms, h))
    print(f"h={h}: argmax_m T = {ms[j]:+.4f}, T={T(ms[j],h):.6f}  vs T(0,h)={T(0.0,h):.6f}, Lemma B cap 2e^-1/2={2*math.exp(-.5):.6f}")
    note(abs(ms[j]) > 0.1, "premise: m=0 optimal even for h>sqrt2")
    note(T(ms[j], h) <= 2*math.exp(-0.5) + 1e-12, f"Lemma B violated at h={h}, m={ms[j]}")

# Lemma A: cosh(y) <= exp(y^2/2); T(m,h) <= 2 exp(-h^2/4) exp(-m^2(2-h^2)/8); for h^2<=2, T(m,h) < T(0,h) when m != 0
for _ in range(200000):
    y = random.uniform(-30, 30) if random.random() < .5 else random.gauss(0, 1e-3)
    note(mp.cosh(y) <= mp.exp(mp.mpf(y)**2/2), f"cosh bound fails y={y}") if _ < 3000 else None
M = np.random.uniform(-10, 10, 2_000_000); H = np.random.uniform(-math.sqrt(2), math.sqrt(2), 2_000_000)
note(np.all(T(M, H) <= 2*np.exp(-H**2/4)*np.exp(-M**2*(2-H**2)/8)*(1+1e-12)), "Lemma A product bound violated")
note(np.all(T(M, H) <= T(0.0, H) + 1e-15), "Lemma A consequence violated (h^2<=2)")
# boundary h^2 = 2 exactly, small m: strictness in high precision
for m in [mp.mpf(10)**(-k) for k in range(1, 9)]:
    h = mp.sqrt(2)
    d = 2*mp.exp(-h*h/4) - (mp.exp(-(m+h)**2/4) + mp.exp(-(m-h)**2/4))
    note(d > 0, f"strictness fails at h=sqrt2, m={m}: {d}")
# Lemma B: sup over h^2>=2 of T, dense grid + random, including h just above sqrt2
hh = np.linspace(math.sqrt(2), 12, 4001); mm = np.linspace(-14, 14, 5601)
MM, HH = np.meshgrid(mm, hh, indexing="ij"); TT = T(MM, HH)
k = np.unravel_index(np.argmax(TT), TT.shape)
print("Lemma B: sup T on grid =", TT[k], "at (m,h)=", (MM[k], HH[k]), " cap =", 2*math.exp(-0.5))
note(TT[k] <= 2*math.exp(-0.5) + 1e-13, "Lemma B violated on grid")
# Step 9 constants
c1 = mp.sqrt(2)*mp.exp(-mp.mpf(1)/2); c2 = mp.mpf(7)/8*mp.mpf(2)**(mp.mpf(2)/7); qs = mp.mpf(6)/7*mp.log(2)
print("sqrt2*e^-1/2 =", mp.nstr(c1, 12), " (7/8)2^(2/7) =", mp.nstr(c2, 12), " q* =", mp.nstr(qs, 12))
note(c1 < mp.mpf("0.8578") and c2 > mp.mpf("1.0666") and qs < 2, "Step 9 constants wrong")
xs = mp.mpf(2)**(-mp.mpf(3)/14)
note(abs(xs**8/2 - mp.sqrt(2)*xs/8) < mp.mpf(10)**(-35), "x*^8/2 != sqrt2 x*/8")
note(abs(4*(1-mp.sqrt(2)/4) + mp.sqrt(2) - 4) < mp.mpf(10)**(-35), "4 gamma_c + sqrt2 != 4")
# Step 7 / Step 8 inequalities at random points (F(x)-F(xhat) >= xhat^8 (r^8-8r+7)/2)
def rho(x): return x**8 - mp.mpf(2)**(-mp.mpf(3)/2)*x
for _ in range(3000):
    xh = xs + (1-xs)*mp.mpf(random.random()); gam = rho(xh); x = mp.mpf(random.random())**random.choice([1, 8]) or mp.mpf("1e-30")
    F = lambda t: -4*gam*mp.log(t) + t**8/2 - mp.sqrt(2)*t
    r = x/xh
    note(F(x) - F(xh) >= xh**8*(r**8 - 8*r + 7)/2 - mp.mpf(10)**(-30), f"Step 7 inequality fails x={x}, xhat={xh}")
    g2 = (1-mp.sqrt(2)/4)*(1 + mp.mpf(random.random())*random.choice([0, 1e-6, 1, 50]))
    F2 = lambda t: -4*g2*mp.log(t) + t**8/2 - mp.sqrt(2)*t
    note(F2(x) - F2(1) >= (x**8 - 8*x + 7)/2 - mp.mpf(10)**(-30), f"Step 8 inequality fails x={x}, g={g2}")
# gamma = gamma_c exactly: uniqueness with degenerate Hessian; J(0,h)-J(0,0) should be > 0 and ~ c h^4
gc = 1 - mp.sqrt(2)/4
J = lambda m, h, g: g*h*h + mp.mpf(1)/2 + 1/mp.sqrt(3) + mp.exp(-2*h*h)/2 - (mp.exp(-(m+h)**2/4)+mp.exp(-(m-h)**2/4))/mp.sqrt(2)
for k in range(1, 9):
    h = mp.mpf(10)**(-k); d = J(0, h, gc) - J(0, 0, gc); dm = J(h, 0, gc) - J(0, 0, gc); dd = J(h, h, gc) - J(0, 0, gc)
    note(d > 0 and dm > 0 and dd > 0, f"collapse not strict min at gamma_c, scale {h}")
    if k in (2, 5, 8): print(f"gamma_c edge: h=1e-{k}: [J(0,h)-J(0,0)]/h^4 = {mp.nstr(d/h**4, 8)}, [J(h,0)-J(0,0)]/h^2 = {mp.nstr(dm/h**2, 8)}")
print("TESTS:", n, "FAILURES:", len(bad))
