# Referee refF attack on m60/R1, written from SETTING + STATEMENT only (proof and author's check not yet read).
import math, random, sys
import numpy as np
import mpmath as mp
from scipy.optimize import minimize

mp.mp.dps = 40
random.seed(12345); np.random.seed(12345)
tests = 0; fails = []

def note(ok, msg):
    global tests
    tests += 1
    if not ok:
        fails.append(msg); print("FAIL:", msg)

S2PI = mp.sqrt(2*mp.pi)
GC = 1 - mp.sqrt(2)/4
XS = mp.mpf(2)**(-mp.mpf(3)/14)
QS = mp.mpf(6)/7*mp.log(2)

def Sig_mp(m, h):
    m = mp.mpf(m); h = mp.mpf(h)
    return mp.mpf(1)/2 + 1/mp.sqrt(3) + mp.exp(-2*h*h)/2 - (mp.exp(-(m+h)**2/4) + mp.exp(-(m-h)**2/4))/mp.sqrt(2)

def sigreg_quad(m, h):
    # direct definition: integral |psi - e^{-t^2/2}|^2 e^{-t^2/2}, psi from the two-point law itself
    m = mp.mpf(m); h = mp.mpf(h)
    def integrand(t):
        psi = (mp.exp(1j*t*(m+h)) + mp.exp(1j*t*(m-h)))/2
        d = psi - mp.exp(-t*t/2)
        return (d.real**2 + d.imag**2)*mp.exp(-t*t/2)
    pts = [mp.mpf(k) for k in range(-16, 17)]
    return mp.quad(integrand, pts)

# ---------- (i) closed form ----------
pts = [(0,0),(0,1),(1,0),(3,3),(-2.5,0.7),(0, float(mp.sqrt(QS))),(10,10),(0,20),(7,-0.3),(1e-6,1e-6)]
pts += [(random.uniform(-6,6), random.uniform(-6,6)) for _ in range(25)]
worst = 0
for (m,h) in pts:
    q = sigreg_quad(m,h); c = S2PI*Sig_mp(m,h)
    e = abs(q-c); worst = max(worst, e)
    note(e < mp.mpf(10)**(-18), f"closed form SIGReg mismatch at m={m},h={h}: quad={q}, closed={c}")
print("(i) SIGReg closed form: max abs error over", len(pts), "points =", mp.nstr(worst, 5))

# L_pred = 4 p h^2 by exact enumeration of the pair law
for _ in range(20):
    p = random.choice([0,1,0.5,random.random()]); m = random.uniform(-3,3); h = random.uniform(-3,3)
    e = {1: m+h, -1: m-h}
    lp = sum(0.5*(pr)*(e[s]-e[sp])**2 for s in (1,-1) for sp,pr in ((s,1-p),(-s,p)))
    note(abs(lp - 4*p*h*h) < 1e-12, f"L_pred mismatch p={p},m={m},h={h}")
# S(+1)=S(-1) symmetry
for (m,h) in pts[:8]:
    note(abs(sigreg_quad(m,h)-sigreg_quad(-m,-h)) < mp.mpf(10)**(-18), "S(u) != S(-u)")

# ---------- threshold equivalence gamma>=gamma_c <=> lambda <= 4p/(4p+sqrt(2pi)-sqrt(pi)/2) ----------
def gamma_of(p, lam): return 4*mp.mpf(p)*(1-mp.mpf(lam))/(mp.mpf(lam)*S2PI)
def lam_c(p): return 4*mp.mpf(p)/(4*mp.mpf(p) + S2PI - mp.sqrt(mp.pi)/2)
for _ in range(4000):
    p = random.choice([0, 1, random.random(), 10**random.uniform(-8,0)])
    lam = random.choice([1, random.random(), 10**random.uniform(-8,0)])
    if random.random() < 0.3 and p > 0:
        lam = float(lam_c(p))*(1 + random.choice([-1,1])*10**random.uniform(-14,-2)); lam = min(lam, 1.0)
        if lam <= 0: continue
    a = gamma_of(p,lam) >= GC; b = mp.mpf(lam) <= lam_c(p)
    note(a == b, f"threshold equivalence fails p={p}, lam={lam}")
for p in [0.1, 0.5, 1]:
    note(abs(gamma_of(p, lam_c(p)) - GC) < mp.mpf(10)**(-30), "gamma(lam_c) != gamma_c")

# ---------- (iii) root structure ----------
def g(x): return x**8 - mp.mpf(2)**(-mp.mpf(3)/2)*x
def xhat(gam):
    gam = mp.mpf(gam)
    if gam == 0: return XS
    lo, hi = XS, mp.mpf(1)
    for _ in range(200):
        mid = (lo+hi)/2
        if g(mid) < gam: lo = mid
        else: hi = mid
    return (lo+hi)/2
note(abs(g(XS)) < mp.mpf(10)**(-35), "g(x*) != 0"); note(abs(g(1)-GC) < mp.mpf(10)**(-35), "g(1) != gamma_c")
# count ALL roots of g(x)=gamma in (0,1] by dense sign scan (statement: exactly one in [x*,1); also want none below x*)
xs = np.linspace(1e-9, 1, 2_000_001)
gx = xs**8 - 2**-1.5*xs
for gam in [0.0, 1e-12, 1e-6, 0.01, 0.2, 0.5, 0.6, float(GC)-1e-9]:
    sgn = np.sign(gx - gam)
    changes = int(np.sum(sgn[1:]*sgn[:-1] < 0)) + int(np.sum(sgn == 0))
    # (referee script fix: at gamma=0 the root x* is itself the left endpoint; the scan already sees its sign change)
    in_range = int(np.sum((sgn[1:]*sgn[:-1] < 0) & (xs[1:] >= float(XS)-1e-6)))
    note(in_range == 1, f"gamma={gam}: roots in [x*,1) = {in_range}")
    if gam > 0: note(changes == 1, f"gamma={gam}: total roots in (0,1] = {changes}")

# ---------- (ii)/(iii) global minimisation over ALL (m,h) ----------
def F_np(m, h, gam):
    return gam*h*h + 0.5 + 1/np.sqrt(3) + 0.5*np.exp(-2*h*h) - (np.exp(-(m+h)**2/4)+np.exp(-(m-h)**2/4))/np.sqrt(2)
def F_mp(m, h, gam): return mp.mpf(gam)*mp.mpf(h)**2 + Sig_mp(m,h)

gcf = float(GC)
gammas = [0.0, 1e-9, 1e-4, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.64, gcf-1e-3, gcf-1e-5, gcf-1e-8,
          gcf, gcf+1e-8, gcf+1e-4, 0.7, 1.0, 5.0, 100.0]
# symmetric grid containing m=0 and h=0 exactly; outside [-9,9]^2 use the analytic tail remark printed below
N = 1801
grid = np.linspace(-9, 9, N)
M, H = np.meshgrid(grid, grid, indexing="ij")
print("\n gamma        grid argmin (m,h)        F_min(grid)      claimed (0,hhat)      F(claimed)     gap(grid-claimed)")
for gam in gammas:
    Fg = F_np(M, H, gam)
    i = np.unravel_index(np.argmin(Fg), Fg.shape)
    mg, hg, fg = M[i], H[i], Fg[i]
    if gam >= gcf: hh = mp.mpf(0)
    else: hh = 2*mp.sqrt(-mp.log(xhat(gam)))
    fc = F_mp(0, hh, gam)
    print(f"{gam:<12.9g} ({mg:+.3f},{hg:+.3f})   {fg:.12f}   (0,{mp.nstr(hh,12)})   {mp.nstr(fc,14)}   {mp.nstr(fg-fc,4)}")
    # claimed point must be at least as good as every grid point (up to float eps)
    note(fg - float(fc) > -1e-13, f"gamma={gam}: grid point ({mg},{hg}) beats claimed minimiser by {float(fc)-fg}")
    # grid argmin must be near the claimed set
    note(abs(mg) < 0.02 and abs(abs(hg) - float(hh)) < 0.08, f"gamma={gam}: grid argmin ({mg},{hg}) far from claimed (0,+-{float(hh)})")
    # uniqueness: all grid points within 1e-7 of the min must be near the claimed set (looser near gamma_c where F is flat)
    near = Fg < float(fc) + 1e-5   # (referee script fix: threshold above grid resolution so the set is non-empty)
    dist = np.minimum(np.hypot(M[near], H[near]-float(hh)), np.hypot(M[near], H[near]+float(hh)))
    note(near.any() and dist.max() < (0.45 if abs(gam-gcf) < 2e-3 else 0.2), f"gamma={gam}: near-minimal grid point at distance {dist.max()} from claimed set")
    # random-start local search (Nelder-Mead + BFGS) for other minima, incl. the asymmetric region h>sqrt(2)
    best = (1e9, None)
    for _ in range(60):
        x0 = np.array([random.uniform(-6,6), random.uniform(-6,6)])
        r = minimize(lambda v: F_np(v[0], v[1], gam), x0, method="BFGS", options={"gtol":1e-12})
        if r.fun < best[0]: best = (r.fun, r.x)
    note(best[0] - float(fc) > -1e-12, f"gamma={gam}: local search found lower value {best[0]} at {best[1]} than claimed {float(fc)}")
    note(abs(best[1][0]) < 1e-3 and abs(abs(best[1][1])-float(hh)) < (0.06 if abs(gam-gcf) < 2e-3 else 1e-3),
         f"gamma={gam}: best local-search point {best[1]} not the claimed minimiser (0,+-{float(hh)})")
# tail: if max(|m+h|,|m-h|) >= 9 then Sig >= 1/2+1/sqrt3 - (1+e^{-81/4})/sqrt2 > Sig(0,0) = 1/sqrt3 + 1 - sqrt2... check numerically
tail_lb = 0.5 + 1/math.sqrt(3) - (1+math.exp(-81/4))/math.sqrt(2)
note(tail_lb > 0.5 + 1/math.sqrt(3) + 0.5 - math.sqrt(2), "tail bound does not exclude far region")
print("tail lower bound", tail_lb, "vs F(0,0) =", 1/math.sqrt(3)+1-math.sqrt(2))

# m-direction trap: for fixed h>sqrt(2), m=0 is NOT the best bias; make sure such asymmetric points never win globally
for gam in [0.0, 0.05, 0.3]:
    for h in [1.5, 2.0, 3.0, 5.0]:
        ms = np.linspace(-10, 10, 200001)
        v = F_np(ms, h, gam)
        j = np.argmin(v)
        hh = 2*mp.sqrt(-mp.log(xhat(gam)))
        note(v[j] > float(F_mp(0, hh, gam)) + 1e-6, f"asymmetric point m={ms[j]},h={h} beats claimed at gamma={gam}")

# high-precision first/second order checks at the claimed minimiser and exact (iv) constants
for gam in [0, mp.mpf(1)/1000, mp.mpf(1)/10, mp.mpf(3)/10, mp.mpf(6)/10, GC - mp.mpf(10)**(-10)]:
    hh = 2*mp.sqrt(-mp.log(xhat(gam)))
    gm = mp.diff(lambda m: F_mp(m, hh, gam), 0); gh = mp.diff(lambda h: F_mp(0, h, gam), hh)
    note(abs(gm) < mp.mpf(10)**(-20) and abs(gh) < mp.mpf(10)**(-20), f"gradient nonzero at claimed minimiser gamma={gam}: {gm},{gh}")
    hmm = mp.diff(lambda m: F_mp(m, hh, gam), 0, 2); hhh = mp.diff(lambda h: F_mp(0, h, gam), hh, 2)
    note(hmm > 0 and hhh > 0, f"Hessian not PD at claimed minimiser gamma={gam}: {hmm},{hhh}")
    note(F_mp(0, hh, gam) < F_mp(0, 0, gam), f"claimed minimiser not better than collapse at gamma={gam}")

# (iv) shrinkage
prev = None
gl = [mp.mpf(k)/2000*GC for k in range(0, 2000)]
for gam in gl:
    q = -4*mp.log(xhat(gam))
    if prev is not None: note(q < prev, f"Var not strictly decreasing at gamma={gam}")
    note(q <= QS + mp.mpf(10)**(-30), f"Var exceeds q* at gamma={gam}")
    if gam > 0: note(q < QS, f"Var equals q* at gamma={gam}>0")
    prev = q
note(abs(-4*mp.log(xhat(0)) - QS) < mp.mpf(10)**(-35), "Var(gamma=0) != (6/7) ln 2")
note(QS < 1, "q* >= 1")
for k in [3, 6, 9, 12, 15]:
    q = -4*mp.log(xhat(GC - mp.mpf(10)**(-k)))
    print(f"  Var at gamma_c-1e-{k}: {mp.nstr(q,8)}")
note(-4*mp.log(xhat(GC - mp.mpf(10)**(-15))) < mp.mpf(10)**(-14), "Var does not tend to 0 at gamma_c")
minS = S2PI*(mp.mpf(1)/2 + 1/mp.sqrt(3) - mp.mpf(7)/8*mp.mpf(2)**(mp.mpf(2)/7))
note(abs(minS - S2PI*Sig_mp(0, mp.sqrt(QS))) < mp.mpf(10)**(-35), "min SIGReg closed form mismatch")
note(abs(minS - sigreg_quad(0, mp.sqrt(QS))) < mp.mpf(10)**(-18), "min SIGReg vs quadrature mismatch")
note(abs(minS - mp.mpf("0.026854")) < 5e-7 and minS > 0, f"min SIGReg numeric value {minS}")
print("min SIGReg_pop at gamma=0:", mp.nstr(minS, 15), " gamma_c:", mp.nstr(GC, 12), " x*:", mp.nstr(XS, 12), " q*:", mp.nstr(QS, 12))

# end-to-end in (p, lambda): minimise the full loss L built from the DEFINITION (not Sig), compare with claims
def L_def(m, h, p, lam):
    return (1-lam)*4*p*h*h + lam*float(mp.sqrt(2*mp.pi))*F_np(m, h, 0.0)
for _ in range(40):
    p = random.choice([0.0, 1.0, random.random(), random.random()*0.2]); lam = random.choice([1.0, random.random(), random.random()*0.3+0.01])
    gam = gamma_of(p, lam)
    hh = mp.mpf(0) if gam >= GC else 2*mp.sqrt(-mp.log(xhat(gam)))
    best = (1e9, None)
    for _ in range(25):
        x0 = np.array([random.uniform(-4,4), random.uniform(-4,4)])
        r = minimize(lambda v: L_def(v[0], v[1], p, lam), x0, method="BFGS", options={"gtol":1e-13})
        if r.fun < best[0]: best = (r.fun, r.x)
    tol = 0.08 if abs(float(gam)-gcf) < 5e-3 else 2e-3
    note(abs(best[1][0]) < 2e-3 and abs(abs(best[1][1]) - float(hh)) < tol,
         f"(p,lam)=({p},{lam}) gamma={float(gam)}: optimum {best[1]} vs claimed (0,+-{float(hh)})")
    note(best[0] >= L_def(0.0, float(hh), p, lam) - 1e-12, f"(p,lam)=({p},{lam}): found lower loss than claimed")

print("\nTESTS RUN:", tests, " FAILURES:", len(fails))
for f in fails[:30]: print("  ", f)
