# Check of R1: scale law of population SIGReg and reversal against the collapsed encoder.
import sys, math
import mpmath as mp
mp.mp.dps = 25
ok = True
def check(name, cond, info=""):
    global ok
    print(("ok   " if cond else "FAIL ") + name, info)
    ok = ok and bool(cond)

SQ2PI = mp.sqrt(2*mp.pi)
K0 = SQ2PI*(1 - mp.sqrt(2) + 1/mp.sqrt(3))
KINF = SQ2PI/mp.sqrt(3)
def G(v): return SQ2PI*(1/mp.sqrt(1+2*v) - 2/mp.sqrt(2+v) + 1/mp.sqrt(3))

def S_def(psi, step=0.5):
    # definition: integral over R of |psi(t)-exp(-t^2/2)|^2 exp(-t^2/2) dt (integrand < 1e-170 beyond |t|=40... use 12 pieces)
    f = lambda t: abs(psi(t) - mp.exp(-t*t/2))**2*mp.exp(-t*t/2)
    n = int(round(14/step))
    pts = [mp.mpf(x)*step for x in range(-n, n+1)]
    return mp.quad(f, pts)

# (a) kernel form for finite-atom laws, per direction u, with scale c
import random
random.seed(7)
for trial in range(6):
    d = random.choice([1, 2, 3])
    n = random.choice([1, 2, 3, 4])
    atoms = [[random.uniform(-2, 2) for _ in range(d)] for _ in range(n)]
    if trial % 2 == 0: atoms[0] = [0.0]*d          # atom at the origin
    w = [random.random() for _ in range(n)]; sw = sum(w); w = [x/sw for x in w]
    u = [random.gauss(0, 1) for _ in range(d)]; nu = math.sqrt(sum(x*x for x in u)); u = [x/nu for x in u]
    c = random.choice([0.0, 0.5, 1.3, 4.0])
    y = [c*sum(a*b for a, b in zip(u, at)) for at in atoms]
    psi = lambda t: sum(wj*mp.exp(1j*t*yj) for wj, yj in zip(w, y))
    lhs = S_def(psi)
    rhs = SQ2PI*(sum(w[j]*w[k]*mp.exp(-(y[j]-y[k])**2/2) for j in range(n) for k in range(n))
                 - mp.sqrt(2)*sum(w[j]*mp.exp(-y[j]**2/4) for j in range(n)) + 1/mp.sqrt(3))
    check("(a) kernel form, atoms d=%d n=%d c=%s" % (d, n, c), abs(lhs-rhs) < 1e-12, float(lhs))
    if c == 0.0:
        check("(b) L(0)=kappa0", abs(lhs-K0) < 1e-12)

# (c) limit for a finite-atom law in d=2, averaging over directions by quadrature in the angle
import numpy as np
def L_atoms(atoms, w, c):
    A = np.array(atoms); wv = np.array(w)
    th = 2*np.pi*np.arange(400000)/400000        # periodic trapezoid rule over the circle of directions
    Y = c*(np.outer(np.cos(th), A[:, 0]) + np.outer(np.sin(th), A[:, 1]))
    k = np.zeros(len(th))
    for j in range(len(w)):
        for l in range(len(w)):
            k += wv[j]*wv[l]*np.exp(-(Y[:, j]-Y[:, l])**2/2)
    Su = math.sqrt(2*math.pi)*(k - math.sqrt(2)*(np.exp(-Y**2/4) @ wv) + 1/math.sqrt(3))
    return mp.mpf(float(Su.mean()))
atoms = [[0.0, 0.0], [1.0, 0.3], [-0.7, 1.1]]; w = [0.2, 0.5, 0.3]
mp.mp.dps = 15
lim = SQ2PI*(sum(x*x for x in w) - mp.sqrt(2)*w[0] + 1/mp.sqrt(3))
v1 = L_atoms(atoms, w, 200.0); v2 = L_atoms(atoms, w, 800.0)
check("(c) atomic limit d=2 (error shrinks like 1/c)", abs(v2-lim) < abs(v1-lim) and abs(v2-lim) < 2e-2, (float(v1), float(v2), float(lim)))
mp.mp.dps = 25

# (c),(d) atomless non-Gaussian law in d=1: uniform on [-1,1]; cf of c*z is sin(ct)/(ct)
def L_unif(c):
    psi = lambda t: mp.mpf(1) if c*t == 0 else mp.sin(c*t)/(c*t)
    return S_def(psi, step=min(0.5, 2.0/max(c, 1e-9)))
mp.mp.dps = 15
vals = [L_unif(c) for c in (0.0, 1.0, 1.7, 5.0, 30.0, 120.0)]
mp.mp.dps = 25
check("(b) uniform, c=0 gives kappa0", abs(vals[0]-K0) < 1e-11)
check("(c) uniform, L(c)->kappa_inf", abs(vals[-1]-KINF) < 3e-2 and abs(vals[-1]-KINF) < abs(vals[-2]-KINF), [float(x) for x in vals])
check("(d) uniform: good scale beats collapse, large scale loses to collapse", vals[2] < K0 < vals[-2])
# closed kernel form for uniform (d=1) at c=1.7 by double integral
c = mp.mpf('1.7')
# density of z-z' is (2-|s|)/4 on [-2,2]
kern = mp.quad(lambda s: (2-abs(s))/4*mp.exp(-(c*s)**2/2), [-2, 0, 2])
m1 = mp.quad(lambda x: mp.exp(-(c*x)**2/4)/2, [-1, 0, 1])
check("(a) kernel form, uniform law", abs(vals[2] - SQ2PI*(kern - mp.sqrt(2)*m1 + 1/mp.sqrt(3))) < 1e-10)

# (e) Gaussian closed form, isotropic (any d: projection is N(0,c^2)) and anisotropic d=2
for c in (0.0, 0.3, 1.0, 2.0, 2.59, 7.0):
    psi = lambda t: mp.exp(-c*c*t*t/2)
    check("(e) Gaussian closed form c=%s" % c, abs(S_def(psi) - G(c*c)) < 1e-12)
lam = (0.3, 5.0)
mp.mp.dps = 15
direct = mp.quad(lambda th: S_def(lambda t: mp.exp(-(lam[0]*mp.cos(th)**2+lam[1]*mp.sin(th)**2)*t*t/2)), [0, mp.pi/2])/(mp.pi/2)
formula = mp.quad(lambda th: G(lam[0]*mp.cos(th)**2+lam[1]*mp.sin(th)**2), [0, mp.pi/2])/(mp.pi/2)
check("(e) anisotropic Gaussian d=2: E_u G(u' Sigma u)", abs(direct-formula) < 1e-10)
mp.mp.dps = 25
# with a mean: N(m, s^2) projection
m, s2 = mp.mpf('0.8'), mp.mpf('1.9')
psi = lambda t: mp.exp(1j*m*t - s2*t*t/2)
cf = SQ2PI*(1/mp.sqrt(1+2*s2) - 2*mp.exp(-m*m/(2*(2+s2)))/mp.sqrt(2+s2) + 1/mp.sqrt(3))
check("(e') Gaussian with mean", abs(S_def(psi)-cf) < 1e-12)

# (e) shape of G: zero at 1, monotone pieces, sup, threshold
check("G(1)=0", abs(G(1)) < 1e-20)
grid = [mp.mpf(k)/200 for k in range(0, 4001)]
gv = [G(v) for v in grid]
check("G strictly decreasing on [0,1]", all(gv[k+1] < gv[k] for k in range(0, 200)))
check("G strictly increasing on [1,20]", all(gv[k+1] > gv[k] for k in range(200, 4000)))
check("G < kappa_inf on grid and at 1e12", all(x < KINF for x in gv) and G(mp.mpf(10)**12) < KINF and KINF - G(mp.mpf(10)**12) < 1e-5)
vstar = mp.findroot(lambda v: G(v)-K0, 6.7)
check("threshold v* in (6.7158, 6.7159), c* in (2.5914, 2.5915)", mp.mpf('6.7158') < vstar < mp.mpf('6.7159') and mp.mpf('2.5914') < mp.sqrt(vstar) < mp.mpf('2.5915'), (float(vstar), float(mp.sqrt(vstar))))
check("G(v)<kappa0 on (0,6.7158], G(v)>kappa0 on [6.7159,20]", all((gv[k] < K0) for k in range(1, 4001) if grid[k] <= mp.mpf('6.7158')) and all((gv[k] > K0) for k in range(1, 4001) if grid[k] >= mp.mpf('6.7159')))
check("kappa_inf/kappa0 = 1/(1+sqrt3-sqrt6)", abs(KINF/K0 - 1/(1+mp.sqrt(3)-mp.sqrt(6))) < 1e-20, float(KINF/K0))

# Monte Carlo sanity check of the population kernel form against the lab-style statistic mean:
# E[EP_N]/N -> S; here we just verify the V-statistic identity on a sample (finite-sample, full-line integral)
import numpy as np
rng = np.random.default_rng(0)
ys = rng.standard_t(3, size=40)*0.7
psiN = lambda t: sum(mp.exp(1j*t*float(a)) for a in ys)/len(ys)
vstat = SQ2PI*(np.mean(np.exp(-(ys[:, None]-ys[None, :])**2/2)) - math.sqrt(2)*np.mean(np.exp(-ys**2/4)) + 1/math.sqrt(3))
check("(a) on an empirical law (N=40 atoms)", abs(S_def(psiN) - vstat) < 1e-9)

print("CHECK PASS" if ok else "CHECK FAIL")
sys.exit(0 if ok else 1)
