# Check of R2: population SIGReg of the identity-covariance two-class Gaussian embedding, closed form and d^-4 law.
import sys, math
import numpy as np
import mpmath as mp
from scipy import integrate, special
mp.mp.dps = 40
ok = True
def check(name, cond, info=""):
    global ok
    print(("ok   " if cond else "FAIL ") + name, info)
    ok = ok and bool(cond)

SQ2PI = math.sqrt(2*math.pi)
def F(x):
    return ((1 + np.exp(-2*x/(3-2*x)))/(2*np.sqrt(3-2*x)) - 2*np.exp(-x/(2*(3-x)))/np.sqrt(3-x) + 1/math.sqrt(3))
def Fmp(x):
    x = mp.mpf(x)
    return ((1 + mp.exp(-2*x/(3-2*x)))/(2*mp.sqrt(3-2*x)) - 2*mp.exp(-x/(2*(3-x)))/mp.sqrt(3-x) + 1/mp.sqrt(3))
def S_def(psi):
    f = lambda t: abs(psi(t) - mp.exp(-t*t/2))**2*mp.exp(-t*t/2)
    return mp.quad(f, [mp.mpf(k)/2 for k in range(-28, 29)])

# (i) per-direction closed form against the definition (characteristic function of the two-class projection)
for b in ('0', '0.1', '0.35', '0.6', '0.85', '1'):
    b = mp.mpf(b)
    psi = lambda t: mp.cos(b*t)*mp.exp(-(1-b*b)*t*t/2)
    lhs = S_def(psi); rhs = mp.sqrt(2*mp.pi)*Fmp(b*b)
    check("(i) S(u)=sqrt(2pi)F(beta^2), beta=%s" % b, abs(lhs-rhs) < 1e-25, float(lhs))
check("F(0)=0", abs(Fmp(0)) < 1e-18)

# (i) again by Monte Carlo from the model itself (samples of z, a random direction), kernel/V-statistic form of the population loss
rng = np.random.default_rng(1)
d, a = 3, 0.9
nu = rng.normal(size=d); nu *= a/np.linalg.norm(nu)
u = nu + 0.1*rng.normal(size=d); u /= np.linalg.norm(u)
n = 2_000_000
eps = rng.choice([-1.0, 1.0], size=n)
w, V = np.linalg.eigh(np.eye(d) - np.outer(nu, nu))
root = V @ np.diag(np.sqrt(np.clip(w, 0, None))) @ V.T
z = eps[:, None]*nu[None, :] + rng.normal(size=(n, d)) @ root
check("Cov(z)=I (Monte Carlo)", np.abs(np.cov(z.T) - np.eye(d)).max() < 5e-3)
y = z @ u
y1, y2 = y[:n//2], y[n//2:]
mc = SQ2PI*(np.mean(np.exp(-(y1-y2)**2/2)) - math.sqrt(2)*np.mean(np.exp(-y**2/4)) + 1/math.sqrt(3))
beta = float(nu @ u)
check("(i) Monte Carlo of the model, d=3 a=0.9", abs(mc - SQ2PI*F(beta**2)) < 4e-3, (mc, SQ2PI*F(beta**2)))

# (ii) W_d(a) = sqrt(2pi) E F(a^2 B), B ~ Beta(1/2,(d-1)/2); compare with a direct average over the sphere (d=2: angle; d=3: u_1 uniform)
def W(d, a):
    # sqrt(2pi) * E F(a^2 u_1^2), u uniform on the unit sphere of R^d; u_1 has density prop. to (1-s^2)^((d-3)/2) on [-1,1]
    if d == 1: return mp.sqrt(2*mp.pi)*Fmp(a*a)
    a = mp.mpf(a)
    if d == 2:
        num = mp.quad(lambda th: Fmp(a*a*mp.cos(th)**2), [0, mp.pi/4, mp.pi/2]); den = mp.pi/2
    else:
        e = mp.mpf(d-3)/2
        sc = 1/mp.sqrt(d)
        pts = sorted(set([mp.mpf(0)] + [min(mp.mpf(1), k*sc) for k in (1, 2, 3, 4, 6, 8, 12, 16, 24, 40)] + [mp.mpf(1)]))
        num = mp.quad(lambda x: Fmp(a*a*x*x)*(1-x*x)**e, pts)
        den = mp.quad(lambda x: (1-x*x)**e, pts)
    return mp.sqrt(2*mp.pi)*num/den
mp.mp.dps = 40
a = 0.8
ang = np.linspace(0, 2*np.pi, 20001)[:-1]
check("(ii) d=2 direct average over the circle", abs(W(2, a) - SQ2PI*np.mean(F(a*a*np.cos(ang)**2))) < 1e-11)
s = (np.arange(200000)+0.5)/200000*2-1
check("(ii) d=3 direct average (u_1 uniform on [-1,1])", abs(W(3, a) - SQ2PI*np.mean(F(a*a*s*s))) < 1e-9)
check("(ii) W_d(0)=0 and W_d(a)>0", all(abs(W(d, 0.0)) < 1e-30 for d in (1, 2, 5)) and all(W(d, a) > 0 for d in (1, 2, 3, 8, 32) for a in (0.2, 0.5, 1.0)))

# (iii) remainder bound |sqrt(2pi)F(x) - c x^4| <= M x^5 on [0,1]
c = math.sqrt(2*math.pi/3)*35/3888
Theta = lambda t: mp.cosh(t)*mp.exp(t*t/2) - 1 - t*t - 5*t**4/12
M = 2*mp.quad(lambda t: (t**4*Theta(t)/6 + Theta(t)**2)*mp.exp(-3*t*t/2), [0, 2, 5, 10, 20, mp.inf])
print("M =", M)
check("M <= 4.13", M < mp.mpf('4.13'))
xs = [mp.mpf(k)/400 for k in range(1, 401)] + [mp.mpf(10)**(-k) for k in range(3, 7)]
cmp_ = mp.sqrt(2*mp.pi/3)*35/3888
worst = max(abs(mp.sqrt(2*mp.pi)*Fmp(x) - cmp_*x**4)/x**5 for x in xs)
check("(iii) |sqrt(2pi)F(x)-c x^4| <= M x^5 on a grid of (0,1]", worst <= M, float(worst))
# pointwise ingredients of the proof
ts = np.linspace(-6, 6, 2401)
ok_pt = True
for b in (0.05, 0.3, 0.7, 1.0):
    for t in ts:
        sv = b*t
        h = mp.cos(sv)*mp.exp(sv*sv/2) - 1
        if abs(h + sv**4/12) > b**6*Theta(mp.mpf(t))*(1+1e-12) + 1e-18: ok_pt = False
check("pointwise |h(bt)+ (bt)^4/12| <= b^6 Theta(t)", ok_pt)

def m(k, d):
    r = mp.mpf(1)
    for j in range(k): r *= mp.mpf(2*j+1)/(d+2*j)
    return r
for d in (1, 2, 3, 7, 16, 64, 256):
    check("Beta moments d=%d" % d, d == 1 or abs(m(4, d) - mp.beta(mp.mpf(9)/2, mp.mpf(d-1)/2)/mp.beta(mp.mpf(1)/2, mp.mpf(d-1)/2)) < mp.mpf(10)**(-30)*m(4, d))
    for a in (0.3, 0.7, 1.0):
        Wv = W(d, a)
        check("(iii) |W_d(a) - c a^8 m4(d)| <= M a^10 m5(d), d=%d a=%s" % (d, a),
              abs(Wv - cmp_*mp.mpf(a)**8*m(4, d)) <= M*mp.mpf(a)**10*m(5, d), (float(Wv), float(cmp_*mp.mpf(a)**8*m(4, d))))
# (iv) limit d^4 W_d(a) -> sqrt(2pi/3) (35/36)^2 a^8
lim = mp.sqrt(2*mp.pi/3)*(mp.mpf(35)/36)**2
for a in (0.5, 1.0):
    r = [d**4*W(d, a)/(lim*mp.mpf(a)**8) for d in (64, 256, 1024, 4096)]
    check("(iv) d^4 W_d(a) -> sqrt(2pi/3)(35/36)^2 a^8, a=%s" % a, abs(r[-1]-1) < 5e-3 and all(abs(r[i+1]-1) < abs(r[i]-1) for i in range(3)), [float(x) for x in r])
for d in (1, 2, 3, 7, 16, 64, 256, 1024):
    for a in (0.3, 0.7, 1.0):
        am = mp.mpf(a)
        check("(iv) explicit rate, d=%d a=%s" % (d, a),
              abs(d**4*W(d, a) - lim*am**8) <= (1260*cmp_*am**8 + 945*M*am**10)/d)
check("constants: c=0.013028.., limit const=1.36792.., 1260c<16.5, 945M<3903",
      abs(cmp_ - mp.mpf('0.0130278')) < 1e-7 and abs(lim - mp.mpf('1.36792')) < 1e-5 and 1260*cmp_ < 16.5 and 945*M < 3903)
check("105*c = sqrt(2pi/3)(35/36)^2", abs(105*cmp_ - lim) < mp.mpf(10)**(-30))

# probe accuracy: Bayes accuracy of the model is Phi(a/sqrt(1-a^2)); check by Monte Carlo with the optimal linear rule sign(<nu,z>)
a = 0.9
acc = np.mean(np.sign(z @ nu) == eps)
check("optimal linear probe accuracy = Phi(a/sqrt(1-a^2))", abs(acc - special.ndtr(a/math.sqrt(1-a*a))) < 2e-3, (acc, special.ndtr(a/math.sqrt(1-a*a))))
# not part of the theorem (conjecture): F increasing on [0,1]
g = [Fmp(mp.mpf(k)/2000) for k in range(0, 2001)]
print("numerical evidence only (conjecture, not claimed): F increasing on a grid of [0,1]:", all(g[k+1] > g[k] for k in range(2000)))
print("CHECK PASS" if ok else "CHECK FAIL")
sys.exit(0 if ok else 1)
