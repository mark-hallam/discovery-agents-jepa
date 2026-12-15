# Referee refF attack on m29/R1, written from SETTING+STATEMENT only (before reading proof / author check).
import numpy as np, mpmath as mp, math, sys
from scipy.optimize import minimize
from scipy.special import roots_jacobi, roots_legendre
rng = np.random.default_rng(20261215)
mp.mp.dps = 40
NT = 0; FAILS = []
def check(name, ok, detail=""):
    global NT; NT += 1
    if not ok:
        FAILS.append((name, detail)); print("FAIL", name, detail)

# ---------- instances (nu as nodes/weights, phi) ----------
def inst_Q():
    t = np.linspace(-5, 5, 17); h = t[1]-t[0]; w = np.full(17, h); w[0] = w[-1] = h/2
    return t, w*np.exp(-t**2/2), np.exp(-t**2/2)
def inst_T(T, m=4000):          # dense Gauss-Legendre stand-in for truncated instance
    x, w = roots_legendre(m); t = T*x
    return t, T*w*np.exp(-t**2/2), np.exp(-t**2/2)
def inst_random(k):             # arbitrary finite nu, arbitrary phi in [0,1] incl. endpoints
    t = rng.normal(0, 3, k); w = rng.exponential(1, k); phi = rng.uniform(0, 1, k)
    phi[rng.integers(k)] = 0.0; phi[rng.integers(k)] = 1.0
    return t, w, phi
def cconst(inst): t, w, phi = inst; return float(np.sum(w*t**2*(1-phi)))
def S0(inst): t, w, phi = inst; return float(np.sum(w*(1-phi)**2))
def S_disc(y, p, inst):
    t, w, phi = inst
    psi = (p[None, :]*np.exp(1j*np.outer(t, y))).sum(1)
    return float(np.sum(w*np.abs(psi-phi)**2))
# exact closed forms for instance P, discrete Y
SQ2PI = math.sqrt(2*math.pi); cP = SQ2PI*(1-2**-1.5); S0P = SQ2PI*(1-math.sqrt(2)+1/math.sqrt(3))
def SP_disc(y, p):
    d = y[:, None]-y[None, :]
    return float(SQ2PI*(p[:, None]*p[None, :]*np.exp(-d**2/2)).sum() - 2*math.sqrt(math.pi)*(p*np.exp(-y**2/4)).sum() + SQ2PI/math.sqrt(3))
def SP_disc_mp(y, p):
    s = mp.mpf(0)
    for a, pa in zip(y, p):
        for b, pb in zip(y, p): s += pa*pb*mp.e**(-(a-b)**2/2)
    s *= mp.sqrt(2*mp.pi)
    s -= 2*mp.sqrt(mp.pi)*sum(pa*mp.e**(-a**2/4) for a, pa in zip(y, p))
    return s + mp.sqrt(2*mp.pi/3)

# ---------- A. constants ----------
f = lambda t: t**2*(1-mp.e**(-t**2/2))*mp.e**(-t**2/2)
cP_mp = mp.quad(f, [-mp.inf, 0, mp.inf]); S0_mp = mp.quad(lambda t: (1-mp.e**(-t**2/2))**2*mp.e**(-t**2/2), [-mp.inf, 0, mp.inf])
check("c_P closed form", abs(cP_mp-mp.sqrt(2*mp.pi)*(1-mp.mpf(2)**(-1.5))) < 1e-25 and abs(cP_mp-mp.mpf("1.6204013")) < 1e-7, str(cP_mp))
check("S(0)_P closed form", abs(S0_mp-mp.sqrt(2*mp.pi)*(1-mp.sqrt(2)+1/mp.sqrt(3))) < 1e-25 and abs(S0_mp-mp.mpf("0.4089230")) < 1e-7, str(S0_mp))
Q = inst_Q(); print("c_P", cP_mp, "S0_P", S0_mp, "c_Q", cconst(Q))
check("c_Q value", abs(cconst(Q)-1.6203376) < 5e-8, repr(cconst(Q)))
# Q instance equals lab code (numpy replica of sigreg per direction, without factor N)
for _ in range(20):
    y = rng.normal(0, rng.uniform(0.1, 3), 50); t = np.linspace(-5, 5, 17)
    re = np.cos(np.outer(y, t)).mean(0); im = np.sin(np.outer(y, t)).mean(0); tg = np.exp(-t**2/2)
    lab = np.trapezoid(((re-tg)**2+im**2)*tg, t)
    check("Q == lab code", abs(lab-S_disc(y, np.full(50, 1/50), Q)) < 1e-12)

# ---------- B. item 1: identity + inequality ----------
def rand_disc(k, scale):
    y = rng.normal(0, scale, k)+rng.normal(0, scale); p = rng.dirichlet(np.ones(k)*rng.choice([0.2, 1, 5]))
    return y, p
def item1_terms(y, p, inst):
    t, w, phi = inst
    V = y[:, None]-y[None, :]; pp = p[:, None]*p[None, :]
    A = sum(wk*(1-fk)*np.sum(pp*(np.cos(tk*V)-1+tk**2*V**2/2)) for tk, wk, fk in zip(t, w, phi))
    psi = (p[None, :]*np.exp(1j*np.outer(t, y))).sum(1)
    B = np.sum(w*phi*np.abs(1-psi)**2)
    return A, B
insts = {"Q": Q, "T3": inst_T(3, 600), "T5": inst_T(5, 600), "T0.01": inst_T(0.01, 50)}
for i in range(6): insts["R%d" % i] = inst_random(int(rng.integers(1, 12)))
worst = 1e9
for name, inst in insts.items():
    c = cconst(inst); s0 = S0(inst)
    for _ in range(150):
        y, p = rand_disc(int(rng.integers(1, 7)), float(rng.choice([1e-6, 1e-3, 0.1, 1, 3])))
        var = float(np.sum(p*y**2)-np.sum(p*y)**2)
        lhs = S_disc(y, p, inst)-s0+c*var
        A, B = item1_terms(y, p, inst)
        sc = max(1, abs(c*var), s0)
        check("item1 identity "+name, abs(lhs-(A+B)) < 1e-9*sc, "%g vs %g" % (lhs, A+B))
        check("item1 ineq "+name, lhs > -1e-10*sc and A > -1e-10*sc and B > -1e-12, "%g" % lhs)
        worst = min(worst, lhs/sc)
print("item1 random: worst normalised slack", worst)
# instance P exact (closed form), incl. huge / tiny scales and lattice-type laws
worst = 1e9
for _ in range(2000):
    y, p = rand_disc(int(rng.integers(1, 8)), float(rng.choice([1e-4, 1e-2, 0.3, 1, 5, 50])))
    var = float(np.sum(p*y**2)-np.sum(p*y)**2)
    lhs = SP_disc(y, p)-S0P+cP*var
    check("item1 ineq P", lhs > -1e-11*max(1, cP*var), "%g" % lhs); worst = min(worst, lhs)
print("item1 P random: min slack", worst)
# adversarial: minimise slack over 2- and 3-atom laws (P, Q, T3), should stay >= 0
def slack_fun(inst_name):
    def fn(th):
        k = len(th)//2; y = th[:k]; q = np.exp(th[k:]-np.max(th[k:])); p = q/q.sum()
        var = float(np.sum(p*y**2)-np.sum(p*y)**2)
        if inst_name == "P": return SP_disc(y, p)-S0P+cP*var
        inst = insts[inst_name]; return S_disc(y, p, inst)-S0(inst)+cconst(inst)*var
    return fn
for nm in ["P", "Q", "T3"]:
    best = 1e9; arg = None
    for k in (2, 3):
        for _ in range(25):
            r = minimize(slack_fun(nm), np.concatenate([rng.normal(0, 2, k), rng.normal(0, 1, k)]), method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-15, "maxiter": 4000})
            if r.fun < best: best = r.fun; arg = r.x
    check("item1 adversarial "+nm, best > -1e-10, "%g" % best)
    print("item1 adversarial min slack", nm, best)
# continuous laws in P with mp: Gaussian N(m,s^2), Student t3, uniform
def SP_cf(psi):  # psi: mp function
    return mp.quad(lambda t: abs(psi(t)-mp.e**(-t**2/2))**2*mp.e**(-t**2/2), mp.linspace(-12, 12, 49))
for s in ["0.001", "0.1", "1", "3"]:
    for m in ["0", "0.5", "4"]:
        s_, m_ = mp.mpf(s), mp.mpf(m)
        val = SP_cf(lambda t: mp.e**(1j*t*m_-s_**2*t**2/2))
        check("item1 Gaussian P", val-S0_mp+cP_mp*s_**2 > -mp.mpf(10)**-20, str(val))

# ---------- C. item 2: sharpness ----------
def ratio_disc(y, p, eps):
    return (SP_disc_mp([eps*mp.mpf(float(a)) for a in y], [mp.mpf(float(b)) for b in p])-S0_mp)/eps**2
for _ in range(8):
    y, p = rand_disc(4, 1.0); y = y-np.sum(p*y); var = float(np.sum(p*y**2))
    pm = [mp.mpf(float(b)) for b in p]; tot_ = sum(pm); pm = [b/tot_ for b in pm]  # exact normalisation in mp (first run lacked this: referee bug, 1e-16/eps^2 artefact)
    mean = sum(mp.mpf(float(a))*b for a, b in zip(y, pm))
    ym = [mp.mpf(float(a))-mean for a in y]; varm = sum(b*a**2 for a, b in zip(ym, pm))
    errs = []
    for e in ["1e-2", "1e-4", "1e-6"]:
        eps = mp.mpf(e); r = (SP_disc_mp([eps*a for a in ym], pm)-S0_mp)/eps**2
        errs.append(abs(r+cP_mp*varm))
    check("item2 limit disc", errs[2] < 1e-8 and errs[2] < errs[1] < errs[0], str(errs))
# heavy tail finite variance: Student t3, psi=exp(-sqrt3|t|)(1+sqrt3|t|), Var=3
errs = []
for e in ["1e-1", "1e-2", "1e-3"]:
    eps = mp.mpf(e); r3 = mp.sqrt(3)
    val = SP_cf(lambda t: mp.e**(-r3*abs(eps*t))*(1+r3*abs(eps*t)))
    errs.append(abs((val-S0_mp)/eps**2+3*cP_mp))
check("item2 limit t3 (heavy tail)", errs[2] < errs[1] < errs[0] and errs[2] < 0.05, str(errs)); print("item2 t3 errors", [mp.nstr(e, 5) for e in errs])
# Q instance, double precision
for _ in range(20):
    y, p = rand_disc(5, 1.0); y = y-np.sum(p*y); var = np.sum(p*y**2); eps = 1e-3
    r = (S_disc(eps*y, p, Q)-S0(Q))/eps**2
    check("item2 limit Q", abs(r+cconst(Q)*var) < 1e-3*max(1, var), "%g" % (r+cconst(Q)*var))

# ---------- D. affine LeJEPA: items 3,4,5 ----------
def sphere_quad(d):
    if d == 1: return np.array([[1.0], [-1.0]]), np.array([.5, .5])
    if d == 2:
        a = 2*np.pi*np.arange(400)/400; return np.stack([np.cos(a), np.sin(a)], 1), np.full(400, 1/400)
    if d == 3:
        x, w = roots_legendre(40); a = 2*np.pi*np.arange(80)/80
        U = np.array([[math.sqrt(1-xi*xi)*math.cos(aj), math.sqrt(1-xi*xi)*math.sin(aj), xi] for xi in x for aj in a])
        return U, np.repeat(w/2, 80)/80
def make_data(n, m, degenerate=False, same_marg=False):
    X = rng.normal(0, 1, (m, n))@rng.normal(0, 1, (n, n))+rng.normal(0, 1, n)
    Xp = rng.uniform(0, 1)*X+rng.normal(0, rng.choice([0.05, 0.5, 2]), (m, n))+rng.normal(0, rng.choice([0, 1]), n)
    if degenerate: X[:, 0] = 0.7
    p = rng.dirichlet(np.ones(m)); return X, Xp, p
def moments(X, Xp, p):
    mu = p@X; Xc = X-mu; Sig = (Xc*p[:, None]).T@Xc; Dm = ((X-Xp)*p[:, None]).T@(X-Xp); return mu, Sig, Dm
def Lfun(W, b, X, Xp, p, lam, inst, d, UQ):
    Z = X@W.T+b; Zp = Xp@W.T+b
    pred = float(p@np.sum((Z-Zp)**2, 1)); U, wu = UQ
    sig = 0.0
    for u, w in zip(U, wu):
        y = Z@u; sig += w*(SP_disc(y, p) if inst == "P" else S_disc(y, p, inst))
    return (1-lam)*pred+lam*sig
def base(inst): return (S0P, cP) if inst == "P" else (S0(inst), cconst(inst))
worst3 = 1e9
for trial in range(240):
    n = int(rng.choice([1, 2, 3, 5])); d = int(rng.choice([1, 2, 3])); m = int(rng.integers(2, 9))
    inst = "P" if trial % 2 == 0 else Q; s0, c = base(inst); UQ = sphere_quad(d)
    X, Xp, p = make_data(n, m, degenerate=(trial % 7 == 0)); mu, Sig, Dm = moments(X, Xp, p)
    lam = float(rng.choice([0, 1, rng.uniform(0, 1), rng.uniform(0, 0.05)]))
    M = (1-lam)*Dm-(lam*c/d)*Sig
    W = rng.normal(0, rng.choice([1e-3, 0.1, 1, 10]), (d, n)); b = rng.normal(0, rng.choice([0, 0.1, 3]), d)
    gap = Lfun(W, b, X, Xp, p, lam, inst, d, UQ)-lam*s0-np.trace(W@M@W.T)
    check("item3 bound", gap > -1e-8*max(1, abs(np.trace(W@M@W.T))), "gap %g n%d d%d lam%g" % (gap, n, d, lam)); worst3 = min(worst3, gap)
print("item3 random: min gap", worst3)
# adversarial for item 3 and item 4 (a)=>(b): minimise L-L0-tr(WMW^T) and, when M PSD, L-L0
cnt_psd = 0
for trial in range(24):
    n = int(rng.choice([1, 2, 3])); d = int(rng.choice([1, 2])); m = 5
    inst = "P" if trial % 2 == 0 else Q; s0, c = base(inst); UQ = sphere_quad(d) if d == 1 else (sphere_quad(2)[0][::10], np.full(40, 1/40))
    X, Xp, p = make_data(n, m); mu, Sig, Dm = moments(X, Xp, p)
    mus = np.linalg.eigvalsh(np.linalg.solve(np.linalg.cholesky(Sig), np.linalg.solve(np.linalg.cholesky(Sig), Dm).T))
    lamstar = d*mus[0]/(c+d*mus[0]); lam = lamstar*float(rng.choice([0.5, 0.99, 1.0])); M = (1-lam)*Dm-(lam*c/d)*Sig
    def g3(th): W = th[:d*n].reshape(d, n); b = th[d*n:]; return Lfun(W, b, X, Xp, p, lam, inst, d, UQ)-lam*s0-np.trace(W@M@W.T)
    def g4(th): W = th[:d*n].reshape(d, n); b = th[d*n:]; return Lfun(W, b, X, Xp, p, lam, inst, d, UQ)-lam*s0
    for g, nm in ((g3, "item3 adversarial"), (g4, "item4 global-min when M PSD (lam<=lam*)")):
        best = 1e9
        for _ in range(3):
            r = minimize(g, rng.normal(0, rng.choice([0.01, 1]), d*n+d), method="BFGS", options={"gtol": 1e-12, "maxiter": 300})
            best = min(best, r.fun)
        check(nm, best > -1e-9, "%g n%d d%d lam/lam*=%g" % (best, n, d, lam/lamstar))
# item 5: threshold + inertia, incl. exact threshold, mu_1=0, lam in {0,1}
for trial in range(400):
    n = int(rng.integers(1, 7)); d = int(rng.choice([1, 2, 16, 1024])); c = float(rng.choice([cP, cconst(Q), 1e-3, 50]))
    A = rng.normal(0, 1, (n, n+2)); Sig = A@A.T; r = n if trial % 5 else max(0, n-1)
    Bm = rng.normal(0, 1, (n, r)) if r else np.zeros((n, 1)); Dm = Bm@Bm.T*float(rng.choice([1e-3, 1, 100]))
    Lc = np.linalg.cholesky(Sig); G = np.linalg.solve(Lc, np.linalg.solve(Lc, Dm).T); G = (G+G.T)/2
    mus = np.linalg.eigvalsh(G); mu1 = max(mus[0], 0.0); lamstar = d*mu1/(c+d*mu1)
    for lam in [0.0, 1.0, lamstar*(1-1e-6), min(1, lamstar*(1+1e-6)+1e-9), float(rng.uniform(0, 1))]:
        M = (1-lam)*Dm-(lam*c/d)*Sig; ev = np.linalg.eigvalsh((M+M.T)/2); tol = 1e-9*max(1, np.abs(ev).max())
        thr = lam*c/((1-lam)*d) if lam < 1 else np.inf
        margin = np.min(np.abs(mus-thr)) if lam < 1 else 1
        if abs(lam-lamstar) > 1e-8*max(lamstar, 1e-3) or True:
            psd = ev[0] > -tol
            # skip ambiguous numerically-on-threshold cases
            if margin > 1e-7*max(1, thr if np.isfinite(thr) else 1) or lam == 0:
                check("item5 PSD iff lam<=lam*", psd == (lam <= lamstar+1e-15) or (lam == 0), "lam %g lam* %g ev0 %g" % (lam, lamstar, ev[0]))
                if lam < 1 and lam > 0:
                    check("item5 inertia", int(np.sum(ev < -tol*1e-3)) == int(np.sum(mus < thr)) or abs(ev[np.abs(ev).argmin()]) < 1e-6*np.abs(ev).max(), "neg %d vs %d" % (np.sum(ev < 0), np.sum(mus < thr)))
# item 4 escape direction (M not PSD), d=1..3 exact quadrature, mean-asymmetric views, mp for d=1 P
for trial in range(30):
    n = int(rng.choice([1, 2, 3])); d = int(rng.choice([1, 2, 3])); m = 5
    inst = "P" if trial % 2 == 0 else Q; s0, c = base(inst); UQ = sphere_quad(d)
    X, Xp, p = make_data(n, m); mu, Sig, Dm = moments(X, Xp, p); lam = float(rng.uniform(0.6, 0.999)); M = (1-lam)*Dm-(lam*c/d)*Sig
    ev, evec = np.linalg.eigh(M)
    if ev[0] >= -1e-6: continue
    v = evec[:, 0]; e = rng.normal(0, 1, d); e /= np.linalg.norm(e); eps = 1e-3
    W = eps*np.outer(e, v); b = -eps*e*(v@mu)
    r = (Lfun(W, b, X, Xp, p, lam, inst, d, UQ)-lam*s0)/eps**2
    check("item4 escape ratio", abs(r-ev[0]) < 2e-3*max(1, abs(ev[0])), "%g vs %g" % (r, ev[0]))
# exactly at threshold lam=lam*, along null direction of M, in mp (d=1, P): L-L0 must be >= 0
for trial in range(6):
    m = 4; x = rng.normal(0, 1, m); xp = 0.5*x+rng.normal(0, 0.3, m)+0.2; p = rng.dirichlet(np.ones(m))
    xm = [mp.mpf(float(a)) for a in x]; xpm = [mp.mpf(float(a)) for a in xp]; pm = [mp.mpf(float(a)) for a in p]; tot = sum(pm); pm = [a/tot for a in pm]
    mean = sum(a*b for a, b in zip(xm, pm)); sig = sum(b*(a-mean)**2 for a, b in zip(xm, pm)); Dd = sum(b*(a-a2)**2 for a, a2, b in zip(xm, xpm, pm))
    mu1 = Dd/sig; lamstar = mu1/(cP_mp+mu1)
    for e in ["1", "1e-1", "1e-3", "1e-6"]:
        w = mp.mpf(e); val = (1-lamstar)*w*w*Dd+lamstar*(SP_disc_mp([w*(a-mean) for a in xm], pm)-S0_mp)
        check("item4 at exact threshold (mp)", val >= 0, mp.nstr(val, 8))

# ---------- E. item 6 ----------
# E1: equality only at Y=0 in (P): slack at constants y0 != 0 and near-degenerate laws strictly positive
for y0 in [1e-3, 0.1, 1, 2*math.pi/0.625, 30]:
    sl = SP_disc_mp([mp.mpf(y0)], [mp.mpf(1)])-S0_mp
    check("item6 P strict at constant", sl > 0, mp.nstr(sl, 8))
# (in Q the lattice constant y0=2pi/0.625 gives equality -- not claimed, just recorded)
print("Q slack at constant y0=2pi/h:", S_disc(np.array([2*math.pi/0.625]), np.array([1.0]), Q)-S0(Q))
# E2: the 'iff' clause: "0<lam<=1, M PSD => ((W,b) global minimiser  <=>  Wx+b=0 a.s.)".
# Degenerate-Sigma attack: x == 0 a.s., x' = +-1 w.p. 1/2, n=d=1, lam=1/2, W=1, b=0.
X = np.zeros((2, 1)); Xp = np.array([[1.0], [-1.0]]); p = np.array([.5, .5]); lam = 0.5
mu, Sig, Dm = moments(X, Xp, p); M = (1-lam)*Dm-(lam*cP/1)*Sig
W = np.array([[1.0]]); b = np.zeros(1); UQ = sphere_quad(1)
Z = X@W.T+b
L_W = Lfun(W, b, X, Xp, p, lam, "P", 1, UQ); L_0 = Lfun(0*W, b, X, Xp, p, lam, "P", 1, UQ)
print("item6 iff attack 1: M =", M.ravel(), " max|Wx+b| =", np.abs(Z).max(), " L(W,b) =", L_W, " L(0,0) =", L_0)
ce1 = (M[0, 0] >= 0) and np.abs(Z).max() == 0 and L_W > L_0+0.1
# second instance, Sigma singular but nonzero: x=(g,0), x'=(g+3xi,h), W=(0,1)
g = np.array([1., 1, -1, -1, 1, 1, -1, -1]); xi = np.array([1., -1, 1, -1, 1, -1, 1, -1]); h = np.array([1., 1, 1, 1, -1, -1, -1, -1])
X = np.stack([g, 0*g], 1); Xp = np.stack([g+3*xi, h], 1); p = np.full(8, 1/8); lam = 0.3
mu, Sig, Dm = moments(X, Xp, p); M = (1-lam)*Dm-(lam*cP/1)*Sig; W = np.array([[0.0, 1.0]]); b = np.zeros(1)
L_W2 = Lfun(W, b, X, Xp, p, lam, "P", 1, UQ); L_02 = Lfun(0*W, b, X, Xp, p, lam, "P", 1, UQ)
print("item6 iff attack 2: eig(M) =", np.linalg.eigvalsh(M), " max|Wx+b| =", np.abs(X@W.T+b).max(), " L(W,b) =", L_W2, " L(0,0) =", L_02)
ce2 = np.linalg.eigvalsh(M)[0] >= 0 and np.abs(X@W.T+b).max() == 0 and L_W2 > L_02+0.1
NT += 2
print("COUNTEREXAMPLE to item-6 'if' direction (Wx+b=0 a.s., M PSD, 0<lam<1, yet not a global minimiser):", ce1, ce2)
# with Sigma PD the last clause (uniqueness) is tested: minimisers found by optimisation collapse to W=0,b=0
for trial in range(6):
    n = 2; d = 1; X, Xp, p = make_data(n, 5); mu, Sig, Dm = moments(X, Xp, p); UQ = sphere_quad(1)
    mus = np.linalg.eigvalsh(np.linalg.solve(np.linalg.cholesky(Sig), np.linalg.solve(np.linalg.cholesky(Sig), Dm).T)); lam = 0.7*mus[0]/(cP+mus[0])
    r = minimize(lambda th: Lfun(th[:2].reshape(1, 2), th[2:], X, Xp, p, lam, "P", 1, UQ), rng.normal(0, 1, 3), method="BFGS", options={"gtol": 1e-13})
    check("item6 uniqueness Sigma PD", np.abs(r.x).max() < 1e-4 or r.fun > lam*S0P+1e-9, str(r.x))

print("\nTESTS RUN:", NT, " FAILS (items 1-5 + PD uniqueness):", len(FAILS))
for f_ in FAILS[:20]: print("  ", f_)
