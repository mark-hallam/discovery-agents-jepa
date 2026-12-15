# Independent attack on m22/R2, written from SETTING+STATEMENT only.
import numpy as np, mpmath as mp
from scipy.optimize import minimize
rng = np.random.default_rng(0)
mp.mp.dps = 150  # 40 digits gave a spurious psi tie at k=1e-20,a=1e-4 (a*k=1e-24, difference ~1e-48)
fails = []; ntests = 0

def moments(Z, Zp):
    D = Z - Zp
    E = D.T @ D / len(Z)
    K = np.cov(Z.T, bias=True).reshape(Z.shape[1], Z.shape[1])
    return E, K

def L_cr(E, K, mu, a): return np.trace(E) - mu/2*np.linalg.slogdet(np.eye(len(K)) + a*K)[1]
def L_mo(E, K, nu): return np.trace(E) + nu*np.sum((K - np.eye(len(K)))**2)

def fd_grad(Lfun, E, K, h=1e-6):
    d = len(K); G = np.zeros((d, d))
    for i in range(d):
        for j in range(d):
            B = np.zeros((d, d)); B[i, j] = h
            Mp = np.eye(d)+B; Mm = np.eye(d)-B
            G[i, j] = (Lfun(Mp@E@Mp.T, Mp@K@Mp.T) - Lfun(Mm@E@Mm.T, Mm@K@Mm.T))/(2*h)
    return G

# Test 1: gradient formula (i),(ii) "iff" -- grad = 2E - mu a K(I+aK)^-1 ; 2E + 4 nu K(K-I)
for trial in range(300):
    d = rng.integers(1, 7); N = 50
    Z = rng.normal(size=(N, d)) @ rng.normal(size=(d, d)) * rng.uniform(0.01, 5)
    Zp = Z + rng.normal(size=(N, d))*rng.uniform(0, 3)
    E, K = moments(Z, Zp); mu, a, nu = rng.uniform(0.01, 10, 3)
    G1 = fd_grad(lambda E_, K_: L_cr(E_, K_, mu, a), E, K)
    F1 = 2*E - mu*a*K@np.linalg.inv(np.eye(d)+a*K)
    G2 = fd_grad(lambda E_, K_: L_mo(E_, K_, nu), E, K)
    F2 = 2*E + 4*nu*K@(K-np.eye(d))
    ntests += 1
    s = max(1, np.abs(G1).max(), np.abs(G2).max())
    if np.abs(G1-F1).max()/s > 1e-5 or np.abs(G2-F2).max()/s > 1e-5:
        fails.append(("gradformula", d, np.abs(G1-F1).max(), np.abs(G2-F2).max()))

# Test 2: actually find stationary points of a linear JEPA f = A x (A free) by optimisation,
# with exchangeable (symmetrised) data, then check (i)-(v) at the optimum.
def run_linear(n, d, which, mu, a, nu, rho_scale):
    N = 400
    X = rng.normal(size=(N, n)) * rng.uniform(0.2, 2, n)
    Xp = rho_scale*X + rng.normal(size=(N, n))*rng.uniform(0.1, 2, n)
    Xa = np.vstack([X, Xp]); Xb = np.vstack([Xp, X])   # exchangeable empirical law
    Cxx = np.atleast_2d(np.cov(Xa.T, bias=True)); Dd = Xa - Xb; Exx = Dd.T@Dd/len(Xa)
    def L(Av):
        A = Av.reshape(d, n); E = A@Exx@A.T; K = A@Cxx@A.T
        return L_cr(E, K, mu, a) if which == 'cr' else L_mo(E, K, nu)
    def g(Av):
        A = Av.reshape(d, n); E = A@Exx@A.T; K = A@Cxx@A.T
        if which == 'cr': M = 2*Exx.T*0 + 0; GA = 2*A@Exx - mu*a*np.linalg.solve(np.eye(d)+a*K, A@Cxx)
        else: GA = 2*A@Exx + 4*nu*(K-np.eye(d))@A@Cxx
        return GA.ravel()
    best = None
    for s in range(3):
        r = minimize(L, rng.normal(size=d*n), jac=g, method='BFGS', options={'gtol': 1e-12, 'maxiter': 20000})
        if best is None or r.fun < best.fun: best = r
    A = best.x.reshape(d, n); E = A@Exx@A.T; K = A@Cxx@A.T
    Za = Xa@A.T; Zb = Xb@A.T
    return E, K, Za, Zb, np.abs(g(best.x)).max()

for trial in range(120):
    n = rng.integers(1, 7); d = rng.integers(1, 6); which = ['cr', 'mo'][trial % 2]
    mu, a, nu = rng.uniform(0.05, 8), rng.uniform(0.05, 8), rng.uniform(0.05, 3)
    E, K, Za, Zb, gn = run_linear(n, d, which, mu, a, nu, rng.uniform(-1, 1.2))
    if gn > 1e-6: continue
    ntests += 1
    I = np.eye(d)
    target = mu*a/2*K@np.linalg.inv(I+a*K) if which == 'cr' else 2*nu*K@(I-K)
    sc = max(1, np.abs(E).max())
    if np.abs(E-target).max()/sc > 1e-6: fails.append(("stat_identity", which, np.abs(E-target).max()))
    if np.abs(E@K-K@E).max()/sc > 1e-6: fails.append(("commute", which))
    kap = np.linalg.eigvalsh(K)
    if which == 'cr':
        lp = mu/2*np.sum(a*np.clip(kap,0,None)/(1+a*np.clip(kap,0,None)))
        if abs(np.trace(E)-lp) > 1e-6 or np.trace(E) >= mu*d/2: fails.append(("cr_Lpred",))
        psi = lambda k: mu/2*(a*k/(1+a*k)-np.log1p(a*k))
        if abs(L_cr(E, K, mu, a) - sum(psi(max(k,0)) for k in kap)) > 1e-6: fails.append(("cr_val",))
    else:
        if kap.max() > 1+1e-7: fails.append(("mo_K<=I", kap.max()))
        if abs(np.trace(E) - 2*nu*np.sum(kap*(1-kap))) > 1e-6 or np.trace(E) > nu*d/2+1e-9: fails.append(("mo_Lpred",))
        if abs(L_mo(E, K, nu) - nu*(d-np.sum(K**2))) > 1e-6: fails.append(("mo_val",))
    # (v) level law
    w, U = np.linalg.eigh(K)
    for k, u in zip(w, U.T):
        if k < 1e-6: continue
        y, yp = Za@u, Zb@u
        r = np.corrcoef(y, yp)[0, 1]
        if which == 'cr':
            ok = (1-mu*a/4 < r+1e-9) and r < 1 and abs(k - (mu/(4*(1-r)) - 1/a)) < 1e-5*max(1,k)
        else:
            ok = (r > 1-nu-1e-9) and abs(k - (1-(1-r)/nu)) < 1e-5
        if not ok: fails.append(("levellaw", which, k, r, mu, a, nu))

# Test 3: edge cases with mpmath: kappa=0, boundary thresholds, psi monotonicity
for mu_, a_ in [(1e-6, 1e6), (100, 1e-4), (1, 1)]:
    psi = lambda k: mp.mpf(mu_)/2*(a_*k/(1+a_*k)-mp.log(1+a_*k))
    ks = [mp.mpf(0)] + [mp.mpf(10)**e for e in range(-20, 20)]
    vals = [psi(k) for k in ks]; ntests += 1
    if vals[0] != 0 or any(vals[i+1] >= vals[i] for i in range(len(vals)-1)):
        fails.append(("psi_monotone", mu_, a_))
# exact moment identity check in (iv): nu sum(1-k^2) symbolic
import sympy as sp
k, nu_ = sp.symbols('k nu')
ntests += 1
if sp.simplify(2*nu_*k*(1-k) + nu_*(k-1)**2 - nu_*(1-k**2)) != 0: fails.append(("mo_algebra",))

print("tests_run", ntests); print("failures", len(fails)); print(fails[:10])
