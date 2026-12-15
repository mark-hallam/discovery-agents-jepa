# Independent attack on m13/R2 written from SETTING+STATEMENT only.
import numpy as np, scipy.linalg as sl, scipy.optimize as so, mpmath as mp
rng = np.random.default_rng(12345)
fails = []; ntests = 0
def rec(ok, msg):
    global ntests; ntests += 1
    if not ok: fails.append(msg); print("FAIL", msg)

def inst(n, kscale=None, sym=False):
    A = rng.standard_normal((n, n)); Sig = A@A.T + 0.1*np.eye(n)
    K = rng.standard_normal((n, n))
    if sym: K = (K+K.T)/2
    s = np.linalg.norm(K, 2)
    K = K/s*(rng.uniform(0.05, 0.999) if kscale is None else kscale)
    R = sl.sqrtm(Sig).real; C = R@K@R
    return Sig, C, K

def L(W, P, Sig, C):   # direct second-moment formula in x-coordinates
    return np.trace(P@W@Sig@W.T@P.T) + np.trace(W@Sig@W.T) - 2*np.trace(P@W@C@W.T)
def FB(W,P,Sig,C,mu,al):
    s, ld = np.linalg.slogdet(np.eye(W.shape[0]) + al*W@Sig@W.T)
    return L(W,P,Sig,C) - mu/2*ld
def FV(W,P,Sig,C,lam):
    M = W@Sig@W.T - np.eye(W.shape[0]); return L(W,P,Sig,C) + lam*np.sum(M*M)
def kappa(P, K):
    d, n = P.shape[0], K.shape[0]; m = d*n
    def Q(V): return np.sum((P@V)**2) + np.sum(V*V) - 2*np.trace(V.T@P@V@K)
    E = np.eye(m); M = np.zeros((m, m))
    for i in range(m):
        for j in range(m):
            a = E[i].reshape(d, n); b = E[j].reshape(d, n)
            M[i, j] = (Q(a+b) - Q(a-b))/4
    return np.linalg.eigvalsh(M)[0], M

# 0. Monte Carlo sanity of L formula (Gaussian joint)
Sig, C, K = inst(3)
J = np.block([[Sig, C], [C.T, Sig]]); X = rng.multivariate_normal(np.zeros(6), J, size=400000)
W = rng.standard_normal((2, 3)); P = rng.standard_normal((2, 2))
mc = np.mean(np.sum((X[:, :3]@W.T@P.T - X[:, 3:]@W.T)**2, 1))
rec(abs(mc - L(W,P,Sig,C)) < 0.02*L(W,P,Sig,C), f"MC L {mc} vs {L(W,P,Sig,C)}")

# 1. global inequalities, random + adversarial
for trial in range(300):
    n = rng.integers(1, 5); d = rng.integers(1, 5)
    Sig, C, K = inst(n, sym=(trial % 3 == 0))
    mu, al, lam = rng.uniform(0.01, 5, 3)
    P = rng.standard_normal((d, d))*rng.uniform(0.01, 3)
    if trial % 5 == 0: P = np.zeros((d, d))
    kap, M = kappa(P, K)
    gam = 1 - np.linalg.norm(K, 2)
    rec(kap >= gam*(1 + np.linalg.svd(P, compute_uv=False)[-1]**2) - 1e-9, f"kappa bound trial {trial}")
    Rinv = np.linalg.inv(sl.sqrtm(Sig).real)
    for _ in range(20):
        sc = 10**rng.uniform(-3, 2)
        W = rng.standard_normal((d, n))*sc
        if _ == 0:  # along worst eigenvector
            W = sc*np.linalg.eigh(M)[1][:, 0].reshape(d, n)@Rinv
        tau = np.trace(W@Sig@W.T)
        rec(FB(W,P,Sig,C,mu,al) >= (kap - mu*al/2)*tau - 1e-8*(1+tau**2), f"FB ineq {trial}")
        rec(FV(W,P,Sig,C,lam) >= lam*d + (kap - 2*lam)*tau - 1e-8*(1+tau**2), f"FV ineq {trial}")

# 2. sharp criterion: optimisation attack near threshold
def attack_local(P0, Sig, C, f, val, rad, n, d, tries=30):
    best = np.inf
    for _ in range(tries):
        def obj(z):
            W = z[:d*n].reshape(d, n); dp = z[d*n:].reshape(d, d)
            nr = np.linalg.norm(dp)
            if nr > rad: dp = dp*rad/nr
            return f(W, P0 + dp) - val
        z0 = np.concatenate([rng.standard_normal(d*n)*10**rng.uniform(-3, 1), rng.standard_normal(d*d)*rad/3])
        r = so.minimize(obj, z0, method="Nelder-Mead" if d*n+d*d < 6 else "BFGS", options={"maxiter": 4000})
        best = min(best, r.fun)
    return best
for trial in range(40):
    n = rng.integers(1, 4); d = rng.integers(1, 4)
    Sig, C, K = inst(n, sym=(trial % 2 == 0)); gam = 1 - np.linalg.norm(K, 2)
    mu, al, lam = rng.uniform(0.1, 3, 3)
    for which, th in (("B", mu*al/2), ("V", 2*lam)):
        s = np.sqrt(max(th/gam - 1, 0) + 0.05) * (1 if trial % 2 else -1)
        O = np.linalg.qr(rng.standard_normal((d, d)))[0]
        P0 = s*O; kap, M = kappa(P0, K)
        rec(kap > th, f"consequence kappa(sO)>theta {trial}{which}")
        # neighbourhood radius where kappa stays > theta (crude)
        rad = 1e-3
        if which == "B":
            f = lambda W, P: FB(W, P, Sig, C, mu, al); val = 0
        else:
            f = lambda W, P: FV(W, P, Sig, C, lam); val = lam*d
        b = attack_local(P0, Sig, C, f, val, rad, n, d, tries=6)
        rec(b >= -1e-9, f"local-min attack {trial}{which} best={b}")
        # below threshold: P with kappa<theta must admit descent
        P1 = rng.standard_normal((d, d))*0.3; k1, M1 = kappa(P1, K)
        if k1 < th:
            v = np.linalg.eigh(M1)[1][:, 0].reshape(d, n)@np.linalg.inv(sl.sqrtm(Sig).real)
            rec(min(f(e*v, P1) - val for e in [1e-1, 1e-2, 1e-3, 1e-4]) < 0, f"descent below threshold {trial}{which}")

# 3. non-global: symmetric K with eigen rho
for trial in range(100):
    n = rng.integers(1, 5); d = rng.integers(1, 5)
    Sig, C, K = inst(n, sym=True); ev, U = np.linalg.eigh(K)
    mu, al, lam = rng.uniform(0.1, 3, 3)
    i = rng.integers(n); rho = ev[i]
    R = sl.sqrtm(Sig).real
    def best_val(f):
        b = np.inf
        for t in 10**np.linspace(-3, 1, 200):
            W = t*np.outer(np.eye(d)[0], U[:, i])@np.linalg.inv(R); b = min(b, f(W, rho*np.eye(d)))
        return b
    if 1 - rho**2 < mu*al/2: rec(best_val(lambda W, P: FB(W, P, Sig, C, mu, al)) < 0, f"item3 B {trial}")
    if 1 - rho**2 < 2*lam: rec(best_val(lambda W, P: FV(W, P, Sig, C, lam)) < lam*d, f"item3 V {trial}")

# 4. identity predictor: local <=> global <=> 2(1-rho1) >= theta
for trial in range(150):
    n = rng.integers(1, 5); d = rng.integers(1, 4)
    Sig, C, K = inst(n, sym=(trial % 2 == 0))
    rho1 = np.linalg.eigvalsh((K+K.T)/2)[-1]
    mu, al, lam = rng.uniform(0.05, 3, 3)
    kI, MI = kappa(np.eye(d), K); rec(abs(kI - 2*(1-rho1)) < 1e-9, f"kappa(I) {trial}")
    R = np.linalg.inv(sl.sqrtm(Sig).real)
    for f, th, val in ((lambda W: FB(W, np.eye(d), Sig, C, mu, al), mu*al/2, 0.0),
                       (lambda W: FV(W, np.eye(d), Sig, C, lam), 2*lam, lam*d)):
        glob = min(so.minimize(lambda z: f(z.reshape(d, n)), rng.standard_normal(d*n)*s0).fun for s0 in [0.01, 0.3, 1, 3, 10]) >= val - 1e-9
        v = np.linalg.eigh(MI)[1][:, 0].reshape(d, n)@R
        loc = min(f(e*v) for e in [1e-2, 1e-3, 1e-4]) >= val - 1e-12
        cond = 2*(1-rho1) >= th
        rec(glob == loc == cond, f"item4 {trial} glob={glob} loc={loc} cond={cond}")

# 4b. edge: K = I (rho1 = 1, ||K||=1, kappa(I)=0) and K=0, and d>n
for K0 in [np.eye(2), np.zeros((2, 2)), -np.eye(2)]:
    k, _ = kappa(np.eye(3), K0); rec(abs(k - 2*(1-np.linalg.eigvalsh(K0)[-1])) < 1e-9, "edge kappa(I)")

# 5. explicit instance in high precision
mp.mp.dps = 40
kap = lambda p: p**2 - mp.mpf('1.8')*p + 1
g = lambda u, p: u*kap(p) - mp.mpf(1)/2*mp.log(1 + 4*u)
u = mp.findroot(lambda u: mp.diff(lambda x: g(x, mp.mpf('0.9')), u), 2)
h = g(u, mp.mpf('0.9')); print("explicit: u*=", u, " h=", h)
rec(abs(h + mp.mpf('0.7244')) < 1e-4 and abs(u - mp.mpf('2.3816')) < 1e-4, "explicit h,u")
rec(kap(3) > 2 and kap(1) < 2 and abs((mp.mpf('0.9')+mp.sqrt(mp.mpf('1.81'))) - mp.findroot(lambda p: kap(p)-2, 2.2)) < 1e-20, "explicit thresholds")
# brute global min on grid of (w,p) to confirm h is global
ws = np.linspace(0, 4, 801); ps = np.linspace(-3, 5, 1601)
G = np.array([[w*w*(p*p-1.8*p+1) - 0.5*np.log(1+4*w*w) for p in ps[::4]] for w in ws])
rec(G.min() >= float(h) - 1e-6, f"explicit grid min {G.min()}")
print(f"tests_run={ntests} failures={len(fails)}")
