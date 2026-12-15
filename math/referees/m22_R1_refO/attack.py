# Independent attack on m22/R1 written from SETTING+STATEMENT only.
import numpy as np, scipy.linalg as sl, scipy.optimize as so, mpmath as mp
rng = np.random.default_rng(12345)
fails = []; tests = 0

def L(W, S, D, mu, al):
    d = W.shape[0]
    return np.trace(W @ D @ W.T) - mu/2*np.linalg.slogdet(np.eye(d)+al*W@S@W.T)[1]

def spd(n, cond=10.0):
    Q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    return Q @ np.diag(np.exp(rng.uniform(0, np.log(cond), n))) @ Q.T

def isqrt(S):
    w, V = np.linalg.eigh(S); return V @ np.diag(w**-0.5) @ V.T

def theory(S, D, d, mu, al):
    Si = isqrt(S); M = Si @ D @ Si; M = (M+M.T)/2
    m, Q = np.linalg.eigh(M); tau = mu*al/2
    v = np.maximum(0, mu/(2*m[:d]) - 1/al)
    h = np.where(m[:d] < tau, mu/2 - m[:d]/al - mu/2*np.log(tau/m[:d]), 0.0)
    Wst = np.diag(np.sqrt(v)) @ Q[:, :d].T @ Si
    r = int(np.sum(m[:d] < tau))
    return m, Q, Si, v, h.sum(), Wst, r, tau

def numopt(S, D, d, mu, al, restarts=8):
    n = S.shape[0]; best = None
    f = lambda w: L(w.reshape(d, n), S, D, mu, al)
    for k in range(restarts):
        w0 = rng.standard_normal(d*n) * rng.choice([0.01, 0.3, 1, 3])
        res = so.minimize(f, w0, method='BFGS', options={'gtol': 1e-10, 'maxiter': 20000})
        if best is None or res.fun < best.fun: best = res
    return best

def check(name, cond):
    global tests; tests += 1
    if not cond: fails.append(name); print("FAIL", name)

# 1. random instances: value, W* attains, orthogonal invariance, numeric global opt, minimiser spectrum (b), error spectrum (e)
for trial in range(60):
    n = int(rng.integers(1, 7)); d = int(rng.integers(1, n+1))
    S = spd(n, rng.choice([2, 10, 1e3])); B = rng.standard_normal((n, n))
    D = B @ B.T + 1e-3*np.eye(n) if trial % 3 else spd(n, 50)
    mu = float(np.exp(rng.uniform(-2, 2))); al = float(np.exp(rng.uniform(-2, 3)))
    m, Q, Si, v, val, Wst, r, tau = theory(S, D, d, mu, al)
    check(f"attain{trial}", abs(L(Wst, S, D, mu, al) - val) < 1e-8*(1+abs(val)))
    U = np.linalg.qr(rng.standard_normal((d, d)))[0]
    check(f"orth{trial}", abs(L(U@Wst, S, D, mu, al) - val) < 1e-8*(1+abs(val)))
    res = numopt(S, D, d, mu, al)
    check(f"numlower{trial}", res.fun >= val - 1e-7*(1+abs(val)))
    if abs(res.fun - val) < 1e-7*(1+abs(val)):
        W = res.x.reshape(d, n)
        ev = np.sort(np.linalg.eigvalsh(W@S@W.T))[::-1]
        check(f"spec{trial}", np.allclose(ev, v, atol=1e-4*(1+v.max())))
        ee = np.sort(np.linalg.eigvalsh(W@D@W.T))[::-1]
        pred = np.sort(np.where(np.arange(d) < r, mu/2 - m[:d]/al, 0))[::-1]
        check(f"err{trial}", np.allclose(ee, pred, atol=1e-4*(1+mu)))
        if r >= 1 and (r == n or m[r-1] < m[r] - 1e-6):
            Wr = Q[:, :r].T @ np.linalg.inv(Si)  # rows span {w_i}? w_i = Si q_i, rowspace(W) vectors are w_i^T
            Wr = (Si @ Q[:, :r]).T
            P = Wr.T @ np.linalg.pinv(Wr.T)
            U_, s_, Vt = np.linalg.svd(W); rs = Vt[:r].T
            check(f"rowspace{trial}", np.linalg.norm(rs - P@rs) < 1e-3)
    else:
        print("optimizer did not reach value", trial, res.fun, val)

# 2. collapse threshold (c), edge m_1 = tau exactly, slightly below
for trial in range(20):
    n = int(rng.integers(1, 5)); d = int(rng.integers(1, n+1)); S = spd(n, 5); D = spd(n, 5)
    mu = 1.0; Si = isqrt(S); m1 = np.linalg.eigvalsh(Si@D@Si)[0]
    for factor, expect_zero in [(1.0, True), (1-1e-3, True), (1.5, False)]:
        al = 2*m1/mu*factor  # tau = m1*factor
        res = numopt(S, D, d, mu, al, 4)
        if expect_zero:
            check(f"collapse{trial}_{factor}", res.fun >= -1e-9 and (factor == 1.0 or np.linalg.norm(res.x) < 1e-2))
        else:
            check(f"nocollapse{trial}", res.fun < 0)
# exact edge with mpmath: 1D, m = tau: f(c)=c m - mu/2 log(1+al c) >0 for c>0
mp.mp.dps = 150
mu_, al_ = mp.mpf(1), mp.mpf(3); m_ = mu_*al_/2
check("edge_mp", all(c*m_ - mu_/2*mp.log(1+al_*c) > 0 for c in [mp.mpf(10)**-k for k in range(1, 30)]))

# 3. (d) m_1 = 0: singular D -> loss -> -inf
n, d = 4, 2; S = spd(n); B = rng.standard_normal((n, 3)); D = B@B.T
w0 = sl.null_space(D)[:, 0]
vals = [L(np.vstack([t*w0, np.zeros((d-1, n))]), S, D, 1.0, 1.0) for t in [1, 1e3, 1e6, 1e9]]
check("diverge", vals[-1] < vals[0] - 20 and all(np.diff(vals) < 0))

# 4. repeated eigenvalues m_i (no gap): value still right; numeric
for trial in range(10):
    n = 5; d = 3; S = spd(n, 5); Si = isqrt(S); Q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    mm = np.array([0.3, 0.3, 0.3, 0.8, 2.0]); Mm = Q@np.diag(mm)@Q.T
    Sh = np.linalg.inv(Si); D = Sh@Mm@Sh
    mu, al = 1.0, 4.0
    m, Q2, Si2, v, val, Wst, r, tau = theory(S, D, d, mu, al)
    res = numopt(S, D, d, mu, al, 4)
    check(f"repeat{trial}", abs(res.fun - val) < 1e-7)

# 5. (f) additive noise model, via sampling-free algebra and Monte Carlo D
for trial in range(20):
    n = int(rng.integers(1, 6)); d = int(rng.integers(1, n+1))
    A = rng.standard_normal((n, int(rng.integers(0, n+1)) or 1)); Ssig = A@A.T * rng.uniform(0, 3)
    N = spd(n, 5); Sig = Ssig + N; D = 2*N
    mu = float(rng.uniform(0.2, 3)); al = float(rng.uniform(0.2, 5))
    m, Q, Si, v, val, Wst, r, tau = theory(Sig, D, d, mu, al)
    rho = np.sort(np.linalg.eigvalsh(Si@Ssig@Si))[::-1]
    check(f"f_m{trial}", np.allclose(m, 2*(1-rho), atol=1e-9))
    check(f"f_v{trial}", np.allclose(v, np.maximum(0, mu/(4*(1-rho[:d])) - 1/al), atol=1e-8))
    check(f"f_collapse{trial}", (r == 0) == (rho[0] <= 1 - mu*al/4))
    # canonical correlations of x,x': Cov(x,x')=Ssig
    cc = np.sort(np.linalg.svd(Si@Ssig@Si, compute_uv=False))[::-1]
    check(f"f_cca{trial}", np.allclose(cc, rho, atol=1e-9))
    # isotropic case
    s2 = float(rng.uniform(0.1, 2)); Sig = Ssig + s2*np.eye(n)
    m, Q, Si, v, val, Wst, r, tau = theory(Sig, 2*s2*np.eye(n), d, mu, al)
    t, V = np.linalg.eigh(Sig); t = t[::-1]; V = V[:, ::-1]
    check(f"f_iso_v{trial}", np.allclose(v, np.maximum(0, mu*t[:d]/(4*s2) - 1/al), atol=1e-8))
    check(f"f_iso_r{trial}", r == int(np.sum(t[:d] > 4*s2/(mu*al))))
    if r >= 1 and (r == n or t[r-1] > t[r] + 1e-6):
        rs = np.linalg.svd(Wst)[2][:r].T; P = V[:, :r]@V[:, :r].T
        check(f"f_iso_rs{trial}", np.linalg.norm(rs - P@rs) < 1e-6)

# Monte Carlo check that D = 2N for the model (non-Gaussian e)
n = 3; Nn = spd(n, 3); Lc = np.linalg.cholesky(Nn); K = 400000
s = rng.standard_normal((K, n)); e = (rng.laplace(size=(K, n))/np.sqrt(2))@Lc.T; e2 = (rng.uniform(-np.sqrt(3), np.sqrt(3), (K, n)))@Lc.T
x, x2 = s+e, s+e2; Dhat = (x-x2).T@(x-x2)/K
check("mc_D", np.linalg.norm(Dhat-2*Nn) < 0.05*np.linalg.norm(2*Nn))

# 6. large dims, value vs W* & random perturbations never go below
n, d = 60, 40; S = spd(n, 100); B = rng.standard_normal((n, n)); D = B@B.T/n
mu, al = 2.0, 1.5
m, Q, Si, v, val, Wst, r, tau = theory(S, D, d, mu, al)
check("large_attain", abs(L(Wst, S, D, mu, al)-val) < 1e-6*(1+abs(val)))
check("large_perturb", min(L(Wst + 1e-3*rng.standard_normal(Wst.shape), S, D, mu, al) for _ in range(50)) >= val - 1e-9)
print("r large =", r)
print(f"tests run: {tests}; failures: {len(fails)}", fails)
