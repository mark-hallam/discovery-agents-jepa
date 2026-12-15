# Independent attack on m03/R1, written from SETTING+STATEMENT only.
import numpy as np, mpmath as mp, sympy as sp
from scipy.optimize import minimize
rng = np.random.default_rng(12345)
tests = 0; fails = []
def rec(name, ok, info=""):
    global tests; tests += 1
    if not ok: fails.append((name, info)); print("FAIL", name, info)

def stiefel(d, n):
    q, _ = np.linalg.qr(rng.standard_normal((n, d))); return q.T

def random_valid_K(n, kind):
    # K = E[x' x^T] for a jointly realisable whitened pair: need ||K||_2 <= 1
    if kind == "gauss":
        A = rng.standard_normal((n, n)); return A / np.linalg.norm(A, 2) * rng.uniform(0, 1)
    if kind == "orth":  # x' = Q x exactly
        q, _ = np.linalg.qr(rng.standard_normal((n, n))); return q
    if kind == "antisym":  # S = 0 edge case: x' = Q x with Q rotation by 90deg blocks
        Q = np.zeros((n, n))
        for i in range(0, n - 1, 2): Q[i, i+1] = 1; Q[i+1, i] = -1
        return Q
    if kind == "zero": return np.zeros((n, n))
    if kind == "degenerate_eig":  # S with +rho and -rho both attained
        Q = np.diag([1.0, -1.0] + [0.3] * (n - 2)); return Q

def exact_loss(W, P, K):
    d = W.shape[0]
    # E||PWx - Wx'||^2 = tr(PWW^TP^T) - 2 tr(P W E[x x'^T] W^T) + tr(W W^T)
    return np.trace(P @ W @ W.T @ P.T) - 2 * np.trace(P @ W @ K.T @ W.T) + np.trace(W @ W.T)

# (A) reduction identity, exact formula and Monte Carlo with a genuine joint law
for n in [1, 2, 3, 5, 9, 20]:
    for kind in ["gauss", "orth", "antisym", "zero", "degenerate_eig"]:
        if kind == "degenerate_eig" and n < 2: continue
        K = random_valid_K(n, kind)
        for d in sorted({1, max(1, n // 2), n}):
            W = stiefel(d, n); P = rng.standard_normal((d, d)) * 2
            lhs = exact_loss(W, P, K)
            M = W @ K @ W.T
            rhs = np.linalg.norm(P - M) ** 2 + d - np.linalg.norm(M) ** 2
            rec(f"A n={n} {kind} d={d}", abs(lhs - rhs) < 1e-9 * max(1, abs(lhs)), (lhs, rhs))
            # uniqueness: perturb P
            rec(f"A-uniq n={n}", exact_loss(W, M + 1e-3 * rng.standard_normal((d, d)), K) > exact_loss(W, M, K))
# Monte Carlo realisation: x ~ N(0,I), x' = K x + sqrt(I-KK^T) eps (non-Gaussian eps too)
from scipy.linalg import sqrtm
n, d = 4, 2; K = random_valid_K(n, "gauss"); B = np.real(sqrtm(np.eye(n) - K @ K.T))
N = 400000; x = rng.choice([-1., 1.], size=(N, n)); e = rng.standard_t(5, size=(N, n)) / np.sqrt(5/3)
xp = x @ K.T + e @ B.T
W = stiefel(d, n); P = rng.standard_normal((d, d))
mc = np.mean(np.sum((x @ W.T @ P.T - xp @ W.T) ** 2, 1)); M = W @ K @ W.T
rec("A-MonteCarlo", abs(mc - (np.linalg.norm(P - M)**2 + d - np.linalg.norm(M)**2)) < 0.05, mc)

# (B) d = 1: global min over sphere by many restarts vs 1 - rho(S)^2; minimiser structure
def min_d1(K, restarts=60):
    n = K.shape[0]; best = (9, None)
    f = lambda w: 1 - ((w @ K @ w) / (w @ w)) ** 2
    for _ in range(restarts):
        r = minimize(f, rng.standard_normal(n), method="BFGS", options={"gtol": 1e-12})
        if r.fun < best[0]: best = (r.fun, r.x / np.linalg.norm(r.x))
    return best
for n in [1, 2, 3, 6, 10]:
    for kind in ["gauss", "orth", "antisym", "zero", "degenerate_eig"]:
        if kind == "degenerate_eig" and n < 2: continue
        K = random_valid_K(n, kind); S = (K + K.T) / 2; ev, V = np.linalg.eigh(S); rho = max(abs(ev))
        val, w = min_d1(K)
        rec(f"B min n={n} {kind}", abs(val - (1 - rho ** 2)) < 1e-8, (val, 1 - rho**2))
        lam = w @ S @ w
        rec(f"B eigvec n={n} {kind}", np.linalg.norm(S @ w - lam * w) < 1e-5 and abs(abs(lam) - rho) < 1e-6, lam)
        # converse: every unit eigvec at |lam|=rho, p=lam, attains the min (incl. -rho side)
        for i in range(n):
            if abs(abs(ev[i]) - rho) < 1e-12:
                v = V[:, i]; rec(f"B conv n={n}", abs(exact_loss(v[None], np.array([[ev[i]]]), K) - (1 - rho**2)) < 1e-10)

# (C) delay line, high precision
mp.mp.dps = 50
def J(n): M = np.zeros((n, n)); M[np.arange(n-1), np.arange(1, n)] = 1; return M
for n in list(range(2, 16)) + [40, 101]:
    K = J(n); S = (K + K.T) / 2; ev, V = np.linalg.eigh(S); rho = max(abs(ev)); th = np.pi / (n + 1)
    rec(f"C1 val n={n}", abs((1 - rho**2) - np.sin(th)**2) < 1e-12)
    h = np.sqrt(2/(n+1)) * np.sin(np.arange(1, n+1) * th); ht = (-1) ** np.arange(n) * h
    rec(f"C1 h n={n}", np.linalg.norm(S @ h - np.cos(th) * h) < 1e-12 and abs(np.linalg.norm(h) - 1) < 1e-12)
    rec(f"C1 ht n={n}", np.linalg.norm(S @ ht + np.cos(th) * ht) < 1e-12)
    mult = sum(abs(abs(ev) - rho) < 1e-9)  # four minimisers iff the two extreme eigenvalues are simple
    rec(f"C1 count n={n}", mult == 2, mult)
    rec(f"C1 loss h n={n}", abs(exact_loss(h[None], np.array([[np.cos(th)]]), K) - np.sin(th)**2) < 1e-12)
    rec(f"C2 n={n}", abs(h[-1]**2 - 2/(n+1)*np.sin(th)**2) < 1e-14 and h[-1]**2 > 0)
    # C3: constrained w_n = 0, brute numeric over R^{n-1}
    if n - 1 >= 1:
        Kc = K[:n-1, :n-1]; val, _ = min_d1(Kc, 30)
        rec(f"C3 n={n}", abs(val - np.sin(np.pi / n)**2) < 1e-8, (val, np.sin(np.pi/n)**2))
    nn = mp.mpf(n)
    lhs = mp.sin(mp.pi/nn)**2 - mp.sin(mp.pi/(nn+1))**2
    rhs = mp.sin(mp.pi/(nn*(nn+1))) * mp.sin((2*nn+1)*mp.pi/(nn*(nn+1)))
    rec(f"C3 identity n={n}", abs(lhs - rhs) < mp.mpf(10)**-45 and lhs > 0, (lhs, rhs))
# C3 also: Monte-Carlo with fair coins for n=3 at the optimum and a noise-erasing encoder
for n in [2, 3]:
    N = 400000; s = rng.choice([-1., 1.], size=(N, n+1)); x, xp = s[:, :n], s[:, 1:]
    th = np.pi/(n+1); h = np.sqrt(2/(n+1))*np.sin(np.arange(1, n+1)*th)
    mc = np.mean((np.cos(th) * x @ h - xp @ h)**2); rec(f"C MC n={n}", abs(mc - np.sin(th)**2) < 0.01, mc)
# n=2 exact sympy: all minimisers
w1, w2 = sp.symbols('w1 w2', real=True)
f = 1 - (w1*w2)**2  # w^T J w = w1 w2 for n=2, min over p
sols = sp.solve([w1**2 + w2**2 - 1, sp.diff(f - sp.Symbol('m')*(w1**2+w2**2-1), w1), sp.diff(f - sp.Symbol('m')*(w1**2+w2**2-1), w2)], [w1, w2, sp.Symbol('m')], dict=True)
mins = [s for s in sols if sp.nsimplify(f.subs(s)) == sp.Rational(3, 4)]
print("n=2 minimisers (sympy):", [(s[w1], s[w2]) for s in mins])
rec("C3 n=2 statement 'optimum is w=+-(1,1)/sqrt2' complete?", len(mins) == 2, f"{len(mins)} minimisers: includes +-(1,-1)/sqrt2 with p=-1/2")
rec("C3 n=2 erasing loss 1", abs(min_d1(np.zeros((1, 1)), 3)[0] - 1) < 1e-12)
# C4
n = 5; N = 100000; s = rng.choice([-1., 1.], size=(N, n+1)); x, xp = s[:, :n], s[:, 1:]
rec("C4", np.mean((x[:, 1] - xp[:, 0])**2) == 0)
print("tests", tests, "fails", len(fails)); [print(" ", f) for f in fails]
