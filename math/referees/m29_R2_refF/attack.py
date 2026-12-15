#!/usr/bin/env python3
"""Referee refF attack on m29/R2, written from SETTING+STATEMENT only (before reading the proof).
Run: python3 -I attack.py
"""
import itertools, math, sys
import numpy as np
from scipy import integrate, optimize
import mpmath as mp

rng = np.random.default_rng(20261215)
SP = math.sqrt(math.pi)
S2P = math.sqrt(2 * math.pi)
tests = 0
fails = []

def note_fail(tag, detail):
    fails.append((tag, detail))
    print("  !!! FAIL", tag, detail)

def cN(N):
    return SP * ((N - 1) * math.sqrt(2) - N / 2)

# ---------- independent primitives ----------
def EP_direct(y):
    """EP_N by brute-force numerical quadrature of the definition (no algebra)."""
    y = np.asarray(y, float); N = len(y)
    def f(t):
        phi = np.mean(np.exp(1j * t * y))
        return N * abs(phi - math.exp(-t * t / 2)) ** 2 * math.exp(-t * t / 2)
    v, _ = integrate.quad(f, -13, 13, limit=400, epsabs=1e-13, epsrel=1e-13)
    return v

def T_claim(N, atoms, p):
    """closed form (a), first line, for a discrete Y."""
    a = np.asarray(atoms, float); p = np.asarray(p, float)
    Ev = np.sum(p[:, None] * p[None, :] * np.exp(-(a[:, None] - a[None, :]) ** 2 / 2))
    Ey = np.sum(p * np.exp(-a ** 2 / 4))
    return S2P * (1 + (N - 1) * Ev) - 2 * N * SP * Ey + N * math.sqrt(2 * math.pi / 3)

def S_pop_direct(atoms, p):
    a = np.asarray(atoms, float); p = np.asarray(p, float)
    def f(t):
        psi = np.sum(p * np.exp(1j * t * a))
        return abs(psi - math.exp(-t * t / 2)) ** 2 * math.exp(-t * t / 2)
    v, _ = integrate.quad(f, -13, 13, limit=400, epsabs=1e-13, epsrel=1e-13)
    return v

def F_gap(N, atoms, p):
    """(T_N(Y) - T_N(0) + c_N Var Y)/sqrt(pi), cancellation-safe (expm1)."""
    a = np.asarray(atoms, float); p = np.asarray(p, float)
    d = a[:, None] - a[None, :]
    A = np.sum(p[:, None] * p[None, :] * np.expm1(-d ** 2 / 2))
    B = np.sum(p * np.expm1(-a ** 2 / 4))
    var = 0.5 * np.sum(p[:, None] * p[None, :] * d ** 2)
    return math.sqrt(2) * (N - 1) * A - 2 * N * B + ((N - 1) * math.sqrt(2) - N / 2) * var, var

# ================= (a) closed form =================
print("== (a) closed form vs brute-force expectation of quadrature of the definition ==")
worst = 0.0
for N in (1, 2, 3, 4):
    for rep in range(3):
        K = int(rng.integers(1, 4))
        atoms = rng.normal(0, rng.choice([0.3, 1.5, 4.0]), K)
        p = rng.dirichlet(np.ones(K))
        exp_direct = 0.0
        for idx in itertools.product(range(K), repeat=N):
            w = np.prod(p[list(idx)])
            exp_direct += w * EP_direct(atoms[list(idx)])
        tc = T_claim(N, atoms, p)
        # second line of (a)
        d = atoms[:, None] - atoms[None, :]
        Ev = np.sum(p[:, None] * p[None, :] * np.exp(-d ** 2 / 2))
        t2 = N * S_pop_direct(atoms, p) + S2P * (1 - Ev)
        err = max(abs(exp_direct - tc), abs(t2 - tc))
        worst = max(worst, err); tests += 2
        if err > 1e-8:
            note_fail("(a)", (N, atoms, p, exp_direct, tc, t2))
print("  worst abs error over discrete instances:", worst)
# T_N(0)
for N in (1, 2, 7, 1000):
    tests += 1
    v = T_claim(N, [0.0], [1.0]); w = N * S2P * (1 - math.sqrt(2) + 1 / math.sqrt(3))
    if abs(v - w) > 1e-9 * N: note_fail("(a) T_N(0)", (N, v, w))
    tests += 1
    if N <= 7 and abs(EP_direct(np.zeros(N)) - w) > 1e-8: note_fail("(a) T_N(0) direct", N)
# Gaussian Y: Monte Carlo over batches with direct per-batch closed kernel sums, vs formula
def EP_kernel(Y):  # Y: (B,N)
    N = Y.shape[1]
    d = Y[:, :, None] - Y[:, None, :]
    return S2P / N * np.exp(-d ** 2 / 2).sum((1, 2)) - 2 * SP * np.exp(-Y ** 2 / 4).sum(1) + N * math.sqrt(2 * math.pi / 3)
for (N, mu, s) in [(2, 0.0, 1.0), (3, 0.7, 0.5), (5, -1.0, 2.0)]:
    # check kernel form against direct quadrature once
    yb = rng.normal(mu, s, N); tests += 1
    if abs(EP_kernel(yb[None])[0] - EP_direct(yb)) > 1e-8: note_fail("(a) kernel", (N, yb))
    Y = rng.normal(mu, s, (400000, N))
    mc = EP_kernel(Y); m, se = mc.mean(), mc.std() / math.sqrt(len(mc))
    Ev = 1 / math.sqrt(1 + 2 * s * s)
    Ey = math.exp(-mu ** 2 / (4 + 2 * s * s)) / math.sqrt(1 + s * s / 2)
    tc = S2P * (1 + (N - 1) * Ev) - 2 * N * SP * Ey + N * math.sqrt(2 * math.pi / 3)
    tests += 1
    print(f"  Gaussian N={N} mu={mu} s={s}: MC {m:.5f} +- {se:.5f}  formula {tc:.5f}")
    if abs(m - tc) > 5 * se: note_fail("(a) gaussian MC", (N, mu, s, m, tc))

# ================= (b) batch size 1 =================
print("== (b) N=1 ==")
minb = np.inf
for rep in range(2000):
    K = int(rng.integers(1, 6))
    atoms = rng.normal(0, 10 ** rng.uniform(-4, 2), K) + rng.normal(0, 10 ** rng.uniform(-4, 1))
    p = rng.dirichlet(np.ones(K))
    lhs = -2 * np.sum(p * np.expm1(-atoms ** 2 / 4)) * SP
    direct = T_claim(1, atoms, p) - T_claim(1, [0.0], [1.0])
    tests += 1
    if abs(lhs - direct) > 1e-9 or lhs <= 0: note_fail("(b)", (atoms, p, lhs, direct))
    minb = min(minb, lhs)
print("  min T_1(Y)-T_1(0) over nonzero Y:", minb)
# literal edge of the 'iff' in (b): z = 0 a.s. but z' != 0  (x=0, x'=+-1, W=1, b=0, lam=1/2, d=1)
lam = 0.5
T10 = T_claim(1, [0.0], [1.0])
loss = (1 - lam) * 1.0 + lam * T10      # E|z-z'|^2 = 1, T_1(<u,z>) = T_1(0)
tests += 1
print(f"  edge: z=0 a.s., z'=+-1, lam=1/2: loss={loss:.6f} vs lam*T_1(0)={lam*T10:.6f} "
      f"-> equality {'HOLDS' if abs(loss-lam*T10)<1e-12 else 'FAILS although z=0 a.s.'}")
B_IFF_EDGE = abs(loss - lam * T10) > 1e-12

# ================= (c) lower bound, N>=2 =================
print("== (c) search for T_N(Y) < T_N(0) - c_N Var(Y) ==")
def params_to_dist(theta, K):
    a = theta[:K]; lg = theta[K:]
    p = np.exp(lg - lg.max()); p /= p.sum()
    return a, p
def obj(theta, K, N):
    a, p = params_to_dist(theta, K)
    F, var = F_gap(N, a, p)
    if var < 1e-12: return 1.0
    return F / (var * min(1.0, var))      # claim => this is >= 0; scale-normalised
gmin = {}
for N in (2, 3, 4, 10, 1000, 10 ** 6):
    best = (np.inf, None)
    for K in (2, 3, 4, 6):
        for rep in range(60 if N == 2 else 15):
            th0 = np.concatenate([rng.normal(0, 10 ** rng.uniform(-2, 1), K) + rng.normal(0, rng.choice([0, 0.5, 3])),
                                  rng.normal(0, 2, K)])
            v0 = obj(th0, K, N); tests += 1
            if v0 < -1e-9: note_fail("(c) random", (N, K, th0, v0))
            res = optimize.minimize(obj, th0, args=(K, N), method="Nelder-Mead",
                                    options=dict(maxiter=1500, xatol=1e-9, fatol=1e-13))
            tests += 1
            if res.fun < best[0]: best = (res.fun, (K, res.x))
            if res.fun < -1e-9: note_fail("(c) optimised", (N, K, res.x, res.fun))
    gmin[N] = best[0]
    a, p = params_to_dist(best[1][1], best[1][0])
    print(f"  N={N}: min normalised gap F/(sqrt(pi) Var min(1,Var)) = {best[0]:.6f} at atoms {np.round(a,4)} p {np.round(p,4)}")
# dense grid on two-point laws  Y in {0 w.p. p, c w.p. 1-p} shifted by m  (N=2 is the tightest N)
gridmin = np.inf
for p in np.concatenate([np.linspace(0.001, 0.999, 81), [1e-6, 1 - 1e-6]]):
    for c in 10 ** np.linspace(-3, 1.5, 61):
        for m in np.concatenate([[0.0, -c / 2, -c * (1 - p)], np.linspace(-3, 3, 13)]):
            F, var = F_gap(2, [m, m + c], [p, 1 - p]); tests += 1
            gridmin = min(gridmin, F / (var * min(1, var)))
            if F < -1e-15 * max(1, var): note_fail("(c) two-point grid", (p, c, m, F))
print("  two-point grid N=2: min normalised gap", gridmin)
# continuous families, N=2, Gaussian/uniform/Laplace with mean shift (closed forms / quadrature)
contmin = np.inf
for s in 10 ** np.linspace(-3, 2, 41):
    for mu in (0.0, 0.3, 1.0, 5.0):
        for N in (2, 3, 50):
            # Gaussian N(mu,s^2)
            A = math.expm1(-0.5 * math.log1p(2 * s * s))
            B = math.exp(-mu ** 2 / (4 + 2 * s * s)) / math.sqrt(1 + s * s / 2) - 1
            F = math.sqrt(2) * (N - 1) * A - 2 * N * B + ((N - 1) * math.sqrt(2) - N / 2) * s * s
            tests += 1; contmin = min(contmin, F / (s * s * min(1, s * s)))
            if F < -1e-13 * max(1, s * s): note_fail("(c) gaussian", (N, mu, s, F))
            # uniform on [mu-h, mu+h], h = s*sqrt(3): V triangular on [-2h,2h]
            h = s * math.sqrt(3)
            Av, _ = integrate.quad(lambda v: (2 * h - v) / (2 * h * h) * math.expm1(-v * v / 2), 0, 2 * h, epsabs=1e-15, epsrel=1e-13)
            Bv, _ = integrate.quad(lambda y: math.expm1(-y * y / 4) / (2 * h), mu - h, mu + h, epsabs=1e-15, epsrel=1e-13)
            F = math.sqrt(2) * (N - 1) * Av - 2 * N * Bv + ((N - 1) * math.sqrt(2) - N / 2) * s * s
            tests += 1; contmin = min(contmin, F / (s * s * min(1, s * s)))
            if F < -1e-9 * max(1, s * s) * min(1, s * s): note_fail("(c) uniform", (N, mu, s, F))
print("  Gaussian/uniform families: min normalised gap", contmin)
# equality only at Y=0: constants m != 0 and tiny-variance laws, in 60-digit arithmetic
mp.mp.dps = 60
def F_mp(N, atoms, p):
    a = [mp.mpf(x) for x in atoms]; p = [mp.mpf(x) for x in p]
    A = sum(pi * pj * mp.expm1(-(ai - aj) ** 2 / 2) for ai, pi in zip(a, p) for aj, pj in zip(a, p))
    B = sum(pi * mp.expm1(-ai ** 2 / 4) for ai, pi in zip(a, p))
    mean = sum(pi * ai for ai, pi in zip(a, p)); var = sum(pi * (ai - mean) ** 2 for ai, pi in zip(a, p))
    return mp.sqrt(2) * (N - 1) * A - 2 * N * B + ((N - 1) * mp.sqrt(2) - mp.mpf(N) / 2) * var, var
for N in (2, 3, 10 ** 6):
    for atoms, p in [(["1e-8"], [1]), (["1e-12", "-1e-12"], [0.5, 0.5]), (["0", "1e-6"], ["0.999999", "0.000001"]),
                     (["3", "3.000001"], [0.5, 0.5]), (["-1e-10", "0", "2e-10"], [0.25, 0.5, 0.25])]:
        F, var = F_mp(N, atoms, p); tests += 1
        if not F > 0: note_fail("(c) equality-case", (N, atoms, p, F))
print("  strict positivity at tiny / constant nonzero Y (60 digits): ok" if not any(t == "(c) equality-case" for t, _ in fails) else "  see fails")
# sharpness, incl. N=1, and a finite-variance / infinite-4th-moment law (Student t3, via characteristic function)
print("  sharpness (T_N(eps Y)-T_N(0))/eps^2 -> -c_N Var(Y):")
for N in (1, 2, 5):
    atoms = ["-1.3", "0.2", "2.1"]; pr = ["0.5", "0.3", "0.2"]
    a = [mp.mpf(x) for x in atoms]; pp = [mp.mpf(x) for x in pr]
    mean = sum(x * y for x, y in zip(a, pp)); a = [x - mean for x in a]
    var = sum(y * x ** 2 for x, y in zip(a, pp))
    target = -mp.sqrt(mp.pi) * ((N - 1) * mp.sqrt(2) - mp.mpf(N) / 2) * var
    for eps in ("1e-2", "1e-5", "1e-10"):
        e = mp.mpf(eps)
        A = sum(pi * pj * mp.expm1(-(e * (ai - aj)) ** 2 / 2) for ai, pi in zip(a, pp) for aj, pj in zip(a, pp))
        B = sum(pi * mp.expm1(-(e * ai) ** 2 / 4) for ai, pi in zip(a, pp))
        val = mp.sqrt(mp.pi) * (mp.sqrt(2) * (N - 1) * A - 2 * N * B) / e ** 2
        tests += 1
        if eps == "1e-10" and abs(val - target) > mp.mpf("1e-15"): note_fail("(c) sharp", (N, val, target))
    print(f"    N={N} discrete: eps=1e-10 value {mp.nstr(val,12)} target {mp.nstr(target,12)}")
mp.mp.dps = 30
psi = lambda t: mp.exp(-mp.sqrt(3) * abs(t)) * (1 + mp.sqrt(3) * abs(t))   # cf of Student t, 3 d.o.f., Var = 3
for N in (2, 5):
    target = -mp.sqrt(mp.pi) * ((N - 1) * mp.sqrt(2) - mp.mpf(N) / 2) * 3
    vals = []
    for eps in ("1e-1", "1e-2", "1e-3", "1e-4"):
        e = mp.mpf(eps)
        # E exp(-e^2 V^2/2) - 1 = int (|psi(e t)|^2 - 1) phi(t) dt ;  E exp(-e^2 Y^2/4) - 1 = int (psi(e t) - 1) gamma(t) dt
        A = 2 * mp.quad(lambda t: (psi(e * t) ** 2 - 1) * mp.npdf(t), [0, 1, 5, 12])
        B = 2 * mp.quad(lambda t: (psi(e * t) - 1) * mp.exp(-t * t) / mp.sqrt(mp.pi), [0, 1, 4, 9])
        vals.append(mp.sqrt(mp.pi) * (mp.sqrt(2) * (N - 1) * A - 2 * N * B) / e ** 2)
    tests += 1
    print(f"    N={N} Student-t3: eps=1e-1..1e-4 ->", [mp.nstr(v, 8) for v in vals], "target", mp.nstr(target, 8))
    if abs(vals[-1] - target) > 5e-3 * abs(target): note_fail("(c) sharp t3", (N, vals, target))

# ================= (d) dichotomy =================
print("== (d) affine LeJEPA ==")
def sphere_nodes(d):
    if d == 1:
        return np.array([[1.0], [-1.0]]), np.array([0.5, 0.5])
    if d == 2:
        th = 2 * np.pi * np.arange(720) / 720
        return np.stack([np.cos(th), np.sin(th)], 1), np.full(720, 1 / 720)
    if d == 3:
        xg, wg = np.polynomial.legendre.leggauss(48)
        ph = 2 * np.pi * np.arange(96) / 96
        U, Wt = [], []
        for x, w in zip(xg, wg):
            r = math.sqrt(1 - x * x)
            for f in ph:
                U.append([r * math.cos(f), r * math.sin(f), x]); Wt.append(w / 2 / 96)
        return np.array(U), np.array(Wt)
    raise ValueError
NODES = {d: sphere_nodes(d) for d in (1, 2, 3)}
for d in (1, 2, 3):   # sanity: E uu^T = I/d
    U, w = NODES[d]; tests += 1
    if np.abs((U * w[:, None]).T @ U - np.eye(d) / d).max() > 1e-12: note_fail("quadrature", d)

def dL(W, b, X, Xp, p, lam, N):
    """L_N(W,b) - L_N(0,0) for discrete joint law {(X_k, Xp_k), p_k}; cancellation-safe."""
    d = W.shape[0]; U, w = NODES[d]
    Z = X @ W.T + b
    pred = np.sum(p * np.sum(((X - Xp) @ W.T) ** 2, 1))
    Y = Z @ U.T                                  # (K, n_u)
    D = Y[:, None, :] - Y[None, :, :]
    A = np.einsum("k,l,klu->u", p, p, np.expm1(-D ** 2 / 2))
    B = np.einsum("k,ku->u", p, np.expm1(-Y ** 2 / 4))
    dT = SP * (math.sqrt(2) * (N - 1) * A - 2 * N * B)
    return (1 - lam) * pred + lam * np.sum(w * dT)

def make_instance(n, K, kind):
    X = rng.normal(0, 1, (K, n)) * 10 ** rng.uniform(-1, 0.5) + rng.normal(0, rng.choice([0, 1.0]), n)
    if kind == "generic":
        Xp = X + rng.normal(0, 10 ** rng.uniform(-1, 0.5), (K, n))
    elif kind == "different_marginal":
        Xp = rng.normal(2, 1, (K, n))
    elif kind == "D_singular":     # x - x' supported on a line
        Xp = X + np.outer(rng.normal(0, 1, K), rng.normal(0, 1, n))
    elif kind == "Sigma_singular":
        X = np.outer(rng.normal(0, 1, K), rng.normal(0, 1, n)) + rng.normal(0, 1, n)
        Xp = X + rng.normal(0, 0.5, (K, n))
    elif kind == "x_equals_xp":
        Xp = X.copy()
    p = rng.dirichlet(np.ones(K))
    mean = p @ X
    Sigma = (X - mean).T @ ((X - mean) * p[:, None])
    Dm = (X - Xp).T @ ((X - Xp) * p[:, None])
    return X, Xp, p, mean, Sigma, Dm

n_border = 0; viol_ineq = 0; min_slack = np.inf; n_psd = n_npsd = 0; worst_psd = np.inf; WORST = None; desc_fail = 0
for trial in range(240):
    d = int(rng.choice([1, 2, 3])); n = int(rng.choice([1, 2, 3])); K = int(rng.integers(2, 7))
    N = int(rng.choice([2, 3, 8, 64]))
    kind = rng.choice(["generic", "different_marginal", "D_singular", "Sigma_singular", "x_equals_xp"])
    X, Xp, p, mean, Sigma, Dm = make_instance(n, K, kind)
    lam = float(rng.choice([0.0, 1.0, rng.uniform(0, 1), 10 ** rng.uniform(-4, -0.5)]))
    c = cN(N)
    # sometimes sit exactly at / just beside the threshold when Sigma is PD
    ev = np.linalg.eigvalsh(Sigma)
    lam_star = None
    if ev.min() > 1e-8:
        Lc = np.linalg.cholesky(Sigma); Li = np.linalg.inv(Lc)
        mu1 = np.linalg.eigvalsh(Li @ Dm @ Li.T).min()
        lam_star = d * mu1 / (c + d * mu1)
        r = rng.integers(0, 4)
        if r == 0: lam = min(1.0, max(0.0, lam_star))   # mu1 can round to -1e-16 when D is singular; keep lam in [0,1]
        elif r == 1: lam = min(1.0, lam_star + 0.02 * (1 - lam_star) + 1e-3)
        elif r == 2: lam = max(0.0, lam_star * 0.98)
    M = (1 - lam) * Dm - lam * c / d * Sigma
    em, Vm = np.linalg.eigh(M)
    # scale of the two competing terms (not of M itself: at lam = lam* exactly M has a zero eigenvalue
    # up to rounding, and a relative tolerance on |eig(M)| would misclassify -1e-16 as 'negative')
    scaleM = max(np.abs((1 - lam) * Dm).max(), np.abs(lam * c / d * Sigma).max(), 1e-12)
    # classify only when the sign of the smallest eigenvalue is resolved in float; borderline cases
    # (|eig| <= 1e-9 * scale, e.g. lam exactly at lam*) are tested only for the inequality; the exact
    # threshold is tested separately in high precision below.
    borderline = abs(em.min()) <= 1e-9 * scaleM
    psd = em.min() > 1e-9 * scaleM
    # threshold formula vs PSD of M_N
    if lam_star is not None:
        tests += 1
        strict_in = lam < lam_star - 1e-9; strict_out = lam > lam_star + 1e-9
        if (strict_in and em.min() < -1e-9 * scaleM) or (strict_out and em.min() > -1e-12 * scaleM):
            note_fail("(d) threshold", (trial, lam, lam_star, em))
    # inequality L - L0 >= tr(W M W^T) at random (W,b), all scales
    for rep in range(12):
        sc = 10 ** rng.uniform(-3, 1.5)
        W = rng.normal(0, sc, (d, n)); b = rng.normal(0, sc * rng.choice([0, 1, 5]), d)
        if rep == 0: b = -W @ mean
        if rep == 1: W = np.zeros((d, n))
        val = dL(W, b, X, Xp, p, lam, N); rhs = np.trace(W @ M @ W.T); tests += 1
        slack = val - rhs
        tol = 1e-9 * (1 + abs(val) + abs(rhs))
        min_slack = min(min_slack, slack / (1 + abs(val) + abs(rhs)))
        if slack < -tol:
            viol_ineq += 1; note_fail("(d) inequality", (trial, kind, d, n, N, lam, val, rhs))
    if borderline:
        n_border += 1
    elif psd:
        n_psd += 1
        # try hard to get below L(0,0)
        def f(th):
            W = th[:d * n].reshape(d, n); b = th[d * n:]
            return dL(W, b, X, Xp, p, lam, N)
        for rep in range(3):
            th0 = rng.normal(0, 10 ** rng.uniform(-2, 0.5), d * n + d)
            res = optimize.minimize(f, th0, method="Nelder-Mead", options=dict(maxiter=600, xatol=1e-10, fatol=1e-16))
            tests += 1
            if res.fun < worst_psd:
                worst_psd = res.fun; WORST = (res.x.copy(), d, n, X, Xp, p, lam, N)
            if res.fun < -1e-10: note_fail("(d) PSD but L<L0", (trial, kind, lam, res.fun, res.x))
    else:
        n_npsd += 1
        # claimed: (0,0) is not even a local min. Exhibit descent along W = eps a v^T, b = -W mean.
        v = Vm[:, 0]; a = np.zeros(d); a[0] = 1.0
        ok = False
        for eps in (1e-1, 1e-2, 1e-3, 1e-4):
            W = eps * np.outer(a, v) / max(1.0, np.sqrt(v @ Sigma @ v) + np.sqrt(v @ Dm @ v))
            val = dL(W, -W @ mean, X, Xp, p, lam, N)
            if val < 0: ok = True
        tests += 1
        if not ok:
            desc_fail += 1; note_fail("(d) not-PSD but no descent found", (trial, kind, d, n, N, lam, em))
print(f"  instances: {n_psd} with M_N PSD, {n_npsd} with M_N not PSD, {n_border} borderline (inequality only)")
print(f"  inequality violations: {viol_ineq}; min relative slack {min_slack:.3e}")
print(f"  PSD case: lowest L-L0 reached by optimiser: {worst_psd:.3e} (claim: >= 0)")
print(f"  non-PSD case: instances where no descent direction was found: {desc_fail}")
# re-evaluate the most negative PSD-case value in 40-digit arithmetic (is it rounding?)
mp.mp.dps = 40
th, d_, n_, X_, Xp_, p_, lam_, N_ = WORST
W_ = th[:d_ * n_].reshape(d_, n_); b_ = th[d_ * n_:]
U_, w_ = NODES[d_]
def mpv(a): return [mp.mpf(float(t)) for t in a]
Z_ = X_ @ W_.T + b_
pred = sum(mp.mpf(float(pk)) * sum(mp.mpf(float(t)) ** 2 for t in r) for pk, r in zip(p_, (X_ - Xp_) @ W_.T))
reg = mp.mpf(0)
for ui, wi in zip(U_, w_):
    y = [sum(mp.mpf(float(a)) * mp.mpf(float(c)) for a, c in zip(zr, ui)) for zr in Z_]
    P = mpv(p_)
    A = sum(P[k] * P[l] * mp.expm1(-(y[k] - y[l]) ** 2 / 2) for k in range(len(y)) for l in range(len(y)))
    B = sum(P[k] * mp.expm1(-y[k] ** 2 / 4) for k in range(len(y)))
    reg += mp.mpf(float(wi)) * mp.sqrt(mp.pi) * (mp.sqrt(2) * (N_ - 1) * A - 2 * N_ * B)
val_mp = (1 - mp.mpf(lam_)) * pred + mp.mpf(lam_) * reg
print("  most negative PSD-case value, float:", worst_psd, " 40-digit (same W,b, rounded inputs):", mp.nstr(val_mp, 6))
tests += 1
if val_mp < 0: note_fail("(d) PSD but L<L0 (high precision)", val_mp)

# explicit edge cases for (d)
print("  edges:")
# lam=1, Sigma != 0 -> not PSD -> descent ; lam=1, Sigma=0 (x constant) -> PSD -> global min
X = np.array([[0.7], [0.7]]); Xp = np.array([[0.1], [1.9]]); p = np.array([0.5, 0.5])
vals = [dL(np.array([[w]]), np.array([b]), X, Xp, p, 1.0, 2) for w in (-3, -0.1, 0.01, 2) for b in (-2, 0, 0.5)]
tests += 1; print("    lam=1, x constant (Sigma=0): min L-L0 on grid =", min(vals))
if min(vals) < -1e-13: note_fail("(d) edge Sigma=0", vals)
# exactly at threshold, d=n=1, N=2, x=+-1, x-x'=+-s  => Sigma=1, D=s^2
s2 = 0.37; c2 = cN(2); lam_st = s2 / (c2 + s2)
X = np.array([[1.0], [-1.0], [1.0], [-1.0]]); sgn = np.array([1, 1, -1, -1.0]) * math.sqrt(s2)
Xp = X - sgn[:, None]; p = np.full(4, 0.25)
grid = [dL(np.array([[w]]), np.array([b]), X, Xp, p, lam_st, 2) for w in 10 ** np.linspace(-4, 1, 60) for b in (0, 1e-3, 0.3)]
tests += 1; print(f"    at lam*={lam_st:.6f} (d=n=1,N=2): min L-L0 on grid = {min(grid):.3e}")
if min(grid) < -1e-14: note_fail("(d) at threshold", min(grid))
mp.mp.dps = 50
def dL_mp(w, lam):   # d=n=1, N=2, the instance above, b=0, in 50 digits
    w = mp.mpf(w); lam = mp.mpf(lam)
    A = mp.mpf(1) / 2 * mp.expm1(-(2 * w) ** 2 / 2); B = mp.expm1(-w ** 2 / 4)
    return (1 - lam) * mp.mpf(s2) * w ** 2 + lam * mp.sqrt(mp.pi) * (mp.sqrt(2) * A - 4 * B)
for delta in ("1e-6", "1e-12"):
    lam_hi = mp.mpf(lam_st) + mp.mpf(delta); w = mp.sqrt(mp.mpf(delta)) / 10
    tests += 2
    up = dL_mp(w, lam_hi); at = dL_mp(w, mp.mpf(s2) / (mp.sqrt(mp.pi) * (mp.sqrt(2) - 1) + mp.mpf(s2)))
    print(f"    lam*+{delta}: L-L0 at w={mp.nstr(w,3)} is {mp.nstr(up,5)} (claim <0 possible);  at lam* exactly: {mp.nstr(at,5)} (claim >=0)")
    if not up < 0: note_fail("(d) just above threshold no descent", (delta, up))
    if not at >= 0: note_fail("(d) at threshold negative", (delta, at))

print()
print("TOTAL tests:", tests)
print("FAILS:", len(fails))
for t, dd in fails[:20]:
    print("  ", t, dd)
print("(b) literal-iff edge (z=0 a.s., z'!=0, lam<1 => equality fails):", B_IFF_EDGE)
