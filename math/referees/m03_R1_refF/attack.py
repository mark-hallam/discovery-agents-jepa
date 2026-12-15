#!/usr/bin/env python3
"""Referee refF attack on m03/R1, written from SETTING + STATEMENT only
(before reading the proof or the author's check script).

Run:  python3 -I attack.py
Every test tries to FALSIFY a stated claim. A failure prints COUNTEREXAMPLE.
"""
import itertools, math, sys
import numpy as np
import mpmath as mp
import sympy as sp
from scipy.optimize import minimize

rng = np.random.default_rng(20261215)
TESTS = 0
FAILS = []


def check(ok, name, detail=""):
    global TESTS
    TESTS += 1
    if not ok:
        FAILS.append((name, detail))
        print("COUNTEREXAMPLE / FAIL:", name, detail)


# ---------------------------------------------------------------- helpers
def random_K(n, kind):
    """K = E[x' x^T] for some joint law with E xx^T = E x'x'^T = I.
    Admissible iff [[I,K^T],[K,I]] is PSD iff ||K||_2 <= 1."""
    if kind == "generic":
        A = rng.standard_normal((n, n))
        return A / np.linalg.norm(A, 2) * rng.uniform(0, 1)
    if kind == "boundary":  # ||K|| = 1 exactly (orthogonal K: deterministic future)
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        return Q
    if kind == "skew":  # S = 0
        A = rng.standard_normal((n, n)); A = A - A.T
        return A / max(np.linalg.norm(A, 2), 1e-300) * rng.uniform(0, 1)
    if kind == "sym":
        A = rng.standard_normal((n, n)); A = A + A.T
        return A / np.linalg.norm(A, 2) * rng.uniform(0, 1)
    if kind == "pm":  # +rho and -rho both eigenvalues of S, plus skew part
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        lam = rng.uniform(-0.3, 0.3, n); lam[0] = 0.6
        if n > 1: lam[1] = -0.6
        S = Q @ np.diag(lam) @ Q.T
        A = rng.standard_normal((n, n)); A = A - A.T
        G = A / max(np.linalg.norm(A, 2), 1e-300) * 0.3 if n > 1 else 0 * A
        return S + G
    if kind == "repeated":  # top eigenvalue of S has multiplicity 2
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        lam = rng.uniform(-0.2, 0.2, n); lam[0] = 0.7
        if n > 1: lam[1] = 0.7
        return Q @ np.diag(lam) @ Q.T
    if kind == "zero":
        return np.zeros((n, n))
    if kind == "identity":
        return np.eye(n)
    if kind == "minus_identity":
        return -np.eye(n)
    raise ValueError(kind)


def stiefel(d, n):
    Q, _ = np.linalg.qr(rng.standard_normal((n, d)))
    return Q.T  # d x n, W W^T = I_d


def loss_from_joint(W, P, K):
    """L = E||P W x - W x'||^2 from the joint second-moment matrix of (x, x'),
    with no algebraic simplification (independent of formula (A))."""
    n = K.shape[0]
    Sig = np.block([[np.eye(n), K.T], [K, np.eye(n)]])  # E[(x;x')(x;x')^T]
    M = np.hstack([P @ W, -W])
    return float(np.trace(M @ Sig @ M.T))


def shift(n):
    J = np.zeros((n, n))
    for i in range(n - 1):
        J[i, i + 1] = 1.0
    return J


# ---------------------------------------------------------------- 0. setting sanity
def test_setting():
    # K = E[x' x^T] for the delay line by exact enumeration of fair coins.
    for n in range(2, 8):
        K = np.zeros((n, n)); Cx = np.zeros((n, n)); Cxp = np.zeros((n, n))
        for s in itertools.product([-1.0, 1.0], repeat=n + 1):
            s = np.array(s); x, xp = s[:n], s[1:]
            K += np.outer(xp, x); Cx += np.outer(x, x); Cxp += np.outer(xp, xp)
        K /= 2 ** (n + 1); Cx /= 2 ** (n + 1); Cxp /= 2 ** (n + 1)
        check(np.array_equal(K, shift(n)), "setting K=J", f"n={n}")
        check(np.array_equal(Cx, np.eye(n)) and np.array_equal(Cxp, np.eye(n)), "setting whitened", f"n={n}")
        # {v : K^T v = 0} = span(e_n)
        ns = sp.Matrix(shift(n).T.astype(int)).nullspace()
        ok = len(ns) == 1 and all(ns[0][i] == 0 for i in range(n - 1)) and ns[0][n - 1] != 0
        check(ok, "setting null(K^T)=span(e_n)", f"n={n}")


# ---------------------------------------------------------------- A
def test_A():
    kinds = ["generic", "boundary", "skew", "sym", "pm", "repeated", "zero", "identity", "minus_identity"]
    worst = 0.0
    for n in [1, 2, 3, 5, 8, 17, 40]:
        for d in sorted({1, 2, max(1, n // 2), n - 1, n} & set(range(1, n + 1))):
            for kind in kinds:
                K = random_K(n, kind)
                W = stiefel(d, n)
                for scale in [0.0, 1.0, 30.0]:
                    P = scale * rng.standard_normal((d, d))
                    lhs = loss_from_joint(W, P, K)
                    M = W @ K @ W.T
                    rhs = np.linalg.norm(P - M, "fro") ** 2 + d - np.linalg.norm(M, "fro") ** 2
                    err = abs(lhs - rhs) / (1 + abs(lhs))
                    worst = max(worst, err)
                    check(err < 1e-10, "A identity", f"n={n} d={d} kind={kind} err={err}")
                # min over P and uniqueness: numerical minimiser must be W K W^T
                if n <= 8:
                    f = lambda p: loss_from_joint(W, p.reshape(d, d), K)
                    r = minimize(f, rng.standard_normal(d * d), method="BFGS", options={"gtol": 1e-11})
                    check(abs(r.fun - (d - np.linalg.norm(M, "fro") ** 2)) < 1e-7, "A min value", f"n={n} d={d} {kind}")
                    check(np.linalg.norm(r.x.reshape(d, d) - M) < 1e-4, "A argmin unique", f"n={n} d={d} {kind}")
                # transposition trap: is it W K W^T or W K^T W^T ?  (only matters for d>=2, K nonsym)
    print(f"[A] worst relative identity error {worst:.2e}")
    # Monte Carlo with a genuinely non-Gaussian, nonlinear-dependence pair (delay line, skewed source)
    n, d, N = 6, 3, 400000
    vals = np.array([-1 / math.sqrt(2), math.sqrt(2)]); probs = np.array([2 / 3, 1 / 3])  # mean 0 var 1, skewed
    s = rng.choice(vals, size=(N, n + 1), p=probs)
    x, xp = s[:, :n], s[:, 1:]
    W = stiefel(d, n); P = rng.standard_normal((d, d))
    mc = np.mean(np.sum((x @ W.T @ P.T - xp @ W.T) ** 2, axis=1))
    M = W @ shift(n) @ W.T
    th = np.linalg.norm(P - M, "fro") ** 2 + d - np.linalg.norm(M, "fro") ** 2
    check(abs(mc - th) < 0.05, "A Monte Carlo skewed delay line", f"mc={mc} th={th}")
    print(f"[A] Monte Carlo (skewed source, n=6,d=3): {mc:.4f} vs formula {th:.4f}")
    # d = n on delay line: 'loss exactly 1 for every feasible W'
    for n in [2, 3, 7]:
        W = stiefel(n, n); M = W @ shift(n) @ W.T
        check(abs(n - np.linalg.norm(M, "fro") ** 2 - 1) < 1e-10, "d=n loss 1", f"n={n}")


# ---------------------------------------------------------------- B
def sphere_min(K, starts=40):
    """Brute-force global min of 1-d loss over |w|=1, p in R (direct, via joint moments)."""
    n = K.shape[0]
    best = (np.inf, None, None)
    Sig = np.block([[np.eye(n), K.T], [K, np.eye(n)]])  # joint second moments of (x, x')
    def f(v):
        w = v[:n] / np.linalg.norm(v[:n]); p = v[n]
        m = np.concatenate([p * w, -w])       # p w^T x - w^T x'
        return float(m @ Sig @ m)
    for _ in range(starts):
        r = minimize(f, rng.standard_normal(n + 1), method="BFGS", options={"gtol": 1e-12})
        if r.fun < best[0]:
            best = (r.fun, r.x[:n] / np.linalg.norm(r.x[:n]), r.x[n])
    return best


def test_B():
    kinds = ["generic", "boundary", "skew", "sym", "pm", "repeated", "zero", "identity", "minus_identity"]
    for n in [1, 2, 3, 4, 6, 9]:
        for kind in kinds:
            for rep in range(2):
                K = random_K(n, kind)
                S = (K + K.T) / 2
                ev, V = np.linalg.eigh(S)
                rho = np.max(np.abs(ev))
                val, w, p = sphere_min(K, starts=10 if n <= 4 else 6)
                check(abs(val - (1 - rho ** 2)) < 1e-7, "B min value", f"n={n} {kind} got={val} claim={1-rho**2}")
                check(val >= 1 - rho ** 2 - 1e-9, "B lower bound", f"n={n} {kind}")
                # found minimiser must be an eigenvector with |lambda|=rho, p = lambda  (skip when rho ~ 0)
                if rho > 1e-3:
                    lam = float(w @ S @ w)
                    resid = np.linalg.norm(S @ w - lam * w)
                    check(resid < 2e-3 and abs(abs(lam) - rho) < 1e-6 and abs(p - lam) < 1e-4,
                          "B minimiser characterisation", f"n={n} {kind} resid={resid} lam={lam} rho={rho} p={p}")
                # every claimed minimiser attains the value
                for i in range(n):
                    if abs(abs(ev[i]) - rho) < 1e-12:
                        l = loss_from_joint(V[:, i][None, :], np.array([[ev[i]]]), K)
                        check(abs(l - (1 - rho ** 2)) < 1e-10, "B claimed minimiser attains", f"n={n} {kind}")
                        # wrong sign of p is NOT a minimiser unless rho = 0
                        l2 = loss_from_joint(V[:, i][None, :], np.array([[-ev[i]]]), K)
                        check(l2 > 1 - rho ** 2 + 1e-12 or rho < 1e-7, "B p=-lambda not minimiser", f"n={n} {kind}")
                # 'pm' case: a mixture of the +rho and -rho eigenvectors is an |.|-extremal-looking
                # candidate that the statement excludes; verify it is indeed NOT a minimiser.
                if kind == "pm" and n > 1:
                    ip, im = np.argmax(ev), np.argmin(ev)
                    wmix = (V[:, ip] + V[:, im]) / math.sqrt(2)
                    q = float(wmix @ K @ wmix)
                    l = loss_from_joint(wmix[None, :], np.array([[q]]), K)
                    check(l > 1 - rho ** 2 + 1e-6, "B +/- mixture excluded", f"n={n} l={l}")
                # 'repeated' case: every unit vector of the top eigenspace must be a minimiser
                if kind == "repeated" and n > 1:
                    idx = [i for i in range(n) if abs(ev[i] - ev.max()) < 1e-9]
                    c = rng.standard_normal(len(idx)); wv = V[:, idx] @ (c / np.linalg.norm(c))
                    l = loss_from_joint(wv[None, :], np.array([[ev.max()]]), K)
                    check(abs(l - (1 - rho ** 2)) < 1e-10, "B repeated eigenspace all minimisers", f"n={n}")
                # depends only on symmetric part: add a skew perturbation keeping ||K||<=1 irrelevant for formula
                A = rng.standard_normal((n, n)); A = 0.05 * (A - A.T)
                v1 = min(loss_from_joint(V[:, i][None, :], np.array([[ev[i]]]), K + A) for i in range(n))
                v0 = min(loss_from_joint(V[:, i][None, :], np.array([[ev[i]]]), K) for i in range(n))
                check(abs(v1 - v0) < 1e-10, "B symmetric part only", f"n={n} {kind}")
    # exact degenerate cases
    # skew K (planar rotation by 90deg): S=0, claim min loss 1, minimisers = all w with p=0.
    K = np.array([[0.0, -1.0], [1.0, 0.0]])
    for t in np.linspace(0, math.pi, 13):
        w = np.array([math.cos(t), math.sin(t)])
        check(abs(loss_from_joint(w[None, :], np.array([[0.0]]), K) - 1) < 1e-14, "B skew all w minimise")
        check(loss_from_joint(w[None, :], np.array([[0.3]]), K) > 1, "B skew p!=0 worse")


# ---------------------------------------------------------------- C (high precision + exact)
def test_C_mp():
    mp.mp.dps = 60
    tol = mp.mpf(10) ** (-45)
    for n in list(range(2, 41)) + [64, 100]:
        th = mp.pi / (n + 1)
        S = mp.zeros(n, n)
        for i in range(n - 1):
            S[i, i + 1] = mp.mpf(1) / 2; S[i + 1, i] = mp.mpf(1) / 2
        E, Q = mp.eigsy(S)
        ev = [E[i] for i in range(n)]
        rho = max(abs(e) for e in ev)
        # C1 value
        check(abs((1 - rho ** 2) - mp.sin(th) ** 2) < tol, "C1 value", f"n={n}")
        # exactly four minimisers <=> +rho and -rho are both eigenvalues and each simple
        tops = [i for i in range(n) if abs(abs(ev[i]) - rho) < mp.mpf(10) ** (-30)]
        check(len(tops) == 2 and ev[tops[0]] * ev[tops[1]] < 0, "C1 exactly four minimisers", f"n={n} count={len(tops)}")
        # gap to next eigenvalue is macroscopic (not a numerical artefact)
        others = [abs(ev[i]) for i in range(n) if i not in tops]
        if others:
            check(rho - max(others) > mp.mpf(10) ** (-6), "C1 spectral gap", f"n={n}")
        h = [mp.sqrt(mp.mpf(2) / (n + 1)) * mp.sin((i + 1) * th) for i in range(n)]
        ht = [(-1) ** i * h[i] for i in range(n)]
        check(abs(sum(a * a for a in h) - 1) < tol, "C1 |h|=1", f"n={n}")
        for vec, lam in [(h, mp.cos(th)), (ht, -mp.cos(th))]:
            v = mp.matrix(vec)
            r = S * v - lam * v
            check(mp.norm(r) < tol, "C1 h eigenvector", f"n={n}")
            # direct loss with K=J (not S):  L = p^2 - 2 p w^T J w + 1
            wJw = sum(vec[i] * vec[i + 1] for i in range(n - 1))
            L = lam ** 2 - 2 * lam * wJw + 1
            check(abs(L - mp.sin(th) ** 2) < tol, "C1 loss at claimed minimiser", f"n={n}")
        # eigenvectors returned by solver agree with +-h, +-h~
        for i in tops:
            q = [Q[j, i] for j in range(n)]
            target = h if ev[i] > 0 else ht
            dot = abs(sum(a * b for a, b in zip(q, target)))
            check(abs(dot - 1) < tol, "C1 minimiser is +-h / +-h~", f"n={n}")
        # C2
        check(abs(h[n - 1] ** 2 - (mp.mpf(2) / (n + 1)) * mp.sin(th) ** 2) < tol and h[n - 1] ** 2 > 0, "C2 weight", f"n={n}")
        check(abs(ht[n - 1] ** 2 - h[n - 1] ** 2) < tol, "C2 weight h~", f"n={n}")
        # C3: w_n = 0 -> principal (n-1)x(n-1) block
        if n - 1 >= 2:
            S1 = S[:n - 1, :n - 1]
            E1, _ = mp.eigsy(S1)
            rho1 = max(abs(E1[i]) for i in range(n - 1))
        else:
            rho1 = mp.mpf(0)
        c3 = 1 - rho1 ** 2
        check(abs(c3 - mp.sin(mp.pi / n) ** 2) < tol, "C3 value", f"n={n}")
        gap = mp.sin(mp.pi / n) ** 2 - mp.sin(th) ** 2
        rhs = mp.sin(mp.pi / (n * (n + 1))) * mp.sin((2 * n + 1) * mp.pi / (n * (n + 1)))
        check(abs(gap - rhs) < tol and gap > 0, "C3 identity and positivity", f"n={n} gap={gap}")
    # very large n: positivity of the gap and the identity only (closed forms)
    for n in [10 ** 3, 10 ** 6, 10 ** 12]:
        th = mp.pi / (n + 1)
        gap = mp.sin(mp.pi / n) ** 2 - mp.sin(th) ** 2
        rhs = mp.sin(mp.pi / (mp.mpf(n) * (n + 1))) * mp.sin((2 * n + 1) * mp.pi / (mp.mpf(n) * (n + 1)))
        check(gap > 0 and abs(gap - rhs) < mp.mpf(10) ** (-50), "C3 large n", f"n={n}")


def test_C_exact_small():
    # n = 2 exact claims
    w = sp.Matrix([1, 1]) / sp.sqrt(2)
    J = sp.Matrix([[0, 1], [0, 0]])
    p = sp.Rational(1, 2)
    L = sp.simplify(p ** 2 - 2 * p * (w.T * J * w)[0] + 1)
    check(L == sp.Rational(3, 4), "n=2 loss 3/4", str(L))
    check(sp.simplify(w[1] ** 2) == sp.Rational(1, 2), "n=2 half weight on noise")
    check(sp.simplify(sp.sin(sp.pi / 3) ** 2) == sp.Rational(3, 4), "n=2 sin^2(pi/3)")
    # n=2: the statement's n=2 sentence lists only +-(1,1)/sqrt2; (C1) says four minimisers.
    w2 = sp.Matrix([1, -1]) / sp.sqrt(2)
    L2 = sp.simplify(sp.Rational(1, 4) + 2 * sp.Rational(1, 2) * (w2.T * J * w2)[0] + 1)  # p=-1/2
    check(L2 == sp.Rational(3, 4), "n=2 second pair also optimal (as C1 says)", str(L2))
    # n=2 noise-erasing: w = +-e1, loss = p^2 + 1 >= 1
    pp = sp.symbols("p", real=True)
    w3 = sp.Matrix([1, 0])
    L3 = sp.expand(pp ** 2 - 2 * pp * (w3.T * J * w3)[0] + 1)
    check(L3 == pp ** 2 + 1, "n=2 erasing loss = 1 + p^2")
    # exact characteristic polynomial roots for n = 2..7: eigenvalues of S are cos(k pi/(n+1))
    lam = sp.symbols("lam")
    for n in range(2, 8):
        S = sp.zeros(n, n)
        for i in range(n - 1):
            S[i, i + 1] = sp.Rational(1, 2); S[i + 1, i] = sp.Rational(1, 2)
        cp = S.charpoly(lam).as_expr()
        ok = all(abs(sp.N(cp.subs(lam, sp.cos(k * sp.pi / (n + 1))), 60)) < 1e-50 for k in range(1, n + 1))
        check(ok, "exact spectrum of S", f"n={n}")
        # eigenvalues distinct -> simple extremes
        check(sp.discriminant(cp, lam) != 0, "S has simple spectrum", f"n={n}")


def test_C_enumeration():
    """Exact expectation over actual source laws (no covariance algebra):
    fair coins and a skewed 2-point law; compare min over a fine global search."""
    laws = {
        "fair": ([-1.0, 1.0], [0.5, 0.5]),
        "skew": ([-1 / math.sqrt(2), math.sqrt(2)], [2 / 3, 1 / 3]),
        "3pt": ([-math.sqrt(2), 0.0, math.sqrt(2)], [0.25, 0.5, 0.25]),
    }
    for name, (vals, probs) in laws.items():
        m = sum(v * q for v, q in zip(vals, probs)); var = sum(v * v * q for v, q in zip(vals, probs))
        check(abs(m) < 1e-12 and abs(var - 1) < 1e-12, "law normalised", name)
        for n in [2, 3, 4, 5]:
            outs = list(itertools.product(range(len(vals)), repeat=n + 1))
            Sx = np.array([[vals[i] for i in o] for o in outs])
            pr = np.array([np.prod([probs[i] for i in o]) for o in outs])
            x, xp = Sx[:, :n], Sx[:, 1:]
            def L(v):
                w = v[:n] / np.linalg.norm(v[:n]); p = v[n]
                return float(np.sum(pr * (p * (x @ w) - xp @ w) ** 2))
            best = min((minimize(L, rng.standard_normal(n + 1), method="BFGS", options={"gtol": 1e-12}) for _ in range(10)),
                       key=lambda r: r.fun)
            th = math.pi / (n + 1)
            check(abs(best.fun - math.sin(th) ** 2) < 1e-8, "C1 by exact enumeration", f"{name} n={n} got={best.fun}")
            w = best.x[:n] / np.linalg.norm(best.x[:n])
            check(abs(w[-1] ** 2 - 2 / (n + 1) * math.sin(th) ** 2) < 1e-5, "C2 by enumeration", f"{name} n={n} wn2={w[-1]**2}")
            check(abs(abs(best.x[n]) - math.cos(th)) < 1e-5, "C1 p by enumeration", f"{name} n={n}")
            # C3: w_n = 0
            def Lc(v):
                w = np.append(v[:n - 1] / np.linalg.norm(v[:n - 1]), 0.0); p = v[n - 1]
                return float(np.sum(pr * (p * (x @ w) - xp @ w) ** 2))
            bc = min((minimize(Lc, rng.standard_normal(n), method="BFGS", options={"gtol": 1e-12}) for _ in range(10)),
                     key=lambda r: r.fun)
            check(abs(bc.fun - math.sin(math.pi / n) ** 2) < 1e-8, "C3 by exact enumeration", f"{name} n={n} got={bc.fun}")
            # C4
            a = np.zeros(n); a[1] = 1; b = np.zeros(n); b[0] = 1
            check(float(np.sum(pr * (1.0 * (x @ a) - xp @ b) ** 2)) == 0.0, "C4 zero loss", f"{name} n={n}")
            # distinct minimiser count: collect distinct (w,p) among restarts that reach the min
            found = set()
            for _ in range(24):
                r = minimize(L, rng.standard_normal(n + 1), method="BFGS", options={"gtol": 1e-12})
                if r.fun < math.sin(th) ** 2 + 1e-9:
                    ww = r.x[:n] / np.linalg.norm(r.x[:n])
                    found.add((tuple(np.round(ww, 4)), round(float(r.x[n]), 4)))
            check(len(found) <= 4, "C1 at most four minimisers found", f"{name} n={n} found={len(found)}")
            if len(found) < 4:
                print(f"   (note: only {len(found)} of 4 minimisers hit by random restarts, {name} n={n})")


# ---------------------------------------------------------------- scope probe: 'Consequence' for d >= 2
def stiefel_max(J, d, constrain_last=False, starts=40):
    """max ||W J W^T||_F^2 over W W^T = I_d (optionally W e_n = 0)."""
    n = J.shape[0]
    m = n - 1 if constrain_last else n
    best = -np.inf; bestW = None
    def f(v):
        A = v.reshape(m, d)
        Q, _ = np.linalg.qr(A)
        W = Q.T
        if constrain_last:
            W = np.hstack([W, np.zeros((d, 1))])
        return -np.linalg.norm(W @ J @ W.T, "fro") ** 2
    for _ in range(starts):
        r = minimize(f, rng.standard_normal(m * d), method="BFGS", options={"gtol": 1e-10})
        if -r.fun > best:
            best = -r.fun
            Q, _ = np.linalg.qr(r.x.reshape(m, d)); bestW = Q.T
    return best, bestW


def probe_consequence():
    """The 'Consequence' sentence carries no restriction to d = 1.  Is 'any encoder
    that discards e_n is strictly suboptimal' true on D_n for 2 <= d < n ?
    Compare min loss d - max||WJW^T||^2 with and without the constraint W e_n = 0."""
    print("[probe] delay line, d>=2: unconstrained min loss vs noise-erasing (W e_n=0) min loss")
    hits = []
    for n in range(3, 8):
        J = shift(n)
        for d in range(2, n):
            u, _ = stiefel_max(J, d, False, starts=12)
            c, _ = stiefel_max(J, d, True, starts=12)
            lu, lc = d - u, d - c
            tie = abs(lu - lc) < 1e-7
            print(f"   n={n} d={d}: unconstrained {lu:.8f}   erasing {lc:.8f}   {'TIE -> erasing encoder is optimal' if tie else 'strict gap'}")
            if tie:
                hits.append((n, d, lu))
    return hits


if __name__ == "__main__":
    test_setting(); print("[setting] done, tests so far", TESTS)
    test_A(); print("[A] done, tests so far", TESTS)
    test_B(); print("[B] done, tests so far", TESTS)
    test_C_mp(); print("[C mp] done, tests so far", TESTS)
    test_C_exact_small(); print("[C exact] done, tests so far", TESTS)
    test_C_enumeration(); print("[C enumeration] done, tests so far", TESTS)
    hits = probe_consequence()
    print("TOTAL TESTS", TESTS, "FAILS", len(FAILS))
    for f in FAILS[:40]:
        print("  FAIL", f)
    print("d>=2 ties (erasing encoder optimal):", hits)
