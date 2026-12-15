#!/usr/bin/env python3
"""Referee refF follow-up tests for the objections (run: python3 -I followup.py)."""
import math
import numpy as np
import sympy as sp
from scipy.optimize import minimize

rng = np.random.default_rng(7)

# ---- O1: were the two 'B' failures in attack.py (n=9, orthogonal K) counterexamples
#          or local minima of my optimiser?  Claim under test: min = 1 - rho(S)^2.
print("O1: orthogonal K, n odd (rho(S)=1, claimed min loss 0)")
worst_below = 0.0
for trial in range(200):
    n = 9
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    S = (Q + Q.T) / 2
    ev, V = np.linalg.eigh(S)
    rho = np.max(np.abs(ev))
    i = int(np.argmax(np.abs(ev)))
    w = V[:, i]; p = ev[i]
    Sig = np.block([[np.eye(n), Q.T], [Q, np.eye(n)]])
    m = np.concatenate([p * w, -w]); L_claimed = float(m @ Sig @ m)
    # 20000 random unit w with their optimal p: nothing may go below the claim
    Wr = rng.standard_normal((20000, n)); Wr /= np.linalg.norm(Wr, axis=1, keepdims=True)
    q = np.einsum("ij,jk,ik->i", Wr, Q, Wr)
    worst_below = min(worst_below, float(np.min(1 - q ** 2) - (1 - rho ** 2)))
    assert abs(L_claimed - (1 - rho ** 2)) < 1e-12
    # the other-sign extreme eigenvalue is a strict LOCAL minimum of the loss when |.| < rho
j = int(np.argmin(ev)) if ev[i] > 0 else int(np.argmax(ev))
print("   min over 200x20000 random w of (loss - claimed min):", worst_below, "(>=0 means no counterexample)")
print("   last instance: rho =", rho, " opposite extreme eigenvalue =", ev[j],
      " -> local-min loss", 1 - ev[j] ** 2, "(explains attack.py's two optimiser misses)")

# ---- O2: Consequence sentence has no restriction to d=1.  For d = n-1 the complement of the
#          row space is one unit vector u and  min_P L = (n-1) - ||Pi J Pi||_F^2 = f(u) with
#          f(u) = 2 - u_1^2 - u_n^2 - (u^T S u)^2  (derived by the referee; verified below).
#          The noise-erasing encoder is u = e_n, f = 1.  Is min f < 1 for every n?
print("O2: d = n-1 on the delay line: min loss vs loss 1 of the noise-erasing encoder")
def J(n):
    A = np.zeros((n, n)); A[np.arange(n - 1), np.arange(1, n)] = 1; return A
def f_direct(u):
    n = len(u); Pi = np.eye(n) - np.outer(u, u)
    return (n - 1) - np.linalg.norm(Pi @ J(n) @ Pi, "fro") ** 2
def f_formula(u):
    return 2 - u[0] ** 2 - u[-1] ** 2 - float(u[:-1] @ u[1:]) ** 2
for n in [3, 5, 9]:
    u = rng.standard_normal(n); u /= np.linalg.norm(u)
    assert abs(f_direct(u) - f_formula(u)) < 1e-12
ties = []
for n in list(range(3, 31)) + [40]:
    best = np.inf
    for _ in range(60):
        r = minimize(lambda v: f_formula(v / np.linalg.norm(v)), rng.standard_normal(n), method="BFGS",
                     options={"gtol": 1e-12})
        best = min(best, r.fun)
    if n <= 12 or n in (20, 30, 40, 60):
        print(f"   n={n:3d} d={n-1:3d}: min loss {best:.10f}  (erasing encoder: 1)")
    if best > 1 - 1e-9:
        ties.append(n)
print("   n with no strict gap found (would falsify the Consequence at d=n-1):", ties)
# exact n=3, d=2: u=(a,1/2,a), a^2=3/8 gives 7/8
a = sp.sqrt(sp.Rational(3, 8)); u = [a, sp.Rational(1, 2), a]
val = sp.simplify(2 - u[0] ** 2 - u[2] ** 2 - (u[0] * u[1] + u[1] * u[2]) ** 2)
print("   exact n=3,d=2 loss at u=(sqrt(3/8),1/2,sqrt(3/8)):", val)

# ---- O3: n=2 sentence 'the optimum is w = +-(1,1)/sqrt2' versus (C1) 'exactly four minimisers'
w = sp.Matrix([1, -1]) / sp.sqrt(2); Jm = sp.Matrix([[0, 1], [0, 0]]); p = -sp.Rational(1, 2)
print("O3: n=2 loss at w=(1,-1)/sqrt2, p=-1/2:", sp.simplify(p ** 2 - 2 * p * (w.T * Jm * w)[0] + 1),
      " (equals 3/4, so the n=2 sentence omits two of the four minimisers of C1)")

# ---- O4: attainment in C3 (not in Coq): explicit erased encoder reaching sin^2(pi/n)
for n in range(2, 12):
    if n == 2:
        wv = np.array([1.0, 0.0]); pv = 0.0
    else:
        wv = np.append(np.sqrt(2 / n) * np.sin(np.arange(1, n) * math.pi / n), 0.0); pv = math.cos(math.pi / n)
    L = pv ** 2 - 2 * pv * float(wv[:-1] @ wv[1:]) + 1
    assert abs(np.linalg.norm(wv) - 1) < 1e-12 and abs(L - math.sin(math.pi / n) ** 2) < 1e-12
print("O4: C3 bound sin^2(pi/n) attained by the padded half-sine window for n=2..11: OK")
