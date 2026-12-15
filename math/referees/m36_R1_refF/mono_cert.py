#!/usr/bin/env python3
"""Referee refF: rigorous (interval-arithmetic + exact rational) certificate that
F is strictly increasing on [0,1], independent of the author's proof.

Write F(s) = sqrt(2 pi) H(s^2),
  H(x) = (1+exp(1-3/(3-2x)))/(2 sqrt(3-2x)) - 2 exp(1/2-3/(2(3-x)))/sqrt(3-x) + 1/sqrt(3).
(Uses -2x/(3-2x) = 1-3/(3-2x) and -x/(2(3-x)) = 1/2-3/(2(3-x)).)

Step 1 (exact rationals): sqrt(3) H(x) = sum_k h_k x^k with h_0=h_1=h_2=h_3=0, h_4=35/3888.
Step 2 (interval Taylor arithmetic): H''''(x) > 0 for all x in [0,1].
Then H''' > 0, H'' > 0, H' > 0 on (0,1] by integrating from 0, so F'(s) = 2 s sqrt(2pi) H'(s^2) > 0 on (0,1].
"""
from fractions import Fraction as Fr
import mpmath as mp
from mpmath import iv

# ---------- Step 1: exact series of sqrt(3) H ----------
K = 8
def ser_mul(a, b):
    c = [Fr(0)] * (K + 1)
    for i, x in enumerate(a):
        if x == 0: continue
        for j, y in enumerate(b):
            if i + j <= K: c[i + j] += x * y
    return c
def ser_exp0(g):  # g_0 = 0
    assert g[0] == 0
    e = [Fr(1)] + [Fr(0)] * K
    for n in range(1, K + 1):
        e[n] = sum(k * g[k] * e[n - k] for k in range(1, n + 1)) / n
    return e
def binom_series(r, p):  # (1 - r x)^p
    c = [Fr(1)]
    for n in range(1, K + 1):
        c.append(c[-1] * (p - (n - 1)) / n * (-r))
    return c
# sqrt(3) H = (1+exp(g1))/2 * (1-2x/3)^(-1/2) - 2 exp(g2) (1-x/3)^(-1/2) + 1
g1 = [Fr(0)] + [-(Fr(2, 3)) ** n for n in range(1, K + 1)]            # -2x/(3-2x) = -sum_{n>=1} (2x/3)^n
g2 = [Fr(0)] + [-Fr(1, 2) * Fr(1, 3) ** n for n in range(1, K + 1)]   # -x/(2(3-x)) = -(1/2) sum (x/3)^n
e1 = ser_exp0(g1); e2 = ser_exp0(g2)
t1 = ser_mul([(Fr(1) + e1[0]) / 2] + [c / 2 for c in e1[1:]], binom_series(Fr(2, 3), Fr(-1, 2)))
t2 = ser_mul(e2, binom_series(Fr(1, 3), Fr(-1, 2)))
h = [t1[k] - 2 * t2[k] + (1 if k == 0 else 0) for k in range(K + 1)]
print("exact coefficients h_0..h_6 of sqrt(3)*H(x):", [str(c) for c in h[:7]])
assert h[0] == h[1] == h[2] == h[3] == 0
assert h[4] == Fr(35, 3888)
print("STEP 1 OK: H(0)=H'(0)=H''(0)=H'''(0)=0 exactly and h_4 = 35/3888, so F(s)/s^8 -> (35/3888) sqrt(2pi/3)")

# ---------- Step 2: interval Taylor arithmetic for H'''' on [0,1] ----------
iv.dps = 30
N = 4  # order
def s_mul(a, b):
    return [sum((a[i] * b[n - i] for i in range(n + 1)), iv.mpf(0)) for n in range(N + 1)]
def s_pow(u, p):  # u_0 > 0
    w = [u[0] ** p] + [iv.mpf(0)] * N   # interval ** real
    for n in range(1, N + 1):
        acc = iv.mpf(0)
        for k in range(1, n + 1):
            acc += (p * k - (n - k)) * u[k] * w[n - k]
        w[n] = acc / (n * u[0])
    return w
def s_exp(g):
    e = [iv.exp(g[0])] + [iv.mpf(0)] * N
    for n in range(1, N + 1):
        acc = iv.mpf(0)
        for k in range(1, n + 1):
            acc += k * g[k] * e[n - k]
        e[n] = acc / n
    return e
def lin(c0, c1):
    return [c0, iv.mpf(c1)] + [iv.mpf(0)] * (N - 1)
def H4_enclosure(X):
    u = lin(3 - 2 * X, -2)      # 3 - 2x
    v = lin(3 - X, -1)          # 3 - x
    half = iv.mpf(1) / 2
    uinv = s_pow(u, iv.mpf(-1)); vinv = s_pow(v, iv.mpf(-1))
    g1 = [-3 * c for c in uinv]; g1[0] = 1 + g1[0]
    g2 = [-(iv.mpf(3) / 2) * c for c in vinv]; g2[0] = half + g2[0]
    e1 = s_exp(g1); e2 = s_exp(g2)
    e1[0] = 1 + e1[0]
    t1 = s_mul([c / 2 for c in e1], s_pow(u, -half))
    t2 = s_mul(e2, s_pow(v, -half))
    return 24 * (t1[N] - 2 * t2[N])
# sanity of the enclosure against high-precision numeric differentiation at points
mp.mp.dps = 40
def Hnum(x):
    return (1 + mp.exp(-2*x/(3-2*x)))/(2*mp.sqrt(3-2*x)) - 2*mp.exp(-x/(2*(3-x)))/mp.sqrt(3-x) + 1/mp.sqrt(3)
for x0 in ("0", "0.3", "1"):
    enc = H4_enclosure(iv.mpf(x0)); num = mp.diff(Hnum, mp.mpf(x0), 4)
    assert enc.a - mp.mpf(10)**-15 <= num <= enc.b + mp.mpf(10)**-15, (x0, enc, num)
M = 400
lo_min = mp.inf
for i in range(M):
    X = iv.mpf([mp.mpf(i) / M, mp.mpf(i + 1) / M])
    enc = H4_enclosure(X)
    lo_min = min(lo_min, enc.a)
    assert enc.a > 0, ("H'''' enclosure not positive on", X, enc)
print("STEP 2 OK: rigorous lower bound of H''''(x) over [0,1] (%d subintervals): %s  (H''''(0) = 24*35/(3888*sqrt(3)) = %s)"
      % (M, mp.nstr(lo_min, 8), mp.nstr(24 * mp.mpf(35) / 3888 / mp.sqrt(3), 8)))
print("CERTIFIED: F strictly increasing on [0,1], F(0)=0.")
