"""Referee refO attack on m13/R1, written from SETTING+STATEMENT only.
Population objectives computed in closed form from (Sigma, C).
"""
import numpy as np, sys
from scipy.optimize import minimize
from scipy.linalg import sqrtm
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
fails = []; tests = 0

def h(c, mu, al):
    return 0.0 if c >= mu*al/2 else mu/2 - c/al - (mu/2)*np.log(mu*al/(2*c))
def tstar(c, mu, al): return max(0.0, mu/(2*c) - 1/al)

def FA(W, S, C, mu, al):
    A = 2*S - C - C.T
    return np.trace(W@A@W.T) - mu/2*np.linalg.slogdet(np.eye(W.shape[0]) + al*W@S@W.T)[1]
def FB(W, P, S, C, mu, al):
    val = np.trace(P@W@S@W.T@P.T) - 2*np.trace(P@W@C@W.T) + np.trace(W@S@W.T)
    return val - mu/2*np.linalg.slogdet(np.eye(W.shape[0]) + al*W@S@W.T)[1]

def rand_instance(n, sym, rhomax=0.99, special=None):
    A = rng.standard_normal((n, n)); S = A@A.T + 0.3*np.eye(n)
    if special is not None: K = special
    else:
        K = rng.standard_normal((n, n))
        if sym: K = K + K.T
        K = K/np.linalg.norm(K, 2)*rhomax*rng.uniform(0.3, 1)
    Sh = np.real(sqrtm(S)); C = Sh@K@Sh
    return S, C, K, Sh

def best_local(f, nvar, starts=12, scale=1.0):
    best = np.inf; xb = None
    for s in range(starts):
        x0 = rng.standard_normal(nvar)*scale*(10**rng.uniform(-2, 0.7))
        r = minimize(f, x0, method='BFGS', options={'gtol': 1e-10, 'maxiter': 5000})
        if r.fun < best: best, xb = r.fun, r.x
    return best, xb

def check(cond, msg):
    global tests; tests += 1
    if not cond: fails.append(msg); print('FAIL', msg)

# ---------- Part A ----------
for trial in range(60):
    n = rng.integers(1, 5); d = rng.integers(1, 5); m = min(n, d)
    mu = 10**rng.uniform(-1, 1); al = 10**rng.uniform(-1, 1)
    sym = rng.random() < 0.5
    S, C, K, Sh = rand_instance(n, sym)
    Ks = (K+K.T)/2; rho, Q = np.linalg.eigh(Ks); rho = rho[::-1]; Q = Q[:, ::-1]
    if rho[0] >= 1: continue
    c = 2*(1-rho)
    val = sum(h(ci, mu, al) for ci in c[:m])
    # claimed minimiser
    ts = np.array([tstar(ci, mu, al) for ci in c[:m]])
    V = np.zeros((d, n)); V[:m] = np.diag(np.sqrt(ts))@Q[:, :m].T
    W0 = V@np.linalg.inv(Sh)
    check(abs(FA(W0, S, C, mu, al)-val) < 1e-9*(1+abs(val)), f'A1 value at claimed minimiser n{n} d{d}')
    f = lambda w: FA(w.reshape(d, n), S, C, mu, al)
    b, xb = best_local(f, d*n)
    check(b >= val - 1e-8*(1+abs(val)), f'A1 lower bound violated n{n} d{d} {b} < {val}')
    check(b <= val + 1e-6*(1+abs(val)), f'A1 optimiser did not reach claimed min {b} vs {val}')
    # spectrum / rank / row space of found minimiser
    Wb = xb.reshape(d, n); ev = np.sort(np.linalg.eigvalsh(Wb@S@Wb.T))[::-1]
    exp = np.zeros(d); exp[:m] = np.sort(ts)[::-1]
    check(np.allclose(ev, exp, atol=1e-4*(1+exp.max())), f'A2 spectrum {ev} vs {exp}')
    rA = min(d, n, int(np.sum(rho > 1-mu*al/4)))
    check(np.sum(ev > 1e-5) == rA, f'A2 rank {np.sum(ev>1e-5)} vs {rA}')
    # Var formula
    for i in range(m):
        if rho[i] > 1-mu*al/4:
            check(abs(ts[i]-(mu/(4*(1-rho[i]))-1/al)) < 1e-10, 'A2 var formula')

# A2 'iff' with ties: K_s with repeated eigenvalue at the cut, d<multiplicity
for trial in range(20):
    n = 3; d = 1; mu, al = 1.0, 4.0
    U, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    K = U@np.diag([0.6, 0.6, -0.2])@U.T
    S, C, K, Sh = rand_instance(n, True, special=K)
    val = 2*0 + h(2*(1-0.6), mu, al)
    q = U[:, :2]@(lambda v: v/np.linalg.norm(v))(rng.standard_normal(2))
    W = np.sqrt(tstar(0.8, mu, al))*q[None, :]@np.linalg.inv(Sh)
    check(abs(FA(W, S, C, mu, al)-val) < 1e-10, 'A2 tie: arbitrary vector in tied eigenspace should be minimiser')

# A2 complete collapse iff rho1 <= 1 - mu al/4, exact threshold
for rho1 in [0.5, 0.5-1e-9, 0.5+1e-2]:
    mu, al = 1.0, 2.0  # threshold 1-0.5 = 0.5
    K = np.diag([rho1, 0.1]); S, C, K, Sh = rand_instance(2, True, special=K)
    f = lambda w: FA(w.reshape(1, 2), S, C, mu, al)
    b, xb = best_local(f, 2)
    collapsed = np.linalg.norm(xb) < 1e-3
    check(collapsed == (rho1 <= 0.5), f'A2 collapse threshold rho1={rho1} collapsed={collapsed} b={b}')

# A3 example
a = np.array([1, .5]); bb = np.array([.1, 2]); mu, al = 1.0, 4.0
S = np.diag(a+bb); C = np.diag(a)
f = lambda w: FA(w.reshape(1, 2), S, C, mu, al)
b, xb = best_local(f, 2)
dirn = xb/np.linalg.norm(xb)
check(abs(abs(dirn[0])-1) < 1e-5, f'A3 example row space {dirn}')
check(abs(xb@S@xb - (mu*(a[0]+bb[0])/(4*bb[0])-1/al)) < 1e-6, 'A3 variance')
check(np.argmax(a+bb) == 1, 'A3 PCA picks e2')
# A3 random commuting instances
for trial in range(20):
    n = 4; d = rng.integers(1, 4)
    a = rng.uniform(0, 2, n); bb = rng.uniform(0.05, 2, n); mu = rng.uniform(.5, 3); al = rng.uniform(.5, 5)
    U, _ = np.linalg.qr(rng.standard_normal((n, n)))
    S = U@np.diag(a+bb)@U.T; C = U@np.diag(a)@U.T
    f = lambda w: FA(w.reshape(d, n), S, C, mu, al)
    b, xb = best_local(f, d*n); Wb = xb.reshape(d, n)
    r = a/(a+bb); rA = min(d, n, int(np.sum(r > 1-mu*al/4)))
    order = np.argsort(-a/bb)
    if rA > 0 and (rA == n or abs((a/bb)[order[rA-1]]-(a/bb)[order[min(rA, n-1)]]) > 1e-3):
        # row space of Wb vs span of top-rA e_i
        Pspan = U[:, order[:rA]]@U[:, order[:rA]].T
        Rw = Wb.T; resid = np.linalg.norm(Rw - Pspan@Rw)/max(np.linalg.norm(Rw), 1e-12)
        check(resid < 1e-4, f'A3 row space resid {resid}')

# ---------- Part B ----------
for trial in range(50):
    n = rng.integers(1, 5); d = rng.integers(1, 5); m = min(n, d)
    mu = 10**rng.uniform(-1, 1); al = 10**rng.uniform(-1, 1)
    S, C, K, Sh = rand_instance(n, True)
    rho, Q = np.linalg.eigh(K); idx = np.argsort(-np.abs(rho)); rho = rho[idx]; Q = Q[:, idx]
    cB = 1-rho**2; val = sum(h(ci, mu, al) for ci in cB[:m])
    ts = np.array([tstar(ci, mu, al) for ci in cB[:m]])
    V = np.zeros((d, n)); V[:m] = np.diag(np.sqrt(ts))@Q[:, :m].T
    W0 = V@np.linalg.inv(Sh); P0 = np.zeros((d, d)); P0[:m, :m] = np.diag(rho[:m])
    check(abs(FB(W0, P0, S, C, mu, al)-val) < 1e-9*(1+abs(val)), 'B1 value at claimed minimiser')
    f = lambda x: FB(x[:d*n].reshape(d, n), x[d*n:].reshape(d, d), S, C, mu, al)
    b, xb = best_local(f, d*n+d*d, starts=15)
    check(b >= val-1e-8*(1+abs(val)), f'B1 lower bound violated n{n} d{d} {b}<{val}')
    check(b <= val+1e-6*(1+abs(val)), f'B1 optimiser missed {b} vs {val}')
    Wb = xb[:d*n].reshape(d, n); ev = np.sort(np.linalg.eigvalsh(Wb@S@Wb.T))[::-1]
    exp = np.zeros(d); exp[:m] = np.sort(ts)[::-1]
    check(np.allclose(ev, exp, atol=1e-4*(1+exp.max())), f'B2 spectrum {ev} vs {exp}')
    rB = min(d, n, int(np.sum(rho**2 > 1-mu*al/2)))
    check(np.sum(ev > 1e-5) == rB, 'B2 rank')
    # B3
    rho_s = np.sort(np.linalg.eigvalsh(K))[::-1]; c = 2*(1-rho_s)
    valA = sum(h(ci, mu, al) for ci in c[:m]); rA = min(d, n, int(np.sum(rho_s > 1-mu*al/4)))
    check(rB >= rA and val <= valA+1e-12, 'B3 monotonicity')
# B3 example
S = np.eye(2); C = np.diag([.3, -.9]); mu, al = 1.0, 2.0
f = lambda x: FB(x[:2].reshape(1, 2), x[2:].reshape(1, 1), S, C, mu, al)
b, xb = best_local(f, 3)
check(abs(abs(xb[1])/np.linalg.norm(xb[:2])-1) < 1e-5 and abs(xb[2]+0.9) < 1e-5, f'B3 example {xb}')
fa = lambda w: FA(w.reshape(1, 2), S, C, mu, al); ba, xa = best_local(fa, 2)
check(np.linalg.norm(xa) < 1e-4, 'B3 example rA=0')

# ---------- Part C ----------
def RotC(rho, th):
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); return (rho*R).T  # C = E[x x'^T]
for trial in range(40):
    rho = rng.uniform(0, 1); th = rng.uniform(0, 2*np.pi); mu = 10**rng.uniform(-1, 1); al = 10**rng.uniform(-1, 1)
    if trial < 5: rho, th = 1.0, np.pi/2
    if rho*abs(np.cos(th)) >= 1: continue
    S = np.eye(2); C = RotC(rho, th)
    val = h(1-rho**2*np.cos(th)**2, mu, al)
    f = lambda x: FB(x[:2].reshape(1, 2), x[2:].reshape(1, 1), S, C, mu, al)
    b, xb = best_local(f, 3)
    check(abs(b-val) < 1e-7*(1+abs(val)), f'C value {b} vs {val} rho{rho} th{th}')
    ts = tstar(1-rho**2*np.cos(th)**2, mu, al)
    for ang in np.linspace(0, np.pi, 7):
        w = np.sqrt(ts)*np.array([np.cos(ang), np.sin(ang)])
        check(abs(FB(w[None], np.array([[rho*np.cos(th)]]), S, C, mu, al)-val) < 1e-10, 'C every direction optimal')
    if rho > 0 and abs(np.sin(th)) > 1e-3 and rho < 1 and 1-rho**2 < mu*al/2:
        check(h(1-rho**2, mu, al) < val, 'C singular-value prediction strictly smaller')
# Part C: verify the Gaussian construction has E[x' x^T] = rho R and Sigma' = I
rho, th = 0.7, 1.1; R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
Sxp = rho**2*R@R.T + (1-rho**2)*np.eye(2)
check(np.allclose(Sxp, np.eye(2)), 'C construction second moment')
print('tests', tests, 'fails', len(fails))
