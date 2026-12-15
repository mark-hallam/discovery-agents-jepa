# Does "erasing e_n is strictly suboptimal" extend to d>=2 on D_n? max ||W J W^T||_F^2 over WW^T=I_d,
# unconstrained vs with W e_n = 0 (all rows orthogonal to e_n).
import numpy as np
from scipy.optimize import minimize
rng = np.random.default_rng(7)
def J(n): M = np.zeros((n, n)); M[np.arange(n-1), np.arange(1, n)] = 1; return M
def best(n, d, erase, R=40):
    m = n - 1 if erase else n; K = J(n)[:m, :m]
    def f(a):
        q, _ = np.linalg.qr(a.reshape(m, d)); W = q.T
        return -np.linalg.norm(W @ K @ W.T) ** 2
    return -min(minimize(f, rng.standard_normal(m * d), method="BFGS").fun for _ in range(R))
for n in range(3, 8):
    for d in range(2, n):
        u, e = best(n, d, False), best(n, d, True)
        print(f"n={n} d={d} minloss unconstrained={d-u:.6f} erasing={d-e:.6f} gap={u-e:.2e}")
