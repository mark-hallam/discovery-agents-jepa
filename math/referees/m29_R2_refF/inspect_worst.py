# Inspect the PSD-case instance flagged by attack.py: is M_N really PSD there?
import runpy, sys, io, contextlib, numpy as np
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    g = runpy.run_path("attack.py")
th, d, n, X, Xp, p, lam, N = g["WORST"]
mean = p @ X
Sigma = (X - mean).T @ ((X - mean) * p[:, None]); Dm = (X - Xp).T @ ((X - Xp) * p[:, None])
c = g["cN"](N); M = (1 - lam) * Dm - lam * c / d * Sigma
W = th[:d * n].reshape(d, n)
print("d,n,N,lam:", d, n, N, lam)
print("eig Sigma:", np.linalg.eigvalsh(Sigma), " eig D:", np.linalg.eigvalsh(Dm))
print("eig M_N:", np.linalg.eigvalsh(M))
print("tr(W M W^T):", np.trace(W @ M @ W.T), " |W|:", np.abs(W).max())
if np.linalg.eigvalsh(Sigma).min() > 1e-10:
    L = np.linalg.cholesky(Sigma); Li = np.linalg.inv(L)
    mu1 = np.linalg.eigvalsh(Li @ Dm @ Li.T).min(); print("lam* =", d * mu1 / (c + d * mu1), " lam - lam* =", lam - d * mu1 / (c + d * mu1))
