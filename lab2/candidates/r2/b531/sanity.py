import sys, importlib.util, numpy as np, torch
sys.path.insert(0, "./lab/harness")
torch.set_num_threads(1)
from data import load
X = load()[0]
for f in sys.argv[1:]:
    spec = importlib.util.spec_from_file_location("c", f); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    Z = m.train(X.copy(), 3, 8.0)(X[:500].copy())
    s = np.linalg.svd(Z - Z.mean(0), compute_uv=False); p = s**2 / (s**2).sum()
    print(f, "std", Z.std(0).mean().round(2), "eff_rank", np.exp(-(p * np.log(p)).sum()).round(2))
