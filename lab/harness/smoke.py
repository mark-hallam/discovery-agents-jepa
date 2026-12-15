"""Agent-facing smoke test: runs your candidate for 3 seconds and checks the interface. Reports no accuracy.
Usage: python3 -I smoke.py <candidate.py>"""
import sys, os, time, importlib.util, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch; torch.set_num_threads(1)
from data import load
Xp = load()[0]
spec = importlib.util.spec_from_file_location("cand", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
t0 = time.time(); enc = m.train(Xp.copy(), 999, 3.0); dt = time.time() - t0
Z = np.asarray(enc(Xp[:50].copy()))
assert Z.ndim == 2 and Z.shape[1] <= 16, f"bad embedding shape {Z.shape}"
assert np.isfinite(Z).all(), "non-finite embeddings"
print(f"OK: embedding shape {Z.shape}, train() returned in {dt:.1f}s for a 3s budget")
