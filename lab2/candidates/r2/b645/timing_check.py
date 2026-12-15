import sys, time, importlib.util, numpy as np, torch
sys.path.insert(0, './lab/harness')
torch.set_num_threads(1)
from data import load
Xp = load()[0]
spec = importlib.util.spec_from_file_location("cand", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
for b in (3.0, 6.0):
    t0 = time.time(); m.train(Xp.copy(), 1, b); print(b, round(time.time() - t0, 2))
