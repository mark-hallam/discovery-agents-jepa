import sys, time, importlib.util, numpy as np, torch
torch.set_num_threads(1)
sys.path.insert(0, './lab/harness')
from data import load
Xp = load()[0]
spec = importlib.util.spec_from_file_location("cand", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
for bud in (1.0, 3.0):
    t0 = time.time(); m.train(Xp.copy(), 1, bud); print(bud, time.time() - t0)
