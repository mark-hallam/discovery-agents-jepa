import sys, time, importlib.util, numpy as np
sys.path.insert(0, './lab/harness')
import torch; torch.set_num_threads(1)
from data import load
Xp = load()[0]
spec = importlib.util.spec_from_file_location("cand", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
orig = m.set_lr; calls=[]
def wrapped(opt, frac, *a, **k):
    calls.append(time.time()); return orig(opt, frac, *a, **k)
m.set_lr = wrapped
t0=time.time(); enc=m.train(Xp.copy(), 1, 3.0); t1=time.time()
d=np.diff(calls)
print("total", t1-t0, "steps", len(calls), "first call at", calls[0]-t0, "max step", d.max() if len(d) else None, "median", np.median(d) if len(d) else None, "after last", t1-calls[-1])
