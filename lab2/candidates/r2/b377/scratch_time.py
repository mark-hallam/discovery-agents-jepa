import sys, time, importlib.util, torch, numpy as np
sys.path.insert(0, './lab/harness')
torch.set_num_threads(1)
from data import load
X = load()[0]
spec = importlib.util.spec_from_file_location("c", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
orig = m.set_lr; n = [0]; ts = []
def wrap(*a, **k):
    n[0] += 1; ts.append(time.time()); return orig(*a, **k)
m.set_lr = wrap
t0 = time.time(); enc = m.train(X.copy(), 1, float(sys.argv[2])); dt = time.time() - t0
d = np.diff(ts)
print(f"first-at {ts[0]-t0:.2f} last-at {ts[-1]-t0:.2f} "); print(f"total {dt:.2f}s steps {n[0]} first-step {d[0] if len(d) else 0:.2f}s median {np.median(d)*1000 if len(d) else 0:.1f}ms max {d.max() if len(d) else 0:.2f}")
