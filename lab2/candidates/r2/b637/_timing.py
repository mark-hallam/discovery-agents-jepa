import sys, time, importlib.util, numpy as np, torch
torch.set_num_threads(1)
X = np.random.rand(1300, 64).astype(np.float32)
for f in sys.argv[1:]:
    spec = importlib.util.spec_from_file_location("c", f); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    for b in (3.0, 6.0):
        t0 = time.time(); m.train(X, 1, b); print(f, b, round(time.time() - t0, 2))
