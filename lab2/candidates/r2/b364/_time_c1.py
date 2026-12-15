import sys, time, importlib.util, numpy as np, torch
torch.set_num_threads(1)
spec = importlib.util.spec_from_file_location("c", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
X = np.random.rand(1300, 64).astype(np.float32)
for bud in [1.0, 3.0, 6.0]:
    t0 = time.time(); m.train(X, 1, bud); print(bud, time.time() - t0)
