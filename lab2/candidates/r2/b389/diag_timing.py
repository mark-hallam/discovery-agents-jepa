import sys, time, importlib.util, numpy as np, torch
torch.set_num_threads(1)
spec = importlib.util.spec_from_file_location("c", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
X = np.random.rand(1300, 64).astype(np.float32)
for b in [0.5, 3.0]:
    t = time.time(); m.train(X, 1, b); print(b, time.time() - t)
