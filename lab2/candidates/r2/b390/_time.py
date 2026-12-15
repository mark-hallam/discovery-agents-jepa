import sys, time, importlib.util, numpy as np, torch
torch.set_num_threads(1)
spec = importlib.util.spec_from_file_location("c", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
X = np.random.rand(1300, 64).astype(np.float32)
for i in range(2):
    t0 = time.time(); e = m.train(X, 1, 3.0); print("train", time.time() - t0)
    t0 = time.time(); e(X); print("encode", time.time() - t0)
