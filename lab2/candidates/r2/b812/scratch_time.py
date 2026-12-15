import sys, time, importlib.util, numpy as np, torch
torch.set_num_threads(1)
X = np.random.rand(1300,64).astype(np.float32)
spec = importlib.util.spec_from_file_location("c", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
import time as T
orig = m.time.time
t0=T.time(); e=m.train(X, 1, 3.0); print("train", T.time()-t0)
t0=T.time(); e=m.train(X, 1, 3.0); print("train2", T.time()-t0)
