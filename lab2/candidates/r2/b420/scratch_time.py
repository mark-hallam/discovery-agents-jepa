import sys,time,importlib.util,numpy as np,torch
torch.set_num_threads(1)
sys.path.insert(0,'./lab/harness')
from data import load
X=load()[0]
for f in sys.argv[1:]:
    spec=importlib.util.spec_from_file_location("c",f);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    t0=time.time(); e=m.train(X.copy(),1,1.0); t1=time.time(); e(X[:50].copy()); print(f, 'train', round(t1-t0,2), 'encode', round(time.time()-t1,3))
