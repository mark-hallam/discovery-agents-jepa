import sys, os, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load; from evaluate import probe, eff_rank
from sklearn.decomposition import PCA
Xp, yp, Xt, yt = load()
for name, (A, B) in {"raw64": (Xp, Xt), "pca16": (lambda p: (p.transform(Xp), p.transform(Xt)))(PCA(16, random_state=0).fit(Xp))}.items():
    print(name, dict(fewshot10=probe(A, yp, B, yt, 10, 5, 7), fewshot2=probe(A, yp, B, yt, 2, 10, 9), full=probe(A, yp, B, yt, None, 1, 0)))
