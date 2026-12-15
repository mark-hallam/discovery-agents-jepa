"""Fixed data split for the JEPA discovery lab. Do not edit."""
import numpy as np
from sklearn.datasets import load_digits

def load():
    d = load_digits()
    X = (d.images.reshape(-1, 64) / 16.0).astype(np.float32)
    y = d.target.astype(np.int64)
    rng = np.random.RandomState(12345)
    idx = rng.permutation(len(X))
    pool, test = idx[:1300], idx[1300:]
    return X[pool], y[pool], X[test], y[test]
