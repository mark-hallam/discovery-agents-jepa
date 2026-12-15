"""Verifier. Runs a candidate's train() on unlabeled pool images, then probes frozen embeddings.
Usage: python3 -I evaluate.py <candidate.py> <seed> <out.json> [time_budget_s]"""
import sys, json, time, importlib.util, os, numpy as np, traceback, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch; torch.set_num_threads(1)
from data import load
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

MAX_DIM, MAX_PARAMS = 16, 1_000_000

def probe(Ztr, ytr, Zte, yte, shots, draws, seed):
    rng = np.random.RandomState(seed); accs = []
    for _ in range(draws):
        if shots is None: idx = np.arange(len(ytr))
        else: idx = np.concatenate([rng.choice(np.where(ytr == c)[0], shots, replace=False) for c in range(10)])
        sc = StandardScaler().fit(Ztr[idx])
        clf = LogisticRegression(max_iter=2000).fit(sc.transform(Ztr[idx]), ytr[idx])
        accs.append(clf.score(sc.transform(Zte), yte))
    return float(np.mean(accs))

def eff_rank(Z):
    s = np.linalg.svd(Z - Z.mean(0), compute_uv=False); p = s / s.sum()
    return float(np.exp(-(p * np.log(p + 1e-12)).sum()))

def main():
    path, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    budget = float(sys.argv[4]) if len(sys.argv) > 4 else 30.0
    res = {"candidate": path, "seed": seed, "ok": False}
    try:
        Xp, yp, Xt, yt = load()
        spec = importlib.util.spec_from_file_location("cand", path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        t0 = time.time(); encode = m.train(Xp.copy(), seed, budget); res["train_s"] = round(time.time() - t0, 1)
        if res["train_s"] > budget * 1.25: raise RuntimeError("over time budget")
        Zp, Zt = np.asarray(encode(Xp.copy()), dtype=np.float64), np.asarray(encode(Xt.copy()), dtype=np.float64)
        if Zp.ndim != 2 or Zp.shape[1] > MAX_DIM: raise RuntimeError(f"embedding dim {Zp.shape} exceeds {MAX_DIM}")
        if not np.isfinite(Zp).all() or not np.isfinite(Zt).all(): raise RuntimeError("non-finite embeddings")
        res.update(dim=int(Zp.shape[1]), fewshot10=probe(Zp, yp, Zt, yt, 10, 5, seed + 7),
                   fewshot2=probe(Zp, yp, Zt, yt, 2, 10, seed + 9), full=probe(Zp, yp, Zt, yt, None, 1, 0),
                   knn5=float(KNeighborsClassifier(5).fit(Zp, yp).score(Zt, yt)), eff_rank=eff_rank(Zp), ok=True)
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"[:500]; res["trace"] = traceback.format_exc()[-1500:]
    json.dump(res, open(out, "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k != "trace"}))

if __name__ == "__main__": main()
