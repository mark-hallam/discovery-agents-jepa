# IDEA: Second formulation of the JEPA objective as Gaussian channel capacity: replace SIGReg with a log-det coding-rate term (rate-distortion / MCR2) on clean-image latents, traded against mask-aware clean-target prediction error. At the optimum each direction gets variance ~ beta/(2*err) - eps^2 (Shannon water-filling), so the spectrum is ordered by cross-view predictability like PCA orders by variance, while marginals are left free to be multi-modal.
# TAGS: regularizer, objective, target-encoder, predictor
import time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def make_view(x, gen, n_drop=4):
    # per-sample random shift (up to 1 px) and per-sample drop of n_drop of 16 2x2 patches
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    crops = F.unfold(img, 8).transpose(1, 2)            # (B, 9, 64)
    idx = torch.randint(0, 9, (B,), generator=gen)
    img = crops[torch.arange(B), idx]
    order = torch.rand(B, 16, generator=gen).argsort(1)
    keep = torch.ones(B, 16); keep.scatter_(1, order[:, :n_drop], 0.)
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * mask, mask], 1), keep

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

class MaskPred(nn.Module):
    # predicts the clean-image latent from a masked view's latent, told which patches were hidden
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    def forward(self, z, keep): return self.net(torch.cat([z, 1 - keep], 1))

def coding_rate(z, eps2=0.05):
    # 0.5 * logdet(I + Cov(z)/eps^2): Gaussian rate of z at distortion eps^2
    zc = z - z.mean(0)
    C = (zc.T @ zc) / (z.shape[0] - 1)
    return 0.5 * torch.logdet(torch.eye(z.shape[1]) + C / eps2)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pm = MaskPred(); pv = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pm.parameters()) + list(pv.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); N = len(Xt); steps = 0
    beta = 1.0
    while True:
        el = time.time() - t0
        if el + 3 * el / max(steps, 1) > time_budget_s * 0.8: break
        steps += 1
        b = Xt[torch.randint(0, N, (256,), generator=gen)]
        n_drop = int(torch.randint(2, 7, (1,), generator=gen))
        va, ka = make_view(b, gen, n_drop); vb, kb = make_view(b, gen, n_drop)
        za, zb, zc = enc(va), enc(vb), enc(clean_view(b))
        # distortion: per-sample squared error summed over dims (so it trades against the rate per direction)
        dist = ((pm(za, ka) - zc) ** 2).sum(1).mean() + ((pm(zb, kb) - zc) ** 2).sum(1).mean()
        dist = dist + 0.5 * (((pv(za) - zb) ** 2).sum(1).mean() + ((pv(zb) - za) ** 2).sum(1).mean())
        rate = coding_rate(zc) + 0.5 * (coding_rate(za) + coding_rate(zb))
        # tiny confinement keeps perfectly-predictable directions from running off to infinite variance
        conf = 1e-2 * ((zc ** 2).sum(1).mean() + (zc.mean(0) ** 2).sum())
        loss = 0.5 * dist - beta * rate + conf
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return enc(clean_view(torch.from_numpy(np.asarray(Xnp, dtype=np.float32)))).numpy()
    return encode
