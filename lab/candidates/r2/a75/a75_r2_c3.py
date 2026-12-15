# IDEA: Data-driven views (NNCLR/MSF-style JEPA): besides predicting the clean image's latent from its shifted+masked context, the predictor must also predict the clean latent of one of the image's 5 nearest neighbours in the unlabeled set (pixel distance, used only to pair training views, not as features). Neighbouring digits nearly always share a class, so this adds a cross-image invariance signal that masking/shifting alone cannot provide and pulls same-class images together for the 10-shot probe.
# TAGS: data-use, views, objective
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
    # Epps-Pulley statistic of random 1-D projections against N(0,1)
    D = z.shape[1]
    A = torch.randn(D, n_dirs, device=z.device); A = A / A.norm(dim=0, keepdim=True)
    p = z @ A                                     # (N, n_dirs)
    t = torch.linspace(-5, 5, n_t, device=z.device)
    pt = p.unsqueeze(-1) * t                      # (N, n_dirs, n_t)
    re = torch.cos(pt).mean(0); im = torch.sin(pt).mean(0)
    target = torch.exp(-0.5 * t ** 2)
    err = (re - target) ** 2 + im ** 2
    w = torch.exp(-0.5 * t ** 2)
    return torch.trapezoid(err * w, t, dim=-1).mean() * z.shape[0]

def make_view(x, gen, lo=2, hi=6, shift=True):
    # Vectorised per-sample view: random shift by up to 1 pixel, then drop a per-sample number
    # (lo..hi) of the 16 2x2 patches.
    B = x.shape[0]
    imgp = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    d = torch.randint(0, 3, (2, B), generator=gen) if shift else torch.ones(2, B, dtype=torch.long)
    ar = torch.arange(8)
    rows = (d[1][:, None] + ar)[:, :, None]; cols = (d[0][:, None] + ar)[:, None, :]
    img = imgp[torch.arange(B)[:, None, None], rows, cols]
    n_drop = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop).float()
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def cos_lr(opt, base, el, T, steps, warm=50):
    f = min(1.0, (steps + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, el / T))))
    for g in opt.param_groups: g['lr'] = base * f

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); N = len(Xt)
    K = 5
    with torch.no_grad():
        Dm = torch.cdist(Xt, Xt); Dm.fill_diagonal_(float('inf'))
        nbr = Dm.topk(K, dim=1, largest=False).indices          # (N, K) neighbour indices, view pairing only
    lam = 0.05; beta = 0.5; steps = 0; B = 256
    T = time_budget_s * 0.85
    while True:
        el = time.time() - t0
        if el > T: break
        cos_lr(opt, 1e-3, el, T, steps)
        idx = torch.randint(0, N, (B,), generator=gen)
        j = nbr[idx, torch.randint(0, K, (B,), generator=gen)]
        b, bn = Xt[idx], Xt[j]
        Z = enc(torch.cat([make_view(b, gen, 2, 6), clean_view(b), clean_view(bn)], 0))
        zc, zt, zn = Z[:B], Z[B:2 * B], Z[2 * B:]
        p = pred(zc)
        loss_pred = (F.mse_loss(p, zt) + beta * F.mse_loss(p, zn)) / (1 + beta)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zc) + sigreg(zt)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32))
            return enc(clean_view(x)).numpy()
    return encode
