# IDEA: Anisotropic SIGReg: instead of pushing the embedding to an isotropic N(0,I) (which gives noisy directions as much weight as strong ones in the 10-shot probe), SIGReg pushes it to N(0, diag(s^2)) with a fixed decaying spectrum s_d ~ d^-0.5, like a PCA eigen-spectrum; since the latent prediction MSE costs most in the wide dims, the encoder learns to put its most predictable, invariant factors there. Objective is the round-1 best (shifted+masked context predicts the clean image's latent) with cosine LR.
# TAGS: regularizer, objective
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
    s = torch.arange(1, EMB_DIM + 1, dtype=torch.float32) ** -0.5
    s = s / s.pow(2).mean().sqrt()                 # target per-dim std, rms 1, ratio first/last = 4
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); lam = 0.05; steps = 0; B = 256
    T = time_budget_s * 0.85
    while True:
        el = time.time() - t0
        if el > T: break
        cos_lr(opt, 1e-3, el, T, steps)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        Z = enc(torch.cat([make_view(b, gen, 2, 6), clean_view(b)], 0))
        zc, zt = Z[:B], Z[B:]
        loss_pred = F.mse_loss(pred(zc), zt)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zc / s) + sigreg(zt / s)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32))
            return enc(clean_view(x)).numpy()
    return encode
