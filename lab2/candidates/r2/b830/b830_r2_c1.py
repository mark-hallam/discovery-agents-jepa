# IDEA: Drop the assumption that the embedding must be isotropic. SIGReg keeps an inner code u isotropic (no collapse), but the probed embedding is z = s*u with a learned per-axis scale s under a fixed-volume constraint (sum log s = 0); the clean-target prediction loss lives in z, so by water-filling (information theory) s_i^2 ~ 1/error_i: predictable, semantic axes are amplified and noisy ones shrunk, giving a PCA-like decaying spectrum that suits a 10-shot L2-regularised probe.
# TAGS: regularizer, objective, views, masking
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
    # Epps-Pulley statistic of random 1-D projections against N(0,1)
    D = z.shape[1]
    A = torch.randn(D, n_dirs, device=z.device); A = A / A.norm(dim=0, keepdim=True)
    p = z @ A
    t = torch.linspace(-5, 5, n_t, device=z.device)
    pt = p.unsqueeze(-1) * t
    re = torch.cos(pt).mean(0); im = torch.sin(pt).mean(0)
    target = torch.exp(-0.5 * t ** 2)
    err = (re - target) ** 2 + im ** 2
    w = torch.exp(-0.5 * t ** 2)
    return torch.trapezoid(err * w, t, dim=-1).mean() * z.shape[0]

_AR = torch.arange(8)

def make_view(x, gen, n_drop=4):
    # Vectorised. Per-sample shift by up to 1 pixel, then drop n_drop (int or (B,1) tensor) of 16 2x2 patches.
    B = x.shape[0]
    pad = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
    rows = (dy[:, None] + _AR)[:, :, None]; cols = (dx[:, None] + _AR)[:, None, :]
    img = pad[torch.arange(B)[:, None, None], rows, cols]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop).float()
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def set_lr(opt, base, frac, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 384), nn.GELU(), nn.Linear(384, 384), nn.GELU(), nn.Linear(384, EMB_DIM))
        # learned log-spectrum with fixed volume (sum of log-scales = 0)
        self.raw = nn.Parameter(torch.zeros(EMB_DIM))
    def scales(self):
        a = 1.3 * torch.tanh(self.raw)
        return torch.exp(a - a.mean())
    def forward(self, v):
        u = self.net(v)              # isotropic code (SIGReg acts here)
        return u, u * self.scales()  # z = spectrally shaped code (prediction + probe act here)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.82; B = 256
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, 2e-3, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        nd1 = torch.randint(4, 11, (B, 1), generator=gen); nd2 = torch.randint(4, 11, (B, 1), generator=gen)
        v = torch.cat([make_view(b, gen, 0), make_view(b, gen, nd1), make_view(b, gen, nd2)], 0)
        u, z = enc(v)
        uc, u1, u2 = u[:B], u[B:2 * B], u[2 * B:]
        zc, z1, z2 = z[:B], z[B:2 * B], z[2 * B:]
        # masked -> clean latent prediction in the shaped space: with the volume fixed, the
        # optimal scale of each axis is s_i^2 ~ 1/(prediction error_i) (water-filling), so
        # predictable directions get large variance and unpredictable ones are shrunk.
        loss_pred = F.mse_loss(pred(z1), zc) + F.mse_loss(pred(z2), zc)
        loss_reg = 0.5 * sigreg(uc) + 0.25 * (sigreg(u1) + sigreg(u2))
        loss = (1 - lam) * loss_pred + lam * loss_reg
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1))[1].numpy()
    return encode
