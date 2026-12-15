# IDEA: Move the JEPA out of the probed space: a small conv encoder ends in a 16-d bottleneck (the returned embedding), and prediction + SIGReg happen in a 64-d projector space above it, so the isotropy pressure and invariance loss are absorbed by a discarded projector ("guillotine") while the 16-d code keeps a spatially-aware, anisotropic representation. Conv weight sharing gives the shift prior an MLP must learn from 1,300 images.
# TAGS: architecture, regularizer, predictor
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

PROJ_DIM = 64

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(2, 24, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.GELU())
        self.head = nn.Sequential(nn.Linear(48 * 16, 192), nn.GELU(), nn.Linear(192, EMB_DIM))
        self.bn = nn.BatchNorm1d(EMB_DIM, affine=False)   # keeps the bottleneck code at a sane, fixed scale
    def forward(self, v):
        B = v.shape[0]
        h = self.conv(v.view(B, 2, 8, 8)).reshape(B, -1)
        return self.bn(self.head(h))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    proj = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, PROJ_DIM))
    pred = nn.Sequential(nn.Linear(PROJ_DIM, 128), nn.GELU(), nn.Linear(128, PROJ_DIM))
    params = list(enc.parameters()) + list(proj.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.80; B = 192
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, 2e-3, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        h = enc(torch.cat([make_view(b, gen, 4), make_view(b, gen, 4)], 0))
        z = proj(h); za, zb = z[:B], z[B:]
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za, 128) + sigreg(zb, 128)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    # refresh BN running statistics on clean inputs (what encode() will see); no gradient, no labels
    with torch.no_grad():
        enc.train(); enc.bn.reset_running_stats(); enc.bn.momentum = None
        enc(torch.cat([Xt, torch.ones_like(Xt)], 1))
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode
