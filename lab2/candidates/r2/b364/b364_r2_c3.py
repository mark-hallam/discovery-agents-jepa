# IDEA: Two symmetry fixes that each helped in round 1, now together in one encoder: a weight-shared conv encoder whose encode() is group-averaged over the 9 one-pixel shifts (Reynolds operator), trained with a second-moment-only regulariser (unit variance, decorrelated) instead of SIGReg's isotropic-Gaussian demand, so the shift-invariant latent is free to form non-Gaussian class clusters; a clean view is tied into the prediction so encode-time inputs are in-distribution, and a time-based cosine schedule uses the whole budget.
# TAGS: architecture, regularizer, views, optimisation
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
    # Vectorised: per-sample shift by up to 1 pixel, then drop n_drop of 16 2x2 patches.
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
    rows = (dy[:, None] + _AR)[:, :, None]; cols = (dx[:, None] + _AR)[:, None, :]
    img = img[torch.arange(B)[:, None, None], rows, cols]
    if n_drop > 0:
        r = torch.rand(B, 16, generator=gen)
        keep = (r > r.kthvalue(n_drop, dim=1).values[:, None]).float()
    else:
        keep = torch.ones(B, 16)
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(2, 24, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.GELU())
        self.head = nn.Sequential(nn.Linear(48 * 16, 192), nn.GELU(), nn.Linear(192, EMB_DIM))
    def forward(self, v):
        B = v.shape[0]
        return self.head(self.conv(v.view(B, 2, 8, 8)).reshape(B, -1))

def moment_reg(z):
    # second moments only: unit per-dim std, decorrelated dims; higher moments left free for class clusters
    z = z - z.mean(0)
    std = (z.var(0) + 1e-4).sqrt()
    cov = (z.T @ z) / (z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    return F.relu(1 - std).pow(2).mean() + (std - 1).pow(2).mean() * 0.1 + off.pow(2).sum() / z.shape[1]

def set_lr(opt, frac, base=1e-3):
    lr = base * min(1.0, frac / 0.03 + 0.05) * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))) + 1e-5
    for g in opt.param_groups: g["lr"] = lr

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); t0 = time.time(); T = time_budget_s * 0.75; B = 256
    ones = torch.ones(B, 64)
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        zf = enc(torch.cat([b, ones], 1))
        pa, pb = pred(za), pred(zb)
        loss_pred = F.mse_loss(pa, zb) + F.mse_loss(pb, za) + 0.5 * (F.mse_loss(pa, zf) + F.mse_loss(pb, zf))
        reg = (moment_reg(za) + moment_reg(zb) + moment_reg(zf)) / 3
        loss = loss_pred + 2.0 * reg
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32)); M = x.shape[0]
            img = F.pad(x.view(M, 8, 8), (1, 1, 1, 1)); ones = torch.ones(M, 64)
            out = torch.zeros(M, EMB_DIM)
            for dy in range(3):
                for dx in range(3):
                    s = img[:, dy:dy + 8, dx:dx + 8].reshape(M, 64)
                    out += enc(torch.cat([s, ones], 1))
            return (out / 9).numpy()
    return encode
