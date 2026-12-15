# IDEA: Assumption challenged: "the space where the loss lives must be the space we output". An isotropic-Gaussian 16-d output spends equal variance on nuisance and class directions, which hurts a 10-shot probe. Here the encoder ends in a 16-d batch-normalised bottleneck (what encode() returns) followed by a learned 64-d projector; prediction and SIGReg act only in the 64-d space, leaving the 16-d code free to be clustered.
# TAGS: architecture, regularizer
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

def make_view(x, gen, n_drop=4):
    # Vectorised: per-sample shift by up to 1 pixel, then drop n_drop of 16 2x2 patches.
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    ar = torch.arange(8)
    rows = torch.randint(0, 3, (B, 1), generator=gen) + ar
    cols = torch.randint(0, 3, (B, 1), generator=gen) + ar
    img = img[torch.arange(B)[:, None, None], 0, rows[:, :, None], cols[:, None, :]]
    keep = torch.ones(B, 16)
    drop = torch.rand(B, 16, generator=gen).argsort(1)[:, :n_drop]
    keep.scatter_(1, drop, 0.0)
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img.reshape(B, 64) * mask, mask], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
    for g in opt.param_groups: g["lr"] = lr

PROJ_DIM = 64

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
        self.bn = nn.BatchNorm1d(EMB_DIM, affine=False)       # keeps every bottleneck dim alive and unit-scale
    def forward(self, v): return self.bn(self.net(v))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    proj = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, PROJ_DIM))
    pred = nn.Sequential(nn.Linear(PROJ_DIM, 128), nn.GELU(), nn.Linear(128, PROJ_DIM))
    params = list(enc.parameters()) + list(proj.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.85
    while True:
        el = time.time() - t0
        if el >= T: break
        set_lr(opt, el / T)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        va, vb = make_view(b, gen), make_view(b, gen)
        h = enc(torch.cat([va, vb], 0))                           # one BN pass over both views
        z = proj(h); za, zb = z[:256], z[256:]
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za, 128) + sigreg(zb, 128)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    # refresh BN running statistics on clean (test-like) inputs; no gradient, statistics only
    with torch.no_grad():
        enc.bn.reset_running_stats(); enc.bn.momentum = None; enc.train()
        enc(clean_view(Xt))
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
