# IDEA: SIGReg forces every 1-D projection to be unimodal Gaussian, which contradicts the clustered (multimodal) embedding a few-label probe wants. Replace it with the closed-form Gaussian KL on first and second moments only (tr C - logdet C - D + |mu|^2, a rate-distortion style log-det term): it still forbids collapse and fixes scale/isotropy but leaves higher moments free to form class clusters.
# TAGS: regularizer, objective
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
    # Vectorised, per-sample: random shift by up to 1 pixel, then drop n_drop of 16 2x2 patches.
    B = x.shape[0]
    pad = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    s = torch.randint(0, 9, (B,), generator=gen)
    img = torch.empty(B, 1, 8, 8)
    for k in range(9):
        m = s == k
        if m.any():
            dy, dx = k // 3, k % 3
            img[m] = pad[m][:, :, dy:dy + 8, dx:dx + 8]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def _setup(seed):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    return gen, enc, pred, opt

def _set_lr(opt, frac):
    # cosine decay on wall-clock fraction of the budget
    lr = 1e-3 * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g["lr"] = lr

def _finish(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

def moment_kl(z, eps=1e-4):
    # KL( N(mu, C) || N(0, I) ) per dimension: constrains only mean and covariance of the batch.
    n, D = z.shape
    mu = z.mean(0); zc = z - mu
    C = zc.t() @ zc / (n - 1) + eps * torch.eye(D)
    return 0.5 * (torch.trace(C) - torch.logdet(C) - D + (mu ** 2).sum()) / D

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    gen, enc, pred, opt = _setup(seed)
    Xt = torch.from_numpy(X); w = 1.0; t0 = time.time(); T = time_budget_s * 0.82
    while True:
        el = time.time() - t0
        if el >= T: break
        _set_lr(opt, el / T)
        b = Xt[torch.randint(0, len(Xt), (384,), generator=gen)]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = loss_pred + w * (moment_kl(za) + moment_kl(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    return _finish(enc)
