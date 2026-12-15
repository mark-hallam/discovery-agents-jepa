# IDEA: Drop the assumption that embeddings should be Gaussian. Digits are 10 clusters, and a Gaussian target (SIGReg) penalises exactly that multimodal structure. Replace it with a second-moment-only constraint (covariance = identity, mean = 0), which is the constraint of the equivalent CCA / spectral formulation of JEPA, and use a linear predictor so the latents are the top eigenfunctions of the view-to-view operator.
# TAGS: regularizer, objective, predictor
import time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

_BASE = (torch.arange(8).view(8, 1) * 10 + torch.arange(8).view(1, 8)).reshape(1, 64)

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised gather on a padded 10x10 image)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1)).reshape(B, 100)
    d = torch.randint(0, 3, (B, 2), generator=gen)
    return img.gather(1, _BASE + d[:, :1] * 10 + d[:, 1:])

def mask_view(x, gen, n_drop=4):
    # drop n_drop of 16 2x2 patches per sample (vectorised); returns [masked image, mask]
    B = x.shape[0]
    r = torch.rand(B, 16, generator=gen)
    keep = (r.argsort(1).argsort(1) >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([x * mask, mask], 1)

def full_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def _finish(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(full_view(x)).numpy()
    return encode

def _lr(opt, frac, base=1e-3):
    # cosine decay on wall-clock fraction so the run always ends converged whatever the step count
    for g in opt.param_groups: g["lr"] = base * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * min(frac, 1.0))))

def whiten_pen(z):
    # only first and second moments are constrained: clusters (non-Gaussian shape) are free
    mu = z.mean(0); zc = z - mu
    C = zc.T @ zc / (z.shape[0] - 1)
    I = torch.eye(z.shape[1])
    return ((C - I) ** 2).sum() / z.shape[1] + (mu ** 2).mean()

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Linear(EMB_DIM, EMB_DIM)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.5; t0 = time.time(); T = time_budget_s * 0.85
    while True:
        el = time.time() - t0
        if el >= T: break
        _lr(opt, el / T)
        b = Xt[torch.randint(0, len(Xt), (512,), generator=gen)]
        za, zb = enc(mask_view(shift(b, gen), gen)), enc(mask_view(shift(b, gen), gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = loss_pred + lam * (whiten_pen(za) + whiten_pen(zb))
        opt.zero_grad(); loss.backward(); opt.step()
    return _finish(enc)
