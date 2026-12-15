# IDEA: Question the assumption that a "view" must come from the same image. Besides predicting its own other view, each image predicts the latent of its nearest neighbour's view (neighbour found in the current embedding space within the batch, ramped in after warmup), a diffusion-on-the-data-graph step that pulls same-digit images together, which is what a 10-label-per-class probe needs.
# TAGS: data-use, views, objective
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

def make_view(x, gen, kmin=4, kmax=4):
    # Vectorised: per-sample shift by up to 1 pixel, then drop k (kmin..kmax, per sample) of 16 2x2 patches.
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    crops = img.unfold(2, 8, 1).unfold(3, 8, 1)              # (B,1,3,3,8,8)
    dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    img = crops[torch.arange(B), 0, dy, dx]                  # (B,8,8)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    k = torch.randint(kmin, kmax + 1, (B, 1), generator=gen)
    keep = (rank >= k).float()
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

def _finish(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

def _lr(opt, frac, base=2e-3):
    # time-based schedule: short warmup then cosine decay, so any step speed uses the whole budget
    lr = base * min(1.0, frac / 0.05) * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.85
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        _lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (384,), generator=gen)]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        pa, pb = pred(za), pred(zb)
        loss_pred = F.mse_loss(pa, zb) + F.mse_loss(pb, za)
        w = 0.5 * min(1.0, max(0.0, (frac - 0.25) / 0.25))      # neighbour weight: 0 until 25%, full at 50%
        if w > 0:
            with torch.no_grad():
                zc = enc(clean_view(b))
                d = torch.cdist(zc, zc); d.fill_diagonal_(float('inf'))
                # exclude exact duplicate draws of the same image
                d[d < 1e-6] = float('inf')
                nn_idx = d.argmin(1)
            loss_nn = F.mse_loss(pa, zb[nn_idx]) + F.mse_loss(pb, za[nn_idx])
            loss_pred = (1 - w) * loss_pred + w * loss_nn
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    return _finish(enc)
