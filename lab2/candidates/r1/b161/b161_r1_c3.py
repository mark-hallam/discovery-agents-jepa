# IDEA: Drop the assumption that the prediction target must come from the SAME image. After a warmup, half of the targets are a view of a different image: one of the 3 latent nearest neighbours (found with the current encoder on clean images, refreshed periodically). Predicting a neighbour's embedding pulls same-class images together, which is what a 10-shot linear probe needs, while SIGReg still prevents collapse.
# TAGS: data-use, objective, views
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

def make_view(x, gen, n_drop=4, shift=True):
    # Vectorised: per-sample shift by up to 1 pixel, then drop n_drop of 16 2x2 patches per sample.
    B = x.shape[0]
    img = x.view(B, 1, 8, 8)
    if shift:
        p = F.pad(img, (1, 1, 1, 1))
        dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
        ar = torch.arange(8)
        rows = (dy[:, None] + ar[None, :])[:, :, None].expand(B, 8, 8)
        cols = (dx[:, None] + ar[None, :])[:, None, :].expand(B, 8, 8)
        img = p[torch.arange(B)[:, None, None], 0, rows, cols].view(B, 1, 8, 8)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, frac, base=1e-3):
    # time-based schedule: short warmup then cosine decay to 5% of base
    lr = base * min(1.0, frac / 0.03 + 0.05) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp).astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def latent_neighbours(enc, Xt, k=3):
    with torch.no_grad():
        z = enc(clean_view(Xt)); z = z - z.mean(0); z = F.normalize(z, dim=1)
        s = z @ z.t(); s.fill_diagonal_(-2.0)
        return s.topk(k, dim=1).indices                 # (N, k)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); N = len(Xt); lam = 0.05
    t0 = time.time(); T = time_budget_s * 0.85; steps = 0; nn_idx = None; K = 3; WARM = 0.2
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1.0: break
        set_lr(opt, frac)
        idx = torch.randint(0, N, (256,), generator=gen)
        partner = idx
        if frac > WARM:
            if nn_idx is None or steps % 100 == 0:
                nn_idx = latent_neighbours(enc, Xt, K)
            pick = nn_idx[idx, torch.randint(0, K, (256,), generator=gen)]
            use = torch.rand(256, generator=gen) < 0.5
            partner = torch.where(use, pick, idx)
        za, zb = enc(make_view(Xt[idx], gen)), enc(make_view(Xt[partner], gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    return make_encode(enc)
