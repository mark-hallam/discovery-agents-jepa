# IDEA: Drop the assumption that the positive target must come from the same image: after a warmup, each view also predicts the latent of a view of one of its k nearest neighbours in the current embedding space (bank refreshed periodically), so the prediction task pulls whole digit clusters together instead of only augmentations of one image.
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

def make_view(x, gen, n_drop=4):
    # Vectorised: per-sample shift by up to 1 pixel, then drop n_drop of 16 2x2 patches per sample.
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
    ar = torch.arange(8)
    rows = (dy[:, None] + ar[None, :])[:, :, None].expand(B, 8, 8)
    cols = (dx[:, None] + ar[None, :])[:, None, :].expand(B, 8, 8)
    img = img[torch.arange(B)[:, None, None], 0, rows, cols]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    # time-based warmup + cosine decay, so the schedule fits whatever the budget allows
    lr = base * min(1.0, frac / 0.05) * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0))) * 0.95 + 0.05)
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time(); torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); lam = 0.05; steps = 0
    limit = time_budget_s * 0.85; K = 4; nn_idx = None; last_refresh = -10 ** 9
    while steps < 20000:
        el = time.time() - t0
        if el >= limit: break
        frac = el / limit; set_lr(opt, frac)
        # weight of the neighbour term: 0 during warmup, ramps to 1
        w_nn = min(1.0, max(0.0, (frac - 0.25) / 0.25))
        if w_nn > 0 and steps - last_refresh >= 40:
            with torch.no_grad():
                zb_all = F.normalize(enc(clean_view(Xt)), dim=1)
                sim = zb_all @ zb_all.T
                sim.fill_diagonal_(-2.0)
                nn_idx = sim.topk(K, dim=1).indices          # (N, K)
            last_refresh = steps
        idx = torch.randint(0, N, (256,), generator=gen)
        b = Xt[idx]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        pa, pb = pred(za), pred(zb)
        loss_pred = F.mse_loss(pa, zb) + F.mse_loss(pb, za)
        reg = (sigreg(za) + sigreg(zb)) / 2
        if w_nn > 0:
            pick = torch.randint(0, K, (256,), generator=gen)
            nb = Xt[nn_idx[idx, pick]]
            zn = enc(make_view(nb, gen))
            loss_pred = loss_pred + w_nn * 0.5 * (F.mse_loss(pa, zn) + F.mse_loss(pb, zn))
        loss = (1 - lam) * loss_pred + lam * reg
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    return make_encode(enc)
