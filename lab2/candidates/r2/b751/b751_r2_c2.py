# IDEA: Mean-shift JEPA with optimal-transport balancing. After a warm-up, a masked shifted view must predict not its own clean latent but the local barycentre of its latent neighbourhood, with weights from a Sinkhorn-balanced (doubly stochastic) kNN affinity over the batch; predicting the local mean is a mean-shift step that pulls each image toward its class mode, and the Sinkhorn balance removes kNN hubness, so a few prototypical images cannot become everyone's target.
# TAGS: objective, data-use, views
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=32, n_t=17):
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

_R = torch.arange(8).view(8, 1).expand(8, 8).reshape(1, 64)
_C = torch.arange(8).view(1, 8).expand(8, 8).reshape(1, 64)

def make_view(x, gen, n_drop):
    # per-sample shift by up to 1 pixel, then drop n_drop[0]..n_drop[1] of the 16 2x2 patches
    B = x.shape[0]
    p = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1)).reshape(B, 100)
    d = torch.randint(0, 3, (B, 2), generator=gen)
    img = p.gather(1, (d[:, :1] + _R) * 10 + d[:, 1:] + _C)
    nd = torch.randint(n_drop[0], n_drop[1] + 1, (B, 1), generator=gen)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= nd).float().view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * keep, keep], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def sinkhorn_affinity(z, k=6, tau=0.1, iters=6):
    # doubly-stochastic affinity restricted to a symmetrised kNN graph (self included)
    with torch.no_grad():
        u = F.normalize(z - z.mean(0), dim=1)
        S = u @ u.T
        idx = S.topk(k + 1, 1).indices
        M = torch.zeros_like(S).scatter_(1, idx, 1.0)
        M = ((M + M.T) > 0).float()
        K = torch.exp((S - 1) / tau) * M
        for _ in range(iters):
            K = K / K.sum(1, keepdim=True); K = K / K.sum(0, keepdim=True)
        return K / K.sum(1, keepdim=True)

def set_lr(opt, frac, base=1e-3):
    lr = base * min(1.0, frac / 0.03 + 0.02) * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; T = time_budget_s * 0.82; B = 384
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1.0: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        z = enc(torch.cat([make_view(b, gen, (3, 8)), make_view(b, gen, (3, 8)), clean_view(b)]))
        za, zb, zc = z[:B], z[B:2 * B], z[2 * B:]
        if frac < 0.25:
            tgt = zc
        else:                                         # mean-shift target, ramped in
            w = min(1.0, (frac - 0.25) / 0.15) * 0.7
            tgt = (1 - w) * zc + w * (sinkhorn_affinity(zc) @ zc)
        pa, pb = pred(za), pred(zb)
        loss_pred = F.mse_loss(pa, tgt) + F.mse_loss(pb, tgt) + 0.5 * (F.mse_loss(pa, zb) + F.mse_loss(pb, za))
        loss = (1 - lam) * loss_pred + lam * (0.5 * sigreg(zc) + 0.25 * sigreg(za) + 0.25 * sigreg(zb))
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
