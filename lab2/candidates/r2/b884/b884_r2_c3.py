# IDEA: Tool from diffusion maps / heat-kernel label propagation: every few steps the clean latents of the whole unlabeled set are diffused two hops over a lazy random walk on a shift-tolerant pixel kNN graph, and masked context views must predict a mix of their own clean latent and this graph-smoothed latent (stop-grad), so the JEPA target is the image's position on the data manifold rather than its exact pixels, a deterministic dataset-wide version of the round-1 neighbour-target stepping stone.
# TAGS: objective, data-use, target-encoder, views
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

def patch_mask(B, gen, lo, hi):
    # per-sample: drop between lo and hi (inclusive) of the 16 2x2 patches; returns (B,1,8,8) keep mask
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    k = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    keep = (rank >= k).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    # short warmup then cosine decay, driven by the fraction of the time budget used
    lr = base * min(1.0, frac / 0.03 + 0.05) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def all_shifts(img):
    p = F.pad(img, (1, 1, 1, 1))
    return torch.stack([p[:, :, dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], 1)

def make_view(x, gen, lo, hi):
    # per-sample one-pixel shift, then drop lo..hi of 16 patches
    B = x.shape[0]
    allv = all_shifts(x.view(B, 1, 8, 8))[:, :, 0]              # (B,9,8,8)
    img = allv[torch.arange(B), torch.randint(0, 9, (B,), generator=gen)].unsqueeze(1)
    mask = patch_mask(B, gen, lo, hi)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    t0 = time.time(); T = time_budget_s * 0.75
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; K = 8; refresh = 10
    with torch.no_grad():
        # shift-tolerant kNN graph -> lazy random walk P, two-hop diffusion operator P2 (only mixes latents)
        S = all_shifts(Xt.view(N, 1, 8, 8)).reshape(N, 9, 64)
        d = torch.stack([torch.cdist(S[:, s], Xt) for s in range(9)], 0).min(0).values
        d.fill_diagonal_(float('inf'))
        nb = d.topk(K, largest=False).indices
        W = torch.zeros(N, N); W.scatter_(1, nb, 1.0); W = ((W + W.t()) > 0).float()
        P = 0.5 * torch.eye(N) + 0.5 * W / W.sum(1, keepdim=True)
        P2 = P @ P
        Xc = clean_view(Xt)
    Zs = None; step = 0
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1.0: break
        set_lr(opt, frac)
        if step % refresh == 0:
            with torch.no_grad(): Zs = P2 @ enc(Xc)
        beta = 0.6 * min(1.0, frac / 0.3)                         # ramp in the manifold-smoothed target
        idx = torch.randint(0, N, (256,), generator=gen)
        b = Xt[idx]
        zt = enc(Xc[idx])
        tgt = (1 - beta) * zt + beta * Zs[idx]
        za = enc(make_view(b, gen, 3, 9)); zb = enc(make_view(b, gen, 3, 9))
        loss_pred = F.mse_loss(pred(za), tgt) + F.mse_loss(pred(zb), tgt)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zt) + 0.5 * sigreg(za) + 0.5 * sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
    return make_encode(enc)
