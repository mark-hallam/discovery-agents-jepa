# IDEA: Under whitening, JEPA loss = tr(Z^T L Z) for the Laplacian L of the "which-view-predicts-which" graph (Laplacian eigenmaps), so the embedding is only as good as that graph's class purity and within-class connectivity. Build the graph from the start as a consensus kNN graph (shift-tolerant pixel distance rank + learned latent rank, k=5 from the connectivity bound k >= ln(N/10)), and predict the clean latent of a neighbour from a masked view.
# TAGS: data-use, views, objective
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

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (zero padded). x: (B,64)
    B = x.shape[0]
    p = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1)).reshape(B, 100)
    d = torch.randint(0, 3, (B, 2), generator=gen)
    return p.gather(1, (d[:, :1] + _R) * 10 + d[:, 1:] + _C)

def patch_mask(B, n_drop, gen):
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def view(img, mask):
    return torch.cat([img * mask, mask], 1)

def set_lr(opt, base, frac):
    lr = base * min(1.0, frac / 0.03 + 0.02) * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def pixel_dist(Xt):
    # shift-tolerant squared distance: min over the 9 one-pixel shifts of image i against image j.
    # Used only to choose which image's latent is the prediction target, never as the embedding.
    N = len(Xt); P = F.pad(Xt.view(N, 8, 8), (1, 1, 1, 1)); best = None
    for dy in range(3):
        for dx in range(3):
            S = P[:, dy:dy + 8, dx:dx + 8].reshape(N, 64)
            d = torch.cdist(S, Xt) ** 2
            best = d if best is None else torch.minimum(best, d)
    best = torch.minimum(best, best.T)
    best.fill_diagonal_(float('inf'))
    return best

def ranks(d):
    # row-wise rank of each column (0 = nearest)
    return d.argsort(1).argsort(1).float()

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; T = time_budget_s * 0.8; B = 256
    # k from the kNN-graph connectivity bound: a class of n ~ N/10 points needs k >~ ln(n) to stay connected
    K = max(3, int(round(math.log(N / 10))))
    Rpix = ranks(pixel_dist(Xt))
    nbr = Rpix.topk(K, 1, largest=False).indices          # graph exists from step 0: no self-pair warm-up needed
    next_mine = 0.3; ones = torch.ones(B, 64)
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, 1e-3, frac)
        if next_mine <= frac < 0.85:                       # consensus graph: pixel rank + learned latent rank
            with torch.no_grad():
                z = enc(torch.cat([Xt, torch.ones_like(Xt)], 1))
                z = F.normalize(z - z.mean(0), dim=1)
                s = z @ z.T; s.fill_diagonal_(-2)
                nbr = (Rpix + ranks(-s)).topk(K, 1, largest=False).indices
            next_mine += 0.1
        i = torch.randint(0, N, (B,), generator=gen)
        pick = nbr[i, torch.randint(0, K, (B,), generator=gen)]
        j = torch.where(torch.rand(B, generator=gen) < 0.7, pick, i)
        va = view(shift(Xt[i], gen), patch_mask(B, 4, gen))
        vb = view(shift(Xt[j], gen), patch_mask(B, 4, gen))
        vc = view(Xt[j], ones)                             # clean latent of the target image (probe input)
        z = enc(torch.cat([va, vb, vc])); za, zb, zc = z[:B], z[B:2 * B], z[2 * B:]
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za) + F.mse_loss(pred(za), zc)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb) + sigreg(zc)) / 3
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode
