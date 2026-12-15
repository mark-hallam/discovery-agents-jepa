# IDEA: Whitening forces all 16 dims to unit scale, but a 10-class graph has only 9 smooth (class) eigen-directions, so 7 within-class directions get equal weight in a 10-shot probe. Use an anisotropic SIGReg target z = sigma*u, u~N(0,I), sigma = 1 on 9 dims and 0.5 on 7: MSE prediction then weights dims by sigma^2, so by the rearrangement inequality the most predictable (class) features land in the large dims, like PCA's spectrum. Targets: clean latent of a shift-tolerant pixel kNN neighbour.
# TAGS: regularizer, objective, data-use
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16
N_CLASS_DIMS = 9          # C-1 smooth eigen-directions of a C=10 cluster graph
SIGMA = torch.tensor([1.0] * N_CLASS_DIMS + [0.5] * (16 - N_CLASS_DIMS))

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
    def forward(self, v): return self.net(v) * SIGMA     # z = sigma * u; SIGReg is applied to u = z / sigma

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
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; T = time_budget_s * 0.85; B = 256
    # k from the kNN-graph connectivity bound: a class of n ~ N/10 points needs k >~ ln(n) to stay connected
    K = max(3, int(round(math.log(N / 10))))
    nbr = pixel_dist(Xt).topk(K, 1, largest=False).indices   # fixed graph, exists from step 0
    ones = torch.ones(B, 64)
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, 1e-3, frac)
        i = torch.randint(0, N, (B,), generator=gen)
        pick = nbr[i, torch.randint(0, K, (B,), generator=gen)]
        j = torch.where(torch.rand(B, generator=gen) < 0.7, pick, i)
        va = view(shift(Xt[i], gen), patch_mask(B, 4, gen))
        vb = view(shift(Xt[j], gen), patch_mask(B, 4, gen))
        vc = view(Xt[j], ones)                             # clean latent of the target image (probe input)
        z = enc(torch.cat([va, vb, vc])); za, zb, zc = z[:B], z[B:2 * B], z[2 * B:]
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za) + F.mse_loss(pred(za), zc)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za / SIGMA) + sigreg(zb / SIGMA) + sigreg(zc / SIGMA)) / 3
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode
