# IDEA: Cross-image latent prediction: after a warm-up, the predictor must also predict the embedding of a view of the image's nearest neighbour in the current learned embedding space (neighbours refreshed periodically, mutual-kNN only). This pulls same-class images together, which is what a 10-label-per-class probe needs.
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

def patch_mask(B, gen, n_drop_lo=4, n_drop_hi=4):
    # vectorised: drop a per-sample random number of the 16 2x2 patches
    r = torch.rand(B, 16, generator=gen)
    rank = r.argsort(1).argsort(1)
    n_drop = torch.randint(n_drop_lo, n_drop_hi + 1, (B, 1), generator=gen)
    keep = (rank >= n_drop).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)

def shift(img, gen):
    # per-sample random shift by up to 1 pixel (vectorised via unfold)
    B = img.shape[0]
    p = F.pad(img, (1, 1, 1, 1))
    win = p.unfold(2, 8, 1).unfold(3, 8, 1)          # (B,1,3,3,8,8)
    dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    return win[torch.arange(B), 0, dy, dx].unsqueeze(1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, base, frac, warm=0.03):
    lr = base * frac / warm if frac < warm else base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))
    for g in opt.param_groups: g['lr'] = lr

def make_view(x, gen):
    B = x.shape[0]
    img = shift(x.view(B, 1, 8, 8), gen)
    mask = patch_mask(B, gen, 4, 4)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def neighbours(enc, Xt, k=5):
    # learned-embedding kNN; keep a neighbour only if the relation is mutual, else fall back to self
    with torch.no_grad():
        z = enc(clean_view(Xt)); z = (z - z.mean(0)) / (z.std(0) + 1e-6)
        d = torch.cdist(z, z); d.fill_diagonal_(float('inf'))
        nn_idx = d.topk(k, largest=False).indices                 # (N,k)
        N = len(Xt); adj = torch.zeros(N, N, dtype=torch.bool)
        adj[torch.arange(N).unsqueeze(1), nn_idx] = True
        mutual = adj & adj.t()
        ok = mutual[torch.arange(N).unsqueeze(1), nn_idx]          # (N,k)
        self_idx = torch.arange(N).unsqueeze(1).expand(N, k)
        return torch.where(ok, nn_idx, self_idx)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.78; steps = 0
    nbr = None; last_refresh = -1.0; K = 5
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, 1e-3, frac)
        if frac > 0.3 and frac - last_refresh > 0.07:
            nbr = neighbours(enc, Xt, K); last_refresh = frac
        idx = torch.randint(0, len(Xt), (256,), generator=gen)
        b = Xt[idx]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        reg = (sigreg(za) + sigreg(zb)) / 2
        if nbr is not None:
            j = nbr[idx, torch.randint(0, K, (256,), generator=gen)]
            zn = enc(make_view(Xt[j], gen))
            loss_pred = 0.5 * loss_pred + 0.5 * (F.mse_loss(pred(za), zn) + F.mse_loss(pred(zn), za))
            reg = (2 * reg + sigreg(zn)) / 3
        loss = (1 - lam) * loss_pred + lam * reg
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
