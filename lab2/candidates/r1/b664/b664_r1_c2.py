# IDEA: Drop the assumption that the two "views" must come from the same image. Borrowing diffusion maps / graph manifold learning: half the time the prediction target is the embedding of a different image that is a k-nearest neighbour (shift-tolerant pixel kNN at first, then re-mined in the learned latent), so the latent is pulled toward class-level structure the 10-shot probe needs.
# TAGS: views, data-use, objective, other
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

_AR = torch.arange(8)

def make_view(x, gen, n_drop=4, shift=True):
    # x: (B, 64). Per-image random shift by up to 1 pixel, then drop n_drop of 16 2x2 patches (vectorised).
    B = x.shape[0]
    img = x.view(B, 8, 8)
    if shift:
        img = F.pad(img, (1, 1, 1, 1))
        dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
        rows = (dy[:, None] + _AR[None, :])[:, :, None].expand(B, 8, 8)
        cols = (dx[:, None] + _AR[None, :])[:, None, :].expand(B, 8, 8)
        img = img[torch.arange(B)[:, None, None], rows, cols]
    if n_drop > 0:
        order = torch.rand(B, 16, generator=gen).argsort(1)
        keep = (order >= n_drop).float()
        mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)
    else:
        mask = torch.ones(B, 8, 8)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU())
        self.head = nn.Linear(256, EMB_DIM)
    def forward(self, v): return self.head(self.trunk(v))

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode

def pixel_knn(Xt, k):
    # shift-tolerant distance: min over 9 one-pixel shifts of squared pixel distance. Used only to pick targets.
    N = Xt.shape[0]; img = F.pad(Xt.view(N, 8, 8), (1, 1, 1, 1))
    best = torch.full((N, N), float('inf'))
    for dy in range(3):
        for dx in range(3):
            s = img[:, dy:dy + 8, dx:dx + 8].reshape(N, 64)
            best = torch.minimum(best, torch.cdist(Xt, s) ** 2)
    best = torch.minimum(best, best.t()); best.fill_diagonal_(float('inf'))
    return best.topk(k, largest=False).indices

def latent_knn(enc, Xt, k):
    with torch.no_grad():
        z = enc(torch.cat([Xt, torch.ones_like(Xt)], 1))
        z = (z - z.mean(0)) / (z.std(0) + 1e-6)
        d = torch.cdist(z, z); d.fill_diagonal_(float('inf'))
        return d.topk(k, largest=False).indices

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.85
    K = 4; nn_pix = pixel_knn(Xt, K); nbrs = nn_pix; steps = 0; next_refresh = 0.4
    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T; set_lr(opt, frac)
        if frac >= next_refresh and frac < 0.9:
            # union of pixel neighbours and latent neighbours (keeps a stable anchor against drift)
            nbrs = torch.cat([nn_pix, latent_knn(enc, Xt, K)], 1); enc.train(); next_refresh += 0.15
        idx = torch.randint(0, N, (256,), generator=gen)
        pick = nbrs[idx, torch.randint(0, nbrs.shape[1], (256,), generator=gen)]
        use_nb = torch.rand(256, generator=gen) < 0.5
        tgt_idx = torch.where(use_nb, pick, idx)
        za = enc(make_view(Xt[idx], gen)); zb = enc(make_view(Xt[tgt_idx], gen, n_drop=2))
        loss_pred = F.mse_loss(pred(za), zb)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    return make_encode(enc)
