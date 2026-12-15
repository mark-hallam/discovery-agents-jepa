# IDEA: Cross-image latent prediction: after a warm-up of ordinary two-view JEPA, each masked view must also predict the embedding of a view of a DIFFERENT image, sampled from its current nearest neighbours in the learned embedding space (refreshed periodically). Neighbours are mostly the same digit in another handwriting, so the embedding is pulled toward class-level structure, which is what a 10-labels-per-class probe needs.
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

_AR = torch.arange(8)

def shift(x, gen, max_shift=1):
    # per-sample random shift by up to max_shift pixels (vectorised)
    B = x.shape[0]; m = max_shift
    img = F.pad(x.view(B, 8, 8), (m, m, m, m))
    dx = torch.randint(0, 2 * m + 1, (B,), generator=gen); dy = torch.randint(0, 2 * m + 1, (B,), generator=gen)
    rows = (dy[:, None] + _AR)[:, :, None]; cols = (dx[:, None] + _AR)[:, None, :]
    return img[torch.arange(B)[:, None, None], rows, cols].reshape(B, 64)

def patch_mask(B, n_drop, gen):
    # (B, 64) mask with n_drop of the 16 2x2 patches zeroed, per sample (vectorised)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def make_view(x, gen, n_drop=4):
    img = shift(x, gen); mask = patch_mask(x.shape[0], n_drop, gen)
    return torch.cat([img * mask, mask], 1)

def clean_view(x, gen=None):
    img = shift(x, gen) if gen is not None else x
    return torch.cat([img, torch.ones_like(img)], 1)

def set_lr(opt, frac, base=1e-3, warm=0.03):
    lr = base * frac / warm if frac < warm else base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def neighbours(enc, Xt, k):
    # top-k nearest neighbours of every training image in the current learned embedding space (no labels, no pixels)
    with torch.no_grad():
        z = enc(clean_view(Xt)); z = (z - z.mean(0)) / (z.std(0) + 1e-6)
        d = torch.cdist(z, z); d.fill_diagonal_(float('inf'))
        return d.topk(k, largest=False).indices                                  # (N, k)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()  # budget clock starts before model and optimiser set-up
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; horizon = time_budget_s * 0.82
    K = 4; nn_idx = None; last_refresh = -1.0; warm = 0.25; refresh_every = 0.04
    while True:
        frac = (time.time() - t0) / horizon
        if frac >= 1.0: break
        set_lr(opt, frac)
        if frac >= warm and frac - last_refresh >= refresh_every:
            nn_idx = neighbours(enc, Xt, K); last_refresh = frac
        idx = torch.randint(0, N, (256,), generator=gen); b = Xt[idx]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        reg = sigreg(za) + sigreg(zb); n_reg = 2
        if nn_idx is not None:
            pick = torch.randint(0, K, (256,), generator=gen)
            nb = Xt[nn_idx[idx, pick]]
            zn = enc(make_view(nb, gen, n_drop=2))                               # lightly masked view of a neighbouring image
            w = min(1.0, (frac - warm) / 0.15)                                   # ramp the cross-image term in
            loss_pred = loss_pred + w * (F.mse_loss(pred(za), zn) + F.mse_loss(pred(zb), zn))
            reg = reg + sigreg(zn); n_reg = 3
        loss = (1 - lam) * loss_pred + lam * reg / n_reg
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
