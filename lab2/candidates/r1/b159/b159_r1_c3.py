# IDEA: Neighbour-latent prediction: after a warm-up, the predictor must also predict the embedding of a masked view of a different image drawn from the sample's current k nearest neighbours in the encoder's own latent space (neighbour lists refreshed periodically over all 1,300 unlabeled images). This adds cross-image, class-like invariance that augmentations alone cannot give, which should help a 10-labels-per-class probe.
# TAGS: data-use, objective, target-encoder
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

def make_view(x, gen, n_drop=4, n_drop_max=None):
    # x: (B, 64). Per-sample random shift by up to 1 pixel, then drop n_drop (or a random
    # number in [n_drop, n_drop_max]) of the 16 2x2 patches. Fully vectorised.
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    rows = (dy[:, None] + _AR[None, :])[:, :, None].expand(B, 8, 8)
    cols = (dx[:, None] + _AR[None, :])[:, None, :].expand(B, 8, 8)
    img = img[torch.arange(B)[:, None, None], rows, cols]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if n_drop_max is None:
        k = torch.full((B, 1), n_drop)
    else:
        k = torch.randint(n_drop, n_drop_max + 1, (B, 1), generator=gen)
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

def _setup(seed):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    return gen, enc, pred, opt

def _set_lr(opt, frac, base=1e-3):
    # cosine decay driven by elapsed-time fraction, so it adapts to whatever the budget allows
    lr = base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def _neighbours(enc, Xt, k):
    with torch.no_grad():
        z = enc(clean_view(Xt))
        z = (z - z.mean(0)) / (z.std(0) + 1e-6)
        z = F.normalize(z, dim=1)
        s = z @ z.t(); s.fill_diagonal_(-2.0)
        return s.topk(k, dim=1).indices              # (N, k)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    gen, enc, pred, opt = _setup(seed)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.8
    K = 4; warm = 0.3; alpha_max = 0.5; nn_idx = None; last_refresh = -1.0
    el = 0.0; slow = 0.0
    while True:
        now = time.time() - t0; slow = max(slow, now - el); el = now
        if el + 2 * slow >= T: break     # leave room for the slowest step seen so far (CPU contention)
        frac = el / T
        _set_lr(opt, frac)
        idx = torch.randint(0, N, (256,), generator=gen)
        b = Xt[idx]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        if frac >= warm:
            if nn_idx is None or frac - last_refresh > 0.04:
                nn_idx = _neighbours(enc, Xt, K); last_refresh = frac
            j = nn_idx[idx, torch.randint(0, K, (256,), generator=gen)]
            zn = enc(make_view(Xt[j], gen))
            alpha = alpha_max * min(1.0, (frac - warm) / 0.2)
            loss_pred = loss_pred + alpha * (F.mse_loss(pred(za), zn) + F.mse_loss(pred(zn), za))
            reg = (sigreg(za) + sigreg(zb) + sigreg(zn)) / 3
        else:
            reg = (sigreg(za) + sigreg(zb)) / 2
        loss = (1 - lam) * loss_pred + lam * reg
        opt.zero_grad(); loss.backward(); opt.step()
    return _finish(enc)
