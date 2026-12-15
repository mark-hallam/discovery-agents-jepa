# IDEA: Drop the assumption that a positive pair must come from one image: after a self-pair warm-up, a view of image i must predict the latent of a view of one of i's nearest neighbours in the encoder's own clean-embedding space (neighbour graph refreshed during training), so prediction pulls whole data-manifold neighbourhoods (same-digit images) together, which is what a 10-label probe needs.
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
    # Vectorised, per-sample: random shift by up to 1 pixel, then drop n_drop of 16 2x2 patches.
    B = x.shape[0]
    pad = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    s = torch.randint(0, 9, (B,), generator=gen)
    img = torch.empty(B, 1, 8, 8)
    for k in range(9):
        m = s == k
        if m.any():
            dy, dx = k // 3, k % 3
            img[m] = pad[m][:, :, dy:dy + 8, dx:dx + 8]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def _setup(seed):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    return gen, enc, pred, opt

def _set_lr(opt, frac):
    # cosine decay on wall-clock fraction of the budget
    lr = 1e-3 * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g["lr"] = lr

def _finish(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

def _neighbours(enc, Xt, k=4):
    with torch.no_grad():
        z = F.normalize(enc(clean_view(Xt)), dim=1)
        sim = z @ z.t(); sim.fill_diagonal_(-2.0)
        return sim.topk(k, dim=1).indices                # (N, k)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    gen, enc, pred, opt = _setup(seed)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.82
    nn_idx = None; steps = 0; last_refresh = -10 ** 9
    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T
        _set_lr(opt, frac)
        i = torch.randint(0, N, (256,), generator=gen)
        j = i
        if frac > 0.3:                                   # warm-up on self pairs, then neighbour pairs
            if steps - last_refresh >= 25:
                nn_idx = _neighbours(enc, Xt); last_refresh = steps
            pick = torch.randint(0, nn_idx.shape[1], (256,), generator=gen)
            nb = nn_idx[i, pick]
            use_nb = torch.rand(256, generator=gen) < 0.5  # half self pairs keep instance detail
            j = torch.where(use_nb, nb, i)
        za, zb = enc(make_view(Xt[i], gen)), enc(make_view(Xt[j], gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    return _finish(enc)
